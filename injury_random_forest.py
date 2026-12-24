"""Random forest for predicting new injuries from load and wellness data.

Question asked of the model: given everything known about a player at the end of
day t, will a NEW injury episode start on days t+1 .. t+HORIZON?

Run:  python injury_random_forest.py                (a few minutes)
      python injury_random_forest.py --sensitivity  (other label definitions)
Outputs go to output/injury_rf/.

Design notes
------------
* Labels come from ``player.injuries``. ``player.injury_ts`` is NOT used: it is
  all zeros in the committed teams.pkl, which predates the loader fix.
* Players re-report the same injury for weeks, so reports are merged into
  episodes. Only the first day of an episode counts as an injury, and days on
  which a player is already injured are excluded.
* Load features are recomputed from ``daily_load``; some stored values of
  atl / ctl / weekly_load do not agree with it.
* Rows from one player are strongly correlated, so validation holds out whole
  players (and, separately, a later time period). A random row split is
  reported only to show how misleading it is.
"""
import argparse
import json
import pickle
from functools import partial
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).parent
OUTPUT = ROOT / "output" / "injury_rf"

HORIZON = 7  # days ahead in which an injury may start
EPISODE_GAP = 14  # a report more than this many days after the last is a new episode
MIN_HISTORY = 7  # days since the player's first entry before predicting
SPLIT_DATE = pd.Timestamp("2021-01-01")  # for the temporal validation
ALERT_RATE = 0.10  # share of player-days flagged in the "alert" summary
N_SPLITS = 5
N_REPEATS = 10
SEED = 42

WELLNESS = [
    "fatigue", "mood", "readiness", "sleep_duration",
    "sleep_quality", "soreness", "stress",
]
HISTORY_FEATURES = ["prior_episodes", "days_since_injury"]


# --------------------------------------------------------------------- data


def load_teams() -> dict:
    with open(ROOT / "input" / "teams.pkl", "rb") as f:
        return pickle.load(f)


def injury_dates(player) -> pd.DatetimeIndex:
    """Unique, sorted dates on which the player reported any injury."""
    dates = [pd.to_datetime(i.timestamp, format="%d.%m.%Y") for i in player.injuries]
    return pd.DatetimeIndex(sorted(set(dates)))


def episode_onsets(dates: pd.DatetimeIndex, gap: int = EPISODE_GAP) -> pd.DatetimeIndex:
    """First report of each episode."""
    days = dates.to_series().diff().dt.days
    return dates[(days.isna() | (days > gap)).to_numpy()]


def build_features(player) -> pd.DataFrame:
    """One row per day; the row for day t uses data up to and including day t."""
    load = player.daily_load.astype(float)
    week = load.rolling(7, min_periods=1)
    acute, chronic = week.mean(), load.rolling(28, min_periods=7).mean()
    # Capped because monotony explodes when every day in a week is similar.
    monotony = (acute / week.std().replace(0, np.nan)).clip(upper=10)
    x = pd.DataFrame({
        "load_today": load,
        "load_7d": week.sum(),
        "load_28d_mean": chronic,
        "acwr": acute / chronic.replace(0, np.nan),
        "monotony_7d": monotony,
        "strain_7d": week.sum() * monotony,
        "max_load_7d": week.max(),
        "training_days_7d": (load > 0).astype(float).rolling(7, min_periods=1).sum(),
        "load_change_7d": week.sum() - week.sum().shift(7),
    })
    for name in WELLNESS:
        s = getattr(player, name).astype(float)
        recent = s.rolling(7, min_periods=1).mean()
        x[f"{name}_7d"] = recent
        # Change relative to the player's own preceding four weeks.
        x[f"{name}_vs_own"] = recent - s.shift(7).rolling(28, min_periods=7).mean()
    return x


def build_player_table(player, team: str, horizon: int, gap: int) -> pd.DataFrame:
    df = build_features(player)
    days = df.index
    reports = injury_dates(player)
    onsets = episode_onsets(reports, gap)

    has_wellness = pd.concat(
        [getattr(player, n) for n in WELLNESS], axis=1
    ).notna().any(axis=1)
    active = has_wellness | (player.daily_load > 0)
    if not active.any():
        return df.iloc[0:0]
    first, last = days[active][0], days[active][-1]

    # Injury history known on day t.
    df["prior_episodes"] = [float((onsets <= d).sum()) for d in days]
    last_report = pd.Series(reports, index=reports).reindex(days).ffill()
    since = (days.to_series() - last_report).dt.days
    df["days_since_injury"] = since.fillna(999)  # 999 = none on record

    df["target"] = [
        int(((onsets > d) & (onsets <= d + pd.Timedelta(days=horizon))).any())
        for d in days
    ]

    keep = (
        (days >= first + pd.Timedelta(days=MIN_HISTORY))
        # outcome window fully observed, or the injury itself was observed
        & ((days + pd.Timedelta(days=horizon) <= last) | (df["target"] == 1))
        # the player is actually using the app at the moment
        & has_wellness.astype(float).rolling(7, min_periods=1).sum().gt(0)
        # not currently in an injury episode
        & ~(since <= gap)
    )
    df.insert(0, "team", team)
    df.insert(1, "player", player.name)
    df.insert(2, "date", days)
    df["next_onset"] = [
        next((o for o in onsets if o > d), pd.NaT) if t else pd.NaT
        for d, t in zip(days, df["target"])
    ]
    return df[keep.to_numpy()]


def build_dataset(teams, horizon: int = HORIZON, gap: int = EPISODE_GAP) -> pd.DataFrame:
    tables = [
        build_player_table(p, team_name, horizon, gap)
        for team_name, team in teams.items()
        for p in team.players.values()
    ]
    return pd.concat([t for t in tables if len(t)], ignore_index=True)


def feature_columns(df: pd.DataFrame) -> list:
    meta = {"team", "player", "date", "target", "next_onset"}
    return [c for c in df.columns if c not in meta]


# ------------------------------------------------------------------- models


def random_forest(seed: int = SEED, trees: int = 300) -> RandomForestClassifier:
    # Fixed, deliberately conservative settings. There are too few injuries to
    # tune hyperparameters without fitting noise.
    return RandomForestClassifier(
        n_estimators=trees,
        min_samples_leaf=20,
        max_features="sqrt",
        class_weight="balanced_subsample",
        random_state=seed,
    )


def logistic(seed: int = SEED):
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(class_weight="balanced", max_iter=2000),
    )


# --------------------------------------------------------------- evaluation


def alert_summary(df: pd.DataFrame, score: np.ndarray) -> dict:
    """Flag the riskiest ALERT_RATE of days: how many injuries get a warning?"""
    # Rank rather than threshold so tied scores cannot flag extra days.
    rank = pd.Series(score).rank(method="first", ascending=False).to_numpy()
    flagged = rank <= int(ALERT_RATE * len(df))
    pos = df[["player", "next_onset"]].assign(flagged=flagged)[df["target"].eq(1).to_numpy()]
    caught = pos.groupby(["player", "next_onset"])["flagged"].any()
    return {
        "injuries": int(len(caught)),
        "injuries_warned": int(caught.sum()),
        "alert_precision": float(df["target"].to_numpy()[flagged].mean()),
    }


def scores(df: pd.DataFrame, score: np.ndarray) -> dict:
    y = df["target"].to_numpy()
    return {
        "roc_auc": float(roc_auc_score(y, score)),
        "pr_auc": float(average_precision_score(y, score)),
        "prevalence": float(y.mean()),
        **alert_summary(df, score),
    }


def fit_fold(X, y, train, test, make_model, seed, importance):
    """Fit on one fold; return test scores, then scores with each column shuffled."""
    model = make_model(seed).fit(X.iloc[train], y.iloc[train])
    Xt = X.iloc[test]
    copies = [Xt]
    if importance:
        rng = np.random.default_rng([seed, int(test[0])])
        copies += [Xt.assign(**{c: rng.permutation(Xt[c].to_numpy())}) for c in X.columns]
    # One predict call for all copies is far quicker than one call per feature.
    pred = model.predict_proba(pd.concat(copies))[:, 1]
    return pred.reshape(len(copies), len(test))


def cross_validate(df, cols, make_model, repeats=N_REPEATS, group=True, importance=False):
    """Out-of-fold risk scores, averaged over repeats, plus AUC per repeat."""
    X, y = df[cols], df["target"]
    jobs = []
    for r in range(repeats):
        if group:
            folds = StratifiedGroupKFold(N_SPLITS, shuffle=True, random_state=SEED + r)
            splits = folds.split(X, y, df["player"])
        else:
            splits = StratifiedKFold(N_SPLITS, shuffle=True, random_state=SEED + r).split(X, y)
        jobs += [(r, train, test) for train, test in splits]
    preds = joblib.Parallel(n_jobs=-1)(
        joblib.delayed(fit_fold)(X, y, train, test, make_model, SEED + r, importance)
        for r, train, test in jobs
    )
    # axes: repeat, (unshuffled + one per shuffled column), row
    oof = np.zeros((repeats, 1 + len(cols) * importance, len(df)))
    for (r, _, test), pred in zip(jobs, preds):
        oof[r][:, test] = pred
    aucs = np.array([[roc_auc_score(y, s) for s in rep] for rep in oof])
    drops = pd.DataFrame(aucs[:, :1] - aucs[:, 1:], columns=cols if importance else [])
    return oof[:, 0].mean(axis=0), aucs[:, 0], drops


def player_bootstrap_ci(df, score, n=2000):
    """95% interval for ROC AUC, resampling players rather than rows."""
    rng = np.random.default_rng(SEED)
    y = df["target"].to_numpy()
    rows = list(df.groupby("player").indices.values())
    out = []
    for _ in range(n):
        idx = np.concatenate([rows[i] for i in rng.integers(0, len(rows), len(rows))])
        if y[idx].any():
            out.append(roc_auc_score(y[idx], score[idx]))
    return [float(v) for v in np.percentile(out, [2.5, 97.5])]


def temporal_validation(df, cols, make_model, horizon=HORIZON):
    """Train on 2020, test on 2021; the gap stops outcome windows overlapping."""
    train = df[df["date"] < SPLIT_DATE - pd.Timedelta(days=horizon)]
    test = df[df["date"] >= SPLIT_DATE]
    model = make_model(SEED).fit(train[cols], train["target"])
    score = model.predict_proba(test[cols])[:, 1]
    return {**scores(test, score), "roc_auc_ci": player_bootstrap_ci(test, score)}


# ------------------------------------------------------------------ outputs


def plot_results(results: pd.DataFrame, importance: pd.DataFrame, path: Path):
    ink, muted, blue = "#0b0b0b", "#52514e", "#2a78d6"
    plt.rcParams.update({"font.size": 10, "text.color": ink, "axes.labelcolor": muted,
                         "xtick.color": muted, "ytick.color": ink})
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")

    shown = results[results["roc_auc_lo"].notna()].iloc[::-1]
    pos = np.arange(len(shown))
    a.hlines(pos, shown["roc_auc_lo"], shown["roc_auc_hi"], color=blue, lw=2)
    a.plot(shown["roc_auc"], pos, "o", color=blue, ms=8)
    for p, v in zip(pos, shown["roc_auc"]):
        a.annotate(f"{v:.2f}", (v, p), xytext=(0, 9), textcoords="offset points", ha="center")
    a.axvline(0.5, color=muted, lw=1, ls="--")
    a.set(yticks=pos, yticklabels=shown["model"], xlim=(0, 1), ylim=(-0.5, len(shown) - 0.3),
          xlabel="ROC AUC with 95% interval (dashed line = chance)")
    a.set_title("Performance on unseen players or dates", loc="left")

    top = importance.head(12).iloc[::-1]
    b.hlines(top["feature"], top["mean"] - top["sd"], top["mean"] + top["sd"], color=blue, lw=2)
    b.plot(top["mean"], top["feature"], "o", color=blue, ms=8)
    b.axvline(0, color=muted, lw=1, ls="--")
    b.set(xlabel="Drop in ROC AUC when shuffled (mean ± SD over repeats)")
    b.set_title("Permutation importance on unseen players", loc="left")
    for ax in (a, b):
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#c3c2b7")
        ax.tick_params(length=0)
        ax.grid(axis="x", color="#e1e0d9", lw=0.8)
        ax.set_axisbelow(True)
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    df = build_dataset(load_teams())
    cols = feature_columns(df)
    no_history = [c for c in cols if c not in HISTORY_FEATURES]
    positives = df[df["target"] == 1]
    info = {
        "player_days": len(df),
        "players": int(df["player"].nunique()),
        "positive_days": len(positives),
        "injury_episodes": int(positives.groupby(["player", "next_onset"]).ngroups),
        "injured_players": int(positives["player"].nunique()),
        "features": len(cols),
        "horizon_days": HORIZON,
        "episode_gap_days": EPISODE_GAP,
    }
    print(json.dumps(info, indent=2))

    rows = []

    def add(name, result, ci, repeat_sd=np.nan):
        rows.append({"model": name, **result, "roc_auc_lo": ci[0], "roc_auc_hi": ci[1],
                     "roc_auc_repeat_sd": repeat_sd})

    oof, aucs, drops = cross_validate(df, cols, random_forest, importance=True)
    add("Random forest\n(unseen players)", scores(df, oof), player_bootstrap_ci(df, oof), aucs.std())
    df[["team", "player", "date", "target"]].assign(risk_score=oof).to_csv(
        OUTPUT / "out_of_fold_predictions.csv", index=False)

    s, aucs, _ = cross_validate(df, no_history, random_forest)
    add("Random forest, no injury history\n(unseen players)", scores(df, s),
        player_bootstrap_ci(df, s), aucs.std())
    s, aucs, _ = cross_validate(df, cols, logistic)
    add("Logistic regression\n(unseen players)", scores(df, s), player_bootstrap_ci(df, s), aucs.std())
    for name, make in [("Random forest", random_forest), ("Logistic regression", logistic)]:
        t = temporal_validation(df, cols, make)
        add(f"{name}\n(train 2020, test 2021)", t, t.pop("roc_auc_ci"))
    s, aucs, _ = cross_validate(df, cols, random_forest, repeats=1, group=False)
    add("INVALID random row split (leaks)", scores(df, s), (np.nan, np.nan))

    results = pd.DataFrame(rows)
    importance = (
        pd.DataFrame({"mean": drops.mean(), "sd": drops.std()})
        .sort_values("mean", ascending=False).rename_axis("feature").reset_index()
    )
    plot_results(results, importance, OUTPUT / "results.png")
    results["model"] = results["model"].str.replace("\n", " ")
    results.to_csv(OUTPUT / "results.csv", index=False)
    importance.to_csv(OUTPUT / "permutation_importance.csv", index=False)
    print("\n" + results.round(3).to_string(index=False))
    print("\n" + importance.head(10).round(3).to_string(index=False))

    final = random_forest().fit(df[cols], df["target"])
    joblib.dump({"model": final, "features": cols, "info": info}, OUTPUT / "model.joblib")
    (OUTPUT / "dataset_info.json").write_text(json.dumps(info, indent=2) + "\n")


def sensitivity_analysis():
    """Do the conclusions depend on the choice of horizon or episode definition?"""
    OUTPUT.mkdir(parents=True, exist_ok=True)
    teams = load_teams()
    rows = []
    for horizon in (7, 14, 28):
        for gap in (7, 14, 28):
            d = build_dataset(teams, horizon, gap)
            # 3 repeats of 100 trees, averaged, i.e. 300 trees per prediction.
            s, _, _ = cross_validate(
                d, feature_columns(d), partial(random_forest, trees=100), repeats=3)
            lo, hi = player_bootstrap_ci(d, s, 1000)
            r = scores(d, s)
            rows.append({"horizon": horizon, "gap": gap, "injuries": r["injuries"],
                         "roc_auc": r["roc_auc"], "roc_auc_lo": lo, "roc_auc_hi": hi,
                         "pr_auc": r["pr_auc"], "prevalence": r["prevalence"]})
    table = pd.DataFrame(rows)
    table.to_csv(OUTPUT / "sensitivity.csv", index=False)
    print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sensitivity", action="store_true",
                        help="repeat the validation for other horizons / episode gaps")
    sensitivity_analysis() if parser.parse_args().sensitivity else main()
