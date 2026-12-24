"""First draft: Bayesian hierarchical model of daily injury risk.

A discrete-time hazard model. For player i on a day d when they are at risk,

    onset[i, d] ~ Bernoulli(h[i, d])
    logit h[i, d] = a + X[i, d] . b + sigma * z[i]

    a      baseline: robust mixture prior centred on published injury rates
    b      acute load, chronic load, four wellness items, prior injury, team
    z[i]   player effect (frailty), Normal(0, 1)
    sigma  spread between players, half-t(3) prior

Everything in X is known by the end of day d - 1.

Run:  python bayesian_injury_model.py             fit, check, plot
      python bayesian_injury_model.py --validate  held-out players and 2021
      python bayesian_injury_model.py --prior-sensitivity
Outputs go to output/bayesian/. See docs/bayesian_model_draft.md.
"""
import argparse
import json
from functools import lru_cache
from pathlib import Path

import arviz as az
import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import nutpie
import pandas as pd
import pymc as pm
import pytensor.tensor as pt
from scipy.special import expit, logit
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

import injury_random_forest as rf

OUTPUT = Path(__file__).parent / "output" / "bayesian"
SEED = 42
SPLIT_DATE = rf.SPLIT_DATE
HORIZON = rf.HORIZON
ALERT_THRESHOLD = 0.02  # illustrative 7-day risk; staff would choose this

WELLNESS = ["fatigue", "soreness", "sleep_quality", "mood"]
LOADS = ["acute_load", "chronic_load"]
FEATURES = LOADS + WELLNESS + ["prior_injury", "team_a"]
BINARY = ["prior_injury", "team_a"]

# Published overall rates per 1000 hours (literature review, Table 1). Time-loss
# definitions give 5.2-6.7, all health problems 10.7, medical attention 14.2.
LOWEST_RATE, HIGHEST_RATE = 5.2, 14.2

PRIORS = {
    "published_weight": 0.5,  # weight on the published-rate component
    "vague_sd": 2.0,  # sd of the other component, on the logit scale
    "coef_scale": 0.5,  # per 1 sd of a continuous predictor
    "binary_scale": 1.5,  # for prior injury and team
    "coef_nu": 100.0,  # degrees of freedom: 100 = normal, 1 = Cauchy
    "sigma_scale": 0.5,
}


# --------------------------------------------------------------------- data


def player_predictors(player) -> pd.DataFrame:
    """One row per day t, using data up to and including t."""
    load = player.daily_load.astype(float)
    x = pd.DataFrame({
        "acute_load": load.rolling(7, min_periods=1).mean(),
        # Days 8-28 only, so acute and chronic load do not share any days.
        "chronic_load": load.shift(7).rolling(21, min_periods=7).mean(),
    })
    for name in WELLNESS:
        s = getattr(player, name).astype(float)
        past = s.shift(7).expanding(min_periods=14)
        # Last week against the player's own EARLIER data only. The floor stops
        # players who always give the same answer producing huge z-scores.
        z = (s.rolling(7, min_periods=1).mean() - past.mean()) / past.std().clip(lower=0.3)
        x[name] = z.clip(-3, 3)
    return x


def build_hazard_data(teams, gap: int = rf.EPISODE_GAP) -> pd.DataFrame:
    """Player-days at risk. Row for day t: does an episode start on day t + 1?

    The risk set (no injured days, no days when the player is not using the
    app) comes from the random forest script, so the models are comparable.
    """
    base = rf.build_dataset(teams, horizon=1, gap=gap)
    week = rf.build_dataset(teams, horizon=HORIZON, gap=gap)
    predictors = pd.concat([
        player_predictors(p).rename_axis("date").reset_index().assign(player=p.name)
        for team in teams.values() for p in team.players.values()
    ])
    df = base[["team", "player", "date", "target", "prior_episodes"]].merge(
        predictors, on=["player", "date"], how="left", validate="one_to_one")
    df["prior_injury"] = (df["prior_episodes"] > 0).astype(float)
    df["team_a"] = (df["team"] == "TeamA") - 0.5  # centred, so `a` is between teams
    # 7-day outcome for the same rows; missing where the week was not observed.
    df = df.merge(week[["player", "date", "target"]].rename(columns={"target": "target_7d"}),
                  on=["player", "date"], how="left")
    return df.sort_values(["player", "date"], ignore_index=True)


def hours_per_day(teams, df: pd.DataFrame) -> float:
    """Mean recorded training/match hours per player-day at risk."""
    hours = 0.0
    for team in teams.values():
        for p in team.players.values():
            daily = p.duration.groupby(level=0).sum() / 60
            hours += daily.reindex(df.loc[df["player"] == p.name, "date"]).sum()
    return hours / len(df)


def published_baseline(hours: float) -> tuple:
    """Mean and sd, on the logit scale, of the daily risk implied by Table 1.

    Centred between the lowest and highest published rate, with those two rates
    one sd either side, so no single injury definition is assumed."""
    low, high = (logit(1 - np.exp(-r / 1000 * hours)) for r in (LOWEST_RATE, HIGHEST_RATE))
    return (low + high) / 2, (high - low) / 2


def design_matrix(df: pd.DataFrame, reference: pd.DataFrame, use=FEATURES) -> np.ndarray:
    """Load is scaled with the reference (training) rows only. A missing value
    becomes 0: average load, or the player's own usual wellness. Features not in
    `use` are zeroed, which removes them from the model."""
    x = df[FEATURES].astype(float).copy()
    x[LOADS] = (x[LOADS] - reference[LOADS].mean()) / reference[LOADS].std()
    x[[f for f in FEATURES if f not in use]] = 0.0
    return x.fillna(0.0).to_numpy()


# -------------------------------------------------------------------- model


@lru_cache(maxsize=1)
def compiled_model(n_players: int):
    """The model with placeholder data. Compiled once per process, then reused."""
    with pm.Model():
        X = pm.Data("X", np.zeros((2, len(FEATURES))))
        y = pm.Data("y", np.zeros(2))
        player = pm.Data("player", np.zeros(2, dtype="int64"))
        frailty_on = pm.Data("frailty_on", 1.0)
        base_mu = pm.Data("base_mu", -5.0)
        base_sd = pm.Data("base_sd", np.ones(2))
        base_w = pm.Data("base_w", np.array([0.5, 0.5]))
        coef_scale = pm.Data("coef_scale", np.ones(len(FEATURES)))
        coef_nu = pm.Data("coef_nu", 100.0)
        sigma_scale = pm.Data("sigma_scale", 1.0)

        a = pm.NormalMixture("a", w=base_w, mu=pm.math.stack([base_mu, base_mu]), sigma=base_sd)
        b = pm.StudentT("b", nu=coef_nu, mu=0, sigma=coef_scale, shape=len(FEATURES))
        # Sampled with a free sign, then used as |sigma| (see `fit`). Because z is
        # symmetric this is the same model as sigma ~ half-t(3), but the sampler no
        # longer gets stuck in the long tail that log(sigma) has near zero.
        sigma = pm.StudentT("sigma", nu=3, mu=0, sigma=sigma_scale)
        z = pm.Normal("z", 0, 1, shape=n_players)
        eta = a + pm.math.dot(X, b) + frailty_on * sigma * z[player]
        # Bernoulli log-likelihood, y * eta - log(1 + exp(eta)), written out because
        # it samples several times faster than pm.Bernoulli on this many rows.
        pm.Potential("onset", pm.math.sum(y * eta) - pm.math.sum(pt.log1p(pt.exp(eta))))
        return nutpie.compile_pymc_model(pm.modelcontext(None))


def prior_data(baseline, priors) -> dict:
    p = {**PRIORS, **priors}
    scale = [p["binary_scale"] if f in BINARY else p["coef_scale"] for f in FEATURES]
    return {
        "base_mu": float(baseline[0]),
        "base_sd": np.array([baseline[1], p["vague_sd"]]),
        "base_w": np.array([p["published_weight"], 1 - p["published_weight"]]),
        "coef_scale": np.array(scale),
        "coef_nu": float(p["coef_nu"]),
        "sigma_scale": float(p["sigma_scale"]),
    }


def fit(df, players, baseline, train=None, use=FEATURES, frailty=True, priors={},
        draws=1000, tune=1000, chains=4, cores=None, target_accept=0.95):
    """Fit to the rows in `train`. `players` lists everyone, so a player with no
    training rows keeps the population prior for their effect, which is exactly
    the right prediction for a new player."""
    rows = df if train is None else df[train]
    model = compiled_model(len(players)).with_data(
        X=design_matrix(rows, rows, use), y=rows["target"].to_numpy(float),
        player=players.get_indexer(rows["player"]).astype("int64"),
        frailty_on=float(frailty),
        **prior_data(baseline, priors))
    trace = nutpie.sample(model, draws=draws, tune=tune, chains=chains, cores=cores,
                          target_accept=target_accept, seed=SEED, progress_bar=False)
    post = trace.posterior
    post["z"] = post["z"] * np.sign(post["sigma"])
    post["sigma"] = np.abs(post["sigma"])
    flat = {k: post[k].to_numpy().reshape(chains * draws, *post[k].shape[2:])
            for k in ("a", "b", "sigma", "z")}
    flat["sigma"] = flat["sigma"] * float(frailty)
    return {"trace": trace, "draws": flat, "use": use, "reference": rows[LOADS]}


def daily_risk(result, df, players, thin=1) -> np.ndarray:
    """Posterior draws of the daily hazard: one row per draw, one column per day."""
    d = {k: v[::thin] for k, v in result["draws"].items()}
    X = design_matrix(df, result["reference"], result["use"])
    effect = d["sigma"][:, None] * d["z"][:, players.get_indexer(df["player"])]
    return expit(d["a"][:, None] + d["b"] @ X.T + effect)


def weekly_risk(h: np.ndarray) -> np.ndarray:
    """Risk over HORIZON days, holding today's predictors fixed."""
    return 1 - (1 - h) ** HORIZON


def diagnostics(trace) -> dict:
    s = az.summary(trace, var_names=["a", "b", "sigma", "z"], round_to="none")
    return {"max_rhat": float(s["r_hat"].astype(float).max()),
            "min_ess_bulk": float(s["ess_bulk"].astype(float).min()),
            "divergences": int(trace.sample_stats["diverging"].sum())}


# ------------------------------------------------------------------- checks


def simulate_prior(df, players, baseline, priors={}, n=1000) -> np.ndarray:
    """Total onsets in datasets simulated from the prior alone."""
    p, d = {**PRIORS, **priors}, prior_data(baseline, priors)
    rng = np.random.default_rng(SEED)
    published = rng.random(n) < p["published_weight"]
    a = rng.normal(d["base_mu"], np.where(published, *d["base_sd"]))
    b = rng.standard_t(d["coef_nu"], (n, len(FEATURES))) * d["coef_scale"]
    sigma = np.abs(rng.standard_t(3, n)) * d["sigma_scale"]
    z = rng.normal(size=(n, len(players)))[:, players.get_indexer(df["player"])]
    h = expit(a[:, None] + b @ design_matrix(df, df).T + sigma[:, None] * z)
    return rng.binomial(1, h).sum(axis=1)


def check_statistics(y, df) -> dict:
    """Features of the data the model should reproduce. y: draws x rows."""
    y = np.atleast_2d(y)
    codes, names = pd.factorize(df["player"])
    counts = np.stack([y[:, codes == i].sum(axis=1) for i in range(len(names))], axis=1)
    prior, team_a = df["prior_injury"].to_numpy() == 1, (df["team"] == "TeamA").to_numpy()
    return {
        "Total onsets": y.sum(axis=1),
        "Players with an onset": (counts > 0).sum(axis=1),
        "Most onsets for one player": counts.max(axis=1),
        "Onsets after a previous injury": y[:, prior].sum(axis=1),
        "Onsets in Team A": y[:, team_a].sum(axis=1),
    }


def posterior_check(result, df, players) -> pd.DataFrame:
    """Simulate new squads: player effects are redrawn, not reused, so this
    tests the assumed spread between players rather than the fit to each one."""
    rng = np.random.default_rng(SEED)
    d = {k: v[::4] for k, v in result["draws"].items()}
    new = {**result, "draws": {**d, "z": rng.normal(size=d["z"].shape)}}
    simulated = check_statistics(rng.binomial(1, daily_risk(new, df, players)), df)
    observed = check_statistics(df["target"].to_numpy(), df)
    return pd.DataFrame([{
        "statistic": k, "observed": int(observed[k][0]), "simulated_median": np.median(v),
        "low": np.percentile(v, 2.5), "high": np.percentile(v, 97.5),
        "p_at_least_observed": (v >= observed[k][0]).mean(),
    } for k, v in simulated.items()])


# --------------------------------------------------------------- validation

VARIANTS = {
    "Rate only": {"use": [], "frailty": False},
    "Player effects": {"use": ["team_a"]},
    "Player effects + prior injury": {"use": ["team_a", "prior_injury"]},
    "Full, no player effects": {"frailty": False},
    "Full model": {},
}


def fold_job(df, players, baseline, train, test, draws, options):
    result = fit(df, players, baseline, train=train, draws=draws, tune=min(max(draws, 100), 500),
                 chains=2, cores=1, **options)
    h = daily_risk(result, df[test], players)
    return h.mean(axis=0), weekly_risk(h).mean(axis=0), diagnostics(result["trace"])


def log_score(y, p):
    return np.where(y == 1, np.log(p), np.log1p(-p))


def validation_row(df, day, week, reference_day=None) -> dict:
    """Metrics for out-of-sample predictions on the rows of df."""
    y, seen = df["target"].to_numpy(), df["target_7d"].notna().to_numpy()
    y7, p7, sub = df.loc[seen, "target_7d"].to_numpy(int), week[seen], df[seen].reset_index()
    lo, hi = rf.player_bootstrap_ci(sub.assign(target=y7), p7, 1000)
    row = {"auc_7d": roc_auc_score(y7, p7), "auc_7d_lo": lo, "auc_7d_hi": hi,
           "pr_auc_7d": average_precision_score(y7, p7), "no_skill_pr_auc_7d": y7.mean()}
    if day is not None:
        row.update(onsets=int(y.sum()), expected_onsets=day.sum(),
                   auc_next_day=roc_auc_score(y, day), log_score=log_score(y, day).sum())
        if reference_day is not None:
            gain = pd.Series(log_score(y, day) - log_score(y, reference_day))
            by_player = gain.groupby(df["player"].to_numpy()).sum()
            row.update(log_score_gain=gain.sum(),
                       gain_se=by_player.std() * np.sqrt(len(by_player)))
    return row


def validate(repeats=3, draws=1000):
    """Held-out players (repeated 5-fold) and a held-out later season."""
    OUTPUT.mkdir(parents=True, exist_ok=True)
    teams = rf.load_teams()
    df = build_hazard_data(teams)
    players = pd.Index(sorted(df["player"].unique()))
    baseline = published_baseline(hours_per_day(teams, df))

    splits = []
    for r in range(repeats):
        folds = StratifiedGroupKFold(5, shuffle=True, random_state=SEED + r)
        splits += [("new players", r, tr, te)
                   for tr, te in folds.split(df, df["target"], df["player"])]
    dates = df["date"]
    splits.append(("2021 season", 0,
                   np.flatnonzero(dates < SPLIT_DATE - pd.Timedelta(days=1)),
                   np.flatnonzero(dates >= SPLIT_DATE)))

    def as_mask(idx):
        return np.isin(np.arange(len(df)), idx)

    jobs = [(name, s) for name in VARIANTS for s in splits]
    out = joblib.Parallel(n_jobs=-1)(
        joblib.delayed(fold_job)(df, players, baseline, as_mask(tr), as_mask(te), draws, VARIANTS[name])
        for name, (_, _, tr, te) in jobs)
    convergence = (
        pd.DataFrame([{"model": name, **o[2]} for (name, _), o in zip(jobs, out)])
        .groupby("model", sort=False)
        .agg(fits=("max_rhat", "size"), worst_rhat=("max_rhat", "max"),
             lowest_ess=("min_ess_bulk", "min"), divergences=("divergences", "sum")))
    convergence.to_csv(OUTPUT / "validation_convergence.csv")
    print(convergence.round(3).to_string())

    # The random forest on the same splits and rows, for the 7-day outcome.
    rf_data = df[["player", "date"]].merge(
        rf.build_dataset(teams), on=["player", "date"], how="left")
    cols = rf.feature_columns(rf_data)

    def forest(design, train, test):
        known = train[rf_data["target"].notna().to_numpy()[train]]
        if design == "2021 season":  # no training outcome may reach into 2021
            known = known[dates.iloc[known] < SPLIT_DATE - pd.Timedelta(days=HORIZON)]
        m = rf.random_forest().fit(rf_data.loc[known, cols], rf_data.loc[known, "target"])
        return m.predict_proba(rf_data.loc[test, cols])[:, 1]

    forest_out = joblib.Parallel(n_jobs=-1)(
        joblib.delayed(forest)(design, tr, te) for design, _, tr, te in splits)

    rows = []
    for design in ("new players", "2021 season"):
        test_rows = np.arange(len(df)) if design == "new players" else splits[-1][3]
        n = repeats if design == "new players" else 1
        reference = None
        for name in [*VARIANTS, "Random forest"]:
            day, week = np.zeros(len(df)), np.zeros(len(df))
            if name == "Random forest":
                pairs = [(s, (None, p)) for s, p in zip(splits, forest_out)]
            else:
                pairs = [(s, o) for (v, s), o in zip(jobs, out) if v == name]
            for (d, _, _, te), o in pairs:
                if d == design:
                    week[te] += o[1] / n
                    day[te] += 0 if o[0] is None else o[0] / n
            sub = df.iloc[test_rows].reset_index(drop=True)
            day_sub = None if name == "Random forest" else day[test_rows]
            rows.append({"validation": design, "model": name,
                         **validation_row(sub, day_sub, week[test_rows], reference)})
            if name == "Rate only":
                reference = day_sub
            if name == "Full model" and design == "new players":
                calibration = calibration_table(sub, day_sub)
    table = pd.DataFrame(rows)
    table.to_csv(OUTPUT / "validation.csv", index=False)
    calibration.to_csv(OUTPUT / "calibration.csv", index=False)
    print(table.round(4).to_string(index=False))
    print(calibration.round(5).to_string(index=False))


def calibration_table(df, day, groups=4) -> pd.DataFrame:
    """Expected against observed onsets in equal-sized groups of predicted risk."""
    q = pd.qcut(pd.Series(day).rank(method="first"), groups, labels=False) + 1
    return (pd.DataFrame({"risk_group": q, "expected": day, "observed": df["target"]})
            .groupby("risk_group").agg(player_days=("observed", "size"),
                                       expected=("expected", "sum"), observed=("observed", "sum"))
            .reset_index())


# ------------------------------------------------------------ prior sensitivity

SENSITIVITY = {
    "Main model": {},
    "Vague baseline only": {"priors": {"published_weight": 0.0}},
    "Published baseline only": {"priors": {"published_weight": 1.0}},
    "Cauchy(0, 2.5) coefficients": {
        # Gelman et al. (2008) scale predictors to sd 0.5; ours have sd 1.
        "priors": {"coef_nu": 1.0, "coef_scale": 1.25, "binary_scale": 2.5}},
    "Tighter coefficients": {"priors": {"coef_scale": 0.25, "binary_scale": 0.75}},
    "Wider player effects": {"priors": {"sigma_scale": 1.5}},
    "7-day episode gap": {"gap": 7},
}


def precision_summary(week: np.ndarray) -> dict:
    low, mid, high = np.percentile(week, [2.5, 50, 97.5], axis=0)
    return {"median_7d_risk": np.median(mid), "median_interval_low": np.median(low),
            "median_interval_high": np.median(high),
            "median_high_to_low_ratio": np.median(high / low)}


def sensitivity_job(name, options, draws):
    options = dict(options)
    teams = rf.load_teams()
    df = build_hazard_data(teams, options.pop("gap", rf.EPISODE_GAP))
    players = pd.Index(sorted(df["player"].unique()))
    baseline = published_baseline(hours_per_day(teams, df))
    r = fit(df, players, baseline, draws=draws, tune=max(draws, 100), cores=1, **options)
    d, row = r["draws"], {"model": name, "onsets": int(df["target"].sum())}
    row["baseline_daily_risk"] = np.median(expit(d["a"]))
    row["player_sd"] = np.median(d["sigma"])
    for f in ["prior_injury", *LOADS, *WELLNESS]:
        lo, mid, hi = np.percentile(np.exp(d["b"][:, FEATURES.index(f)]), [2.5, 50, 97.5])
        row[f"OR_{f}"] = f"{mid:.2f} ({lo:.2f}-{hi:.2f})"
    simulated = simulate_prior(df, players, baseline, options.get("priors", {}))
    row["prior_onsets_90pct"] = "%d-%d" % tuple(np.percentile(simulated, [5, 95]))
    return {**row, **precision_summary(weekly_risk(daily_risk(r, df, players, thin=4))),
            **diagnostics(r["trace"])}


def prior_sensitivity(draws=1000):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    rows = joblib.Parallel(n_jobs=-1)(
        joblib.delayed(sensitivity_job)(k, v, draws) for k, v in SENSITIVITY.items())
    table = pd.DataFrame(rows)
    table.to_csv(OUTPUT / "prior_sensitivity.csv", index=False)
    print(table.round(4).T.to_string())


# ------------------------------------------------------------------ outputs

INK, MUTED, BLUE, ORANGE, GRID = "#0b0b0b", "#52514e", "#2a78d6", "#eb6834", "#e1e0d9"


def style(*axes):
    for ax in axes:
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#c3c2b7")
        ax.tick_params(length=0)
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)


def plot_effects(effects, check, path):
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    e = effects.iloc[::-1].reset_index(drop=True)
    a.hlines(e.index, e["or_low"], e["or_high"], color=BLUE, lw=2)
    a.plot(e["odds_ratio"], e.index, "o", color=BLUE, ms=8)
    a.axvline(1, color=MUTED, lw=1, ls="--")
    ticks = [0.1, 0.25, 0.5, 1, 2, 4, 10, 30]
    a.set_xscale("log")
    a.set_xticks(ticks, [str(t) for t in ticks])
    a.minorticks_off()
    a.set_yticks(e.index, e["label"])
    a.set_xlabel("Odds ratio for injury onset next day, with 95% credible interval")
    a.set_title("Effects (dashed line = no effect)", loc="left")

    c = check.iloc[::-1].reset_index(drop=True)
    b.hlines(c.index, c["low"], c["high"], color=BLUE, lw=2, label="Simulated, 95% interval")
    b.plot(c["simulated_median"], c.index, "o", color=BLUE, ms=8, label="Simulated, median")
    b.plot(c["observed"], c.index, "D", color=ORANGE, ms=8, mec="white", mew=1.5, label="Observed")
    b.set_yticks(c.index, c["statistic"])
    b.set_ylim(-0.6, len(c) - 0.4)
    b.set_xlabel("Count")
    b.set_title("Posterior predictive check on new squads", loc="left")
    b.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.4, -0.3), ncols=3)
    style(a, b)
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)


def plot_players(risk, path, n=3):
    """Risk over time for the players with the most onsets."""
    onsets = risk.groupby("player")["onset_next_day"].sum().sort_values(ascending=False, kind="stable")
    fig, axes = plt.subplots(n, 1, figsize=(11, 7), sharex=True, sharey=True, layout="constrained")
    for ax, name in zip(axes, onsets.index[:n]):
        # Daily index leaves gaps where the player was injured or not reporting.
        g = risk[risk["player"] == name].set_index("date").asfreq("D")
        ax.fill_between(g.index, 100 * g["risk_7d_low"], 100 * g["risk_7d_high"],
                        color=BLUE, alpha=0.2, lw=0, label="95% credible interval")
        ax.plot(g.index, 100 * g["risk_7d"], color=BLUE, lw=2, label="Median")
        hit = g.index[g["onset_next_day"] == 1]
        ax.plot(hit, 100 * g.loc[hit, "risk_7d"], "D", color=ORANGE, ms=8, mec="white",
                mew=1.5, label="Injury started next day")
        ax.set_title(f"Player {name[:10]}", loc="left", fontsize=10)
        style(ax)
        ax.grid(axis="y", color=GRID, lw=0.8)
    axes[0].legend(frameon=False, ncols=3, loc="upper right")
    axes[1].set_ylabel("Risk of injury in next 7 days (%)")
    axes[0].set_ylim(bottom=0)
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)


LABELS = {
    "acute_load": "Load, last 7 days (+1 SD)", "chronic_load": "Load, days 8-28 (+1 SD)",
    "fatigue": "Fatigue score (+1 own SD)", "soreness": "Soreness score (+1 own SD)",
    "sleep_quality": "Sleep quality score (+1 own SD)", "mood": "Mood score (+1 own SD)",
    "prior_injury": "Injured before", "team_a": "Team A v Team B",
}


def main(draws=2000):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": MUTED,
                         "xtick.color": MUTED, "ytick.color": INK})
    teams = rf.load_teams()
    df = build_hazard_data(teams)
    players = pd.Index(sorted(df["player"].unique()))
    hours = hours_per_day(teams, df)
    baseline = published_baseline(hours)
    prior_onsets = simulate_prior(df, players, baseline)

    result = fit(df, players, baseline, draws=draws, tune=max(draws, 100),
                 target_accept=0.99)
    d = result["draws"]
    q = np.percentile(np.exp(d["b"]), [2.5, 50, 97.5], axis=0)
    effects = pd.DataFrame({
        "feature": FEATURES, "label": [LABELS[f] for f in FEATURES],
        "odds_ratio": q[1], "or_low": q[0], "or_high": q[2],
        "p_raises_risk": (d["b"] > 0).mean(axis=0)})
    check = posterior_check(result, df, players)

    h = daily_risk(result, df, players, thin=2)
    week = weekly_risk(h)
    low, mid, high = np.percentile(week, [2.5, 50, 97.5], axis=0)
    risk = df[["team", "player", "date"]].assign(
        onset_next_day=df["target"], risk_next_day=h.mean(axis=0), risk_7d=mid,
        risk_7d_low=low, risk_7d_high=high,
        p_above_threshold=(week > ALERT_THRESHOLD).mean(axis=0))

    info = {
        "player_days_at_risk": len(df), "players": len(players),
        "onsets": int(df["target"].sum()),
        "players_with_onset": int(df.loc[df["target"] == 1, "player"].nunique()),
        "hours_per_day_at_risk": hours,
        "observed_onsets_per_1000h": df["target"].sum() / (hours * len(df)) * 1000,
        "published_daily_risk": float(expit(baseline[0])),
        "missing_predictors": df[FEATURES].isna().mean().round(3).to_dict(),
        "prior_simulated_onsets_5_50_95": np.percentile(prior_onsets, [5, 50, 95]).tolist(),
        "player_sd_2.5_50_97.5": np.percentile(d["sigma"], [2.5, 50, 97.5]).tolist(),
        **precision_summary(week), **diagnostics(result["trace"]),
    }
    print(json.dumps(info, indent=2))
    print(effects.round(3).to_string(index=False))
    print(check.round(3).to_string(index=False))

    effects.to_csv(OUTPUT / "effects.csv", index=False)
    check.to_csv(OUTPUT / "posterior_check.csv", index=False)
    risk.to_csv(OUTPUT / "daily_risk.csv", index=False)
    (OUTPUT / "summary.json").write_text(json.dumps(info, indent=2) + "\n")
    plot_effects(effects, check, OUTPUT / "effects_and_check.png")
    plot_players(risk, OUTPUT / "risk_over_time.png")


if __name__ == "__main__":
    # Imported by name so that parallel workers reuse one compiled model each.
    import bayesian_injury_model as model

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--prior-sensitivity", action="store_true")
    parser.add_argument("--draws", type=int, help="per chain; a small number gives a quick test")
    args = parser.parse_args()
    options = {"draws": args.draws} if args.draws else {}
    if args.validate:
        model.validate(**options, **({"repeats": 1} if args.draws else {}))
    elif args.prior_sensitivity:
        model.prior_sensitivity(**options)
    else:
        model.main(**options)
