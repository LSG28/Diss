from types import SimpleNamespace

import numpy as np
import pandas as pd

from injury_random_forest import (
    WELLNESS, build_features, build_player_table, episode_onsets, injury_dates,
)

DAYS = pd.date_range("2020-01-01", periods=120)


def make_player(injuries=(), seed=0):
    rng = np.random.default_rng(seed)
    return SimpleNamespace(
        name="P1",
        daily_load=pd.Series(rng.integers(0, 900, len(DAYS)), index=DAYS),
        injuries=[SimpleNamespace(timestamp=d) for d in injuries],
        **{w: pd.Series(rng.integers(1, 6, len(DAYS)), index=DAYS) for w in WELLNESS},
    )


def test_repeated_reports_are_one_episode():
    p = make_player(["01.03.2020", "20.02.2020", "20.02.2020", "10.04.2020"])
    onsets = episode_onsets(injury_dates(p), gap=14)
    assert list(onsets) == [pd.Timestamp("2020-02-20"), pd.Timestamp("2020-04-10")]


def test_target_covers_only_the_days_before_onset():
    table = build_player_table(make_player(["20.02.2020"]), "T", horizon=7, gap=14)
    positive = table.loc[table["target"] == 1, "date"]
    assert list(positive) == list(pd.date_range("2020-02-13", "2020-02-19"))


def test_injured_days_and_unobserved_windows_are_excluded():
    table = build_player_table(make_player(["20.02.2020"]), "T", horizon=7, gap=14)
    assert not table["date"].between("2020-02-20", "2020-03-05").any()
    assert table["date"].max() == DAYS[-1] - pd.Timedelta(days=7)


def test_features_do_not_use_future_data():
    a, b = make_player(), make_player()
    cut = 60
    for name in ["daily_load", *WELLNESS]:
        getattr(b, name).iloc[cut + 1:] = 1
    pd.testing.assert_frame_equal(
        build_features(a).iloc[: cut + 1], build_features(b).iloc[: cut + 1]
    )


def test_injury_history_is_not_known_in_advance():
    table = build_player_table(make_player(["20.02.2020"]), "T", horizon=7, gap=14)
    before = table[table["date"] < "2020-02-20"]
    assert (before["prior_episodes"] == 0).all()
    assert (before["days_since_injury"] == 999).all()
