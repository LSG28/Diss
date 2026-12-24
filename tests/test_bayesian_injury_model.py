import numpy as np
import pandas as pd
import pytest

import bayesian_injury_model as m
from tests.test_injury_random_forest import make_player


def test_predictors_do_not_use_future_data():
    a, b = make_player(), make_player()
    cut = 60
    for name in ["daily_load", *m.WELLNESS]:
        getattr(b, name).iloc[cut + 1:] = 1
    pd.testing.assert_frame_equal(
        m.player_predictors(a).iloc[: cut + 1], m.player_predictors(b).iloc[: cut + 1])


def test_acute_and_chronic_load_do_not_overlap():
    p = make_player()
    p.daily_load.iloc[:] = 0
    p.daily_load.iloc[50] = 700
    x = m.player_predictors(p)
    assert not ((x["acute_load"] > 0) & (x["chronic_load"] > 0)).any()
    assert x["acute_load"].iloc[56] == 100 and x["chronic_load"].iloc[57] > 0


def test_published_baseline_covers_all_definitions():
    mean, sd = m.published_baseline(1.5)
    # 5.2 and 14.2 per 1000 h over 1.5 h, as in the literature review.
    assert m.expit(mean - sd) == pytest.approx(1 - np.exp(-0.0078))
    assert m.expit(mean + sd) == pytest.approx(1 - np.exp(-0.0213))


def test_weekly_risk_combines_daily_hazards():
    assert m.weekly_risk(np.array([0.1]))[0] == pytest.approx(1 - 0.9 ** 7)


def test_design_matrix_scales_with_reference_and_drops_unused():
    df = pd.DataFrame(1.0, index=range(4), columns=m.FEATURES)
    df["acute_load"] = [0.0, 2.0, 4.0, np.nan]
    x = m.design_matrix(df, df.iloc[:2], use=["acute_load"])
    assert x[:, 0] == pytest.approx([-1 / 2 ** 0.5, 1 / 2 ** 0.5, 3 / 2 ** 0.5, 0])
    assert (x[:, 1:] == 0).all()


def test_model_recovers_known_effects():
    rng = np.random.default_rng(0)
    n, players = 6000, pd.Index([f"P{i}" for i in range(20)])
    df = pd.DataFrame(rng.normal(size=(n, len(m.FEATURES))), columns=m.FEATURES)
    df["player"] = rng.choice(players, n)
    effect = 0.8 * rng.normal(size=20)[players.get_indexer(df["player"])]
    eta = -3 + 0.7 * df["acute_load"] - 0.7 * df["soreness"] + effect
    df["target"] = rng.binomial(1, m.expit(eta))
    r = m.fit(df, players, (-3.0, 0.5), chains=2, cores=1, draws=300, tune=300)
    low, high = np.percentile(r["draws"]["b"], [0.5, 99.5], axis=0)
    truth = [{"acute_load": 0.7, "soreness": -0.7}.get(f, 0.0) for f in m.FEATURES]
    assert ((low < truth) & (truth < high)).all()
    assert (r["draws"]["sigma"] > 0).all()
    assert 0.4 < np.median(r["draws"]["sigma"]) < 1.4
