import numpy as np
import pandas as pd
from src.forecast import expanding, PRICE
from src.markets import targets, daily_features, asof_vintage, historical_values
from src.novelty import rolling_novelty


def synthetic():
    dates = pd.bdate_range("2018-01-01", periods=1600)
    rng = np.random.default_rng(11)
    market = pd.DataFrame(
        {
            "SPX": 100 * np.exp(rng.normal(0, 0.01, len(dates)).cumsum()),
            "VIX": 18 + rng.random(len(dates)),
        },
        index=dates,
    )
    texts = pd.DataFrame({"date": dates[::25], "sentiment": rng.random(len(dates[::25]))})
    return market, texts


def test_price_prefix_and_predictions_bit_exact():
    m, d = synthetic()

    def run(mkt, docs):
        feat = daily_features(mkt, docs)
        f = targets(mkt, 20)
        pred = expanding(
            feat.assign(origin=feat.index, outcome=f.rv, maturity=f.maturity),
            PRICE + ["sentiment"],
            2020,
        )
        return feat, pred

    full, all_predictions = run(m, d)
    for n in [631, 976, 1267]:
        cut, short = run(m.iloc[:n], d[d.date < m.index[n]])
        pd.testing.assert_frame_equal(cut, full.loc[cut.index], check_exact=True)
        assert (
            np.max(np.abs(cut[PRICE].dropna().values - full.loc[cut.index, PRICE].dropna().values))
            == 0.0
        )
        obs = all_predictions[all_predictions.origin < m.index[n]]
        assert np.max(np.abs(short.estimate.values - obs.estimate.values)) == 0.0
        assert (short.last_train_maturity < short.origin).all()


def test_first_allowed_close_and_release():
    m, d = synthetic()
    feat = daily_features(m, d)
    e = 150
    assert feat.loc[m.index[e + 1], "date"] == m.index[e - 25]
    assert feat.loc[m.index[e + 2], "date"] == m.index[e]
    assert feat.loc[m.index[e + 2], "cutoff"] == m.index[e + 1]
    late = m.copy()
    late.loc[m.index[e] :, "SPX"] *= 2.0
    shocked = daily_features(late, d)
    pd.testing.assert_frame_equal(feat.loc[: m.index[e]], shocked.loc[: m.index[e]], check_exact=True)


def test_targets_have_correct_first_close_and_right_censor():
    idx = pd.bdate_range("2024-01-01", periods=5)
    m = pd.DataFrame({"SPX": [100.0, 120.0, 90.0, 108.0, 70.0]}, index=idx)
    tgt = targets(m, 2)
    assert tgt.loc[idx[1], "maturity"] == idx[2]
    assert tgt.loc[idx[1], "dd"] == 0.25
    np.testing.assert_allclose(
        tgt.loc[idx[2], "rv"], np.sqrt(252 * np.mean(np.log([90 / 120, 108 / 90]) ** 2))
    )
    assert pd.isna(tgt.loc[idx[-1], "rv"])


def test_vintage_is_publication_not_observation():
    table = pd.DataFrame(
        {
            "family": ["NFCI"] * 2,
            "version": [5, 5],
            "period_end": pd.to_datetime(["2020-03-06", "2020-03-13"]),
            "available": pd.to_datetime(["2020-03-11", "2020-03-18"]),
            "value": [0.2, 1.3],
        }
    )
    q = asof_vintage(
        table,
        "NFCI",
        pd.to_datetime(["2020-03-10", "2020-03-18", "2020-03-19", "2020-04-03"]),
        "2020-03-25",
    )
    assert pd.isna(q.value[0]) and q.value[1] == 0.2 and q.value[2] == 1.3 and pd.isna(q.value[3])


def test_day_of_week_gap_uses_last_prior_print():
    d = pd.Series([22.0, 31.0], index=pd.to_datetime(["2020-03-06", "2020-03-09"]))
    assert historical_values(d, ["2020-03-08", "2020-03-09"], "2020-03-09").tolist() == [22.0, 22.0]


def test_novelty_prefix_and_no_self_fit():
    dates = pd.date_range("2002-01-01", periods=11, freq="30D")
    warm = {d: "earnings moved higher" for d in dates[:4]}
    current = {d: "earnings moved higher" for d in dates[4:]}
    current[dates[6]] = "unexpected liquidity intervention"
    a = rolling_novelty(current, warm, window=4)
    current[dates[-1]] = "a change far in the future"
    b = rolling_novelty(current, warm, window=4)
    pd.testing.assert_frame_equal(a.iloc[:-1], b.iloc[:-1], check_exact=True)
    assert a.novelty[2] > a.novelty[1] and a.unseen[2] == 1.0
    assert (a.reference_end < a.date).all()
