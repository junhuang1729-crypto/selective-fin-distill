"""Exploratory stress tests prompted by the direction of the crisis-window coefficient.

These are falsification checks, not independent replications or prespecified primary tests.
"""

from __future__ import annotations
import numpy as np
import pandas as pd
from src.metrics import blocks, holm
from src.inference import B, adjustment, partial_rows, residual_correlations, weights, infer_vector
from src.markets import CORE, EXPOSURES, WINDOWS
from src.benchmark import write_table


def window_mask(dates, pad=0, windows=WINDOWS):
    months = pd.DatetimeIndex(dates).to_period("M")
    flag = np.zeros(len(months), dtype=bool)
    for _, a, b in windows:
        lo = pd.Period(a, freq="M") - pad
        hi = pd.Period(b, freq="M") + pad
        if hi >= lo:
            flag |= (months >= lo) & (months <= hi)
    return flag.astype(float)


def rotation(panel):
    """Shift the entire monthly mask, preserving lengths, gaps and consecutive stress months."""
    idx = pd.period_range(panel.date.min(), panel.date.max(), freq="M")
    calendar = window_mask(idx.to_timestamp())
    at = idx.get_indexer(panel.date.dt.to_period("M"))
    rows = []
    for i in range(len(calendar)):
        mask = np.roll(calendar, i)[at]
        if not i:
            assert np.array_equal(mask, panel.crisis)
        table = panel.assign(label=mask)
        rr = residual_correlations(table, EXPOSURES, "label", CORE)[0, :-1, -1]
        rows.append(dict(months=i, n=int(mask.sum()), **dict(zip(EXPOSURES, rr))))
    d = pd.DataFrame(rows)
    cutoff = d.loc[0, EXPOSURES].abs()
    p = (d[EXPOSURES].abs() >= cutoff - 1e-12).mean()
    return d, pd.DataFrame(
        dict(
            signal=EXPOSURES,
            r=d.iloc[0][EXPOSURES].values,
            shifts=len(d),
            p=p.values,
            p_holm=holm(p.values),
        )
    )


def state_falsification(panel, mkt):
    data = panel.copy()
    assert np.array_equal(window_mask(panel.date), data.crisis.values)
    dd = 1 - mkt.SPX / mkt.SPX.rolling(252, min_periods=120).max()
    data["drawdown10"] = (dd.reindex(data.previous_close).to_numpy() >= 0.1).astype(int)
    data["recession"] = window_mask(
        data.date, windows=[x for x in WINDOWS if x[0] in ["GFC", "Pandemic"]]
    )
    data["wide1"] = window_mask(data.date, 1)
    data["wide3"] = window_mask(data.date, 3)
    data["narrow1"] = window_mask(data.date, -1)
    data["vix25"] = (data.vix >= 25).astype(int)
    data["rv_floor"] = (data.log_rv >= np.log(0.25)).astype(int)
    rows = []
    for key in ["narrow1", "wide1", "wide3", "recession", "drawdown10", "vix25", "rv_floor"]:
        controls = [
            x
            for x in CORE
            if not ((x == "log_vix" and key == "vix25") or (x == "log_rv" and key == "rv_floor"))
        ]
        for r in partial_rows(data, key, EXPOSURES, controls):
            rows.append(dict(**r, positives=int(data[key].sum())))
    return adjustment(pd.DataFrame(rows))


def additional_controls(panel):
    df = panel.copy()
    df["vix2"] = (df.log_vix - df.log_vix.mean()) ** 2
    df["rv2"] = (df.log_rv - df.log_rv.mean()) ** 2
    df["trend2"] = df.trend**2
    df["trend3"] = df.trend**3
    df["longform"] = (df.date >= "2009-01-01").astype(int)
    df["new_style"] = (df.date >= "2026-06-01").astype(int)
    ctrl = {
        "dictionary_only": [x for x in CORE if x not in ["sentiment", "dispersion"]],
        "neural_only": [x for x in CORE if x not in ["lm_mean", "lm_var"]],
        "trigram_only": [x for x in CORE if x != "tfidf"],
        "tfidf_only": [x for x in CORE if x != "novelty"],
        "nonlinear": CORE + ["vix2", "rv2", "trend2", "trend3"],
        "template": CORE + ["reused", "lm_uncertain", "longform", "new_style"],
        "polarity_mass": CORE + ["p_neu"],
        "votes_not_threshold": CORE,
    }
    records = []
    for key, cols in ctrl.items():
        signals = (
            EXPOSURES
            if key != "votes_not_threshold"
            else ["reject_mix", "reject_seedavg", "reject10", "reject30"]
        )
        for result in partial_rows(df, "crisis", signals, cols):
            records.append(dict(**result, specification=key))
    return adjustment(pd.DataFrame(records))


def moments(panel):
    """Entropy chain rule and adjusted shifts, in native units, using identical block draws."""
    signals = [
        "rejection",
        "total",
        "within",
        "mi",
        "between",
        "pooled_entropy",
        "dispersion",
        "sentiment",
        "lm_mean",
        "novelty",
        "tfidf",
        "neg_rate",
        "reused",
    ]
    var = panel[signals].to_numpy()
    flag = panel.crisis.values
    draws = blocks(len(panel), 8, B, 294)
    w = weights(len(panel), draws)
    estimates = []
    for group in [0, 1]:
        q = w * (flag == group)
        estimates.append((q @ var) / q.sum(axis=1, keepdims=True))
    diff = estimates[1] - estimates[0]
    np.testing.assert_allclose(diff[:, 5], diff[:, 2] + diff[:, 3] + diff[:, 4], atol=2e-12)
    records = []
    for j, key in enumerate(signals):
        records.append(
            dict(
                signal=key,
                normal=estimates[0][0, j],
                crisis=estimates[1][0, j],
                **infer_vector(diff[:, j]),
            )
        )
    # Fit a linear descriptive model of each signal on crisis and the same nuisance variables.
    raw = panel[CORE].values
    z = np.column_stack([np.ones(len(panel)), flag, (raw - raw.mean(0)) / raw.std(0)])
    y = panel[EXPOSURES].values
    gram = (w @ (z[:, :, None] * z[:, None, :]).reshape(len(panel), -1)).reshape(len(w), z.shape[1], -1)
    rhs = (w @ (z[:, :, None] * y[:, None, :]).reshape(len(panel), -1)).reshape(len(w), z.shape[1], -1)
    beta = (np.linalg.pinv(gram, hermitian=True, rcond=1e-10) @ rhs)[:, 1, :]
    slopes = [dict(signal=k, **infer_vector(beta[:, j])) for j, k in enumerate(EXPOSURES)]
    return adjustment(pd.DataFrame(records)), adjustment(pd.DataFrame(slopes))


def composition_decomposition(panel, sents):
    # Every release gets weight one, every sentence within release gets weight 1/n.
    df = sents.merge(panel[["date", "crisis", "sentences"]], on="date", validate="many_to_one")
    df["mass"] = 1 / df.sentences
    df["referral"] = df.rejection * df.mass
    details = []
    for label in ["predicted", "reused"]:
        tab = df.groupby(["crisis", label])[["mass", "referral"]].sum()
        tab["rate"] = tab.referral / tab.mass
        tab["w"] = tab.mass / tab.mass.groupby(level=0).transform("sum")
        a, b = tab.loc[0], tab.loc[1]
        mix = (b.w - a.w) * (b.rate + a.rate) / 2
        inside = (b.rate - a.rate) * (b.w + a.w) / 2
        assert (
            abs((mix + inside).sum() - panel.groupby("crisis").rejection.mean().diff().iloc[-1]) < 1e-12
        )
        for group in a.index:
            details.append(
                dict(
                    variable=label,
                    group=group,
                    normal_w=a.w[group],
                    crisis_w=b.w[group],
                    normal_r=a.rate[group],
                    crisis_r=b.rate[group],
                    mix=mix[group],
                    within=inside[group],
                )
            )
    return pd.DataFrame(details)


def diagnose(panel, sents, mkt):
    calendar, rot = rotation(panel)
    write_table("placebo_schedule", calendar)
    write_table("rotation", rot)
    write_table("definitions", state_falsification(panel, mkt))
    write_table("additional_controls", additional_controls(panel))
    marginal, adjusted = moments(panel)
    write_table("crisis_means", marginal)
    write_table("crisis_slopes", adjusted)
    write_table("composition", composition_decomposition(panel, sents))
