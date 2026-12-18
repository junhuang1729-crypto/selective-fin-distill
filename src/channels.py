"""Exploratory checks for mechanical overlap, aggregation and the novelty history.

No model training or choice of the primary specification occurs here.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.benchmark import write_table
from src.inference import (
    B,
    TARGETS,
    adjustment,
    controls_for,
    infer_vector,
    partial_rows,
    residual_correlations,
)
from src.markets import CORE, EXPOSURES
from src.metrics import blocks, components
from src.predict import fold


def independent_proxy(panel, rows, split):
    """The gate's own seed cannot enter the four-seed signals or neural controls."""
    source = fold("kd", 0, rows, split)
    loc = rows.domain.eq("fed")
    p = source.scaled[1:, loc.to_numpy()]
    assert len(p) == 4
    h, a, i = components(p)
    q = p.mean(axis=0)
    s = q[:, 2] - q[:, 0]
    sent = pd.DataFrame(
        dict(date=pd.to_datetime(rows.loc[loc, "date"]).values, total=h, within=a, mi=i, sentiment=s)
    )
    group = sent.groupby("date")
    event = group.mean()
    event["dispersion"] = group.sentiment.var(ddof=0)
    out = panel.copy()
    assert np.array_equal(out.date.to_numpy(), event.index.to_numpy())
    out[event.columns] = event.to_numpy()
    return out


def conditional_shares(corr):
    """Allocate the R-squared of residual referral to two regressors, averaging both orders."""
    # Variables in the matrix are A, I and referral, each projected off the same controls.
    c = corr[:, 0, 1]
    a = corr[:, 0, 2]
    i = corr[:, 1, 2]
    joint = (a * a + i * i - 2 * a * i * c) / (1 - c * c)
    a_part = 0.5 * (a * a + joint - i * i)
    i_part = 0.5 * (i * i + joint - a * a)
    np.testing.assert_allclose(a_part + i_part, joint, atol=1e-12)
    assert np.all((joint >= 0) & (joint <= 1 + 1e-10))
    return dict(A=a_part, I=i_part, both=joint)


def channels(panel, rows, split):
    """Descriptive adjustment, with identical event blocks across the nested projections."""
    estimates, shares = [], []
    controls = [
        ("base", []),
        ("given_A", ["within"]),
        ("given_I", ["mi"]),
        ("given_A_I", ["within", "mi"]),
    ]
    draws = blocks(len(panel), 8, B, 294)
    for setting, data in [
        ("all_five", panel),
        ("exclude_gate_seed", independent_proxy(panel, rows, split)),
    ]:
        matrix = residual_correlations(data, ["within", "mi"], "rejection", CORE, draws)
        r2 = conditional_shares(matrix)
        for k, v in r2.items():
            low, high = np.quantile(v[1:], [0.025, 0.975])
            shares.append(dict(setting=setting, component=k, fraction=v[0], lo=low, hi=high))
        for label, added in controls:
            coef = residual_correlations(data, ["rejection"], "crisis", CORE + added, draws)[:, 0, -1]
            estimates.append(dict(setting=setting, spec=label, **infer_vector(coef)))
            if label == "base":
                original = coef
            else:
                estimates.append(
                    dict(setting=setting, spec=label + "_minus_base", **infer_vector(coef - original))
                )
        for key in ["within", "mi"]:
            r = residual_correlations(data, [key], "crisis", CORE, draws)[:, 0, -1]
            estimates.append(dict(setting=setting, spec=key, **infer_vector(r)))
    return adjustment(pd.DataFrame(estimates)), pd.DataFrame(shares)


def horizon_sensitivity(panel):
    """Compare prior-only 8-report, 24-report and expanding input novelty proxies."""
    text_market = [k for k in CORE if k not in ("novelty", "tfidf")]
    settings = {
        "short": ["novelty_short", "tfidf_short"],
        "reference": ["novelty", "tfidf"],
        "expanding": ["novelty_expanding", "tfidf_expanding"],
    }
    settings["all"] = sum(settings.values(), [])
    tests = []
    for k, additions in settings.items():
        for r in partial_rows(panel, "crisis", EXPOSURES, text_market + additions):
            tests.append(dict(setting=k, **r))
    return adjustment(pd.DataFrame(tests))


def aggregation(panel):
    tests = []
    for y in TARGETS:
        tests.extend(partial_rows(panel, y, ["between", "pooled_entropy"], controls_for(y)))
    return adjustment(pd.DataFrame(tests))


def audit_channels(panel, rows, split):
    results, shares = channels(panel, rows, split)
    write_table("channel_adjustment", results)
    write_table("channel_shares", shares)
    write_table("novelty_horizons", horizon_sensitivity(panel))
    write_table("aggregation", aggregation(panel))
