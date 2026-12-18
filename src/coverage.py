"""Does the crisis-window association depend on the referral threshold?

A descriptive policy sweep. All thresholds use the inner calibration split.
Every threshold shares the same bootstrap draw and the same nuisance controls.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.benchmark import write_table
from src.inference import B, adjustment, residual_correlations, infer_vector
from src.markets import CORE
from src.metrics import blocks, margin
from src.predict import fold


def policy_grid(rows, split):
    targets = np.arange(50, 96)
    quantiles = (100 - targets) / 100
    direct = np.zeros((len(rows), len(quantiles)), bool)
    ok = np.zeros(len(rows), bool)
    assigned = np.zeros(len(rows), int)
    for f in range(5):
        x = fold("kd", f, rows, split)
        probs = x.scaled[0]
        take = np.r_[x.test, np.arange(len(split), len(rows))] if f == 0 else x.test
        thresholds = np.quantile(margin(probs[x.cal]), quantiles)
        direct[take] = margin(probs[take])[:, None] >= thresholds[None, :]
        ok[take] = probs[take].argmax(1) == rows.y.values[take]
        assigned[take] += 1
    assert (assigned == 1).all()
    assert not np.any(direct[:, :-1] & ~direct[:, 1:])
    return targets, direct, ok


def policy_sweep(panel, rows, split):
    targets, direct, ok = policy_grid(rows, split)
    fb = rows.domain.eq("fpb").values
    tw = rows.domain.eq("twitter").values
    fs = rows.domain.eq("fed").values
    fp = rows.domain.eq("paragraph").values
    nonunanimous = rows.tier.values < 3
    weakest = rows.tier.values == 0
    cols = ["q" + str(v) for v in targets]
    events = pd.DataFrame((~direct[fs]).astype(float), columns=cols)
    events["date"] = pd.to_datetime(rows.loc[fs, "date"]).values
    r = events.groupby("date").mean()
    np.testing.assert_array_equal(r.index.values, panel.date.values)
    np.testing.assert_array_equal(r["q80"], panel.rejection)
    combined = panel[CORE + ["crisis"]].copy()
    combined[cols] = r.values
    sample = blocks(len(combined), 8, B, 294)
    # Group columns to bound peak memory for CPU-only replication.
    pieces = []
    for group in np.array_split(cols, 4):
        out = residual_correlations(combined, group.tolist(), "crisis", CORE, sample)
        pieces.append(out[:, :-1, -1])
    matrix = np.column_stack(pieces)
    assert np.isfinite(matrix).all()
    maxima = np.max(np.abs(matrix[1:] - matrix[0]), axis=1)
    radius = np.quantile(maxima, 0.95)
    records = []
    for j, c in enumerate(targets):
        auto = direct[:, j]
        accept = fb & auto
        reject = fb & ~auto
        base = nonunanimous[accept].mean()
        rev = nonunanimous[reject].mean()
        value = matrix[0, j]
        records.append(
            dict(
                target=int(c),
                news_n=int(accept.sum()),
                news_coverage=auto[fb].mean(),
                news_accuracy=ok[accept].mean(),
                nonunanimous_direct=base,
                nonunanimous_review=rev,
                ratio=rev / base,
                weakest_ratio=weakest[reject].mean() / weakest[accept].mean(),
                news_error_capture=reject[fb & ~ok].mean(),
                posts_referral=(~auto[tw]).mean(),
                posts_accuracy=ok[tw & auto].mean(),
                sentences_referral=(~auto[fs]).mean(),
                paragraphs_referral=(~auto[fp]).mean(),
                release_referral=r.iloc[:, j].mean(),
                **infer_vector(matrix[:, j]),
                simultaneous_lo=max(-1.0, value - radius),
                simultaneous_hi=min(1.0, value + radius),
                p_max=(1 + np.count_nonzero(maxima >= abs(value))) / (len(maxima) + 1),
            )
        )
    return adjustment(pd.DataFrame(records))


def main():
    from src.predict import documents, index
    from src.markets import prices, vintages, events

    rows, split = index()
    docs, _ = documents("kd", 0, rows, split)
    panel = events(prices(), vintages(), docs)
    tab = policy_sweep(panel, rows, split)
    write_table("coverage_sweep", tab)
    print(
        tab.iloc[::5][["target", "news_accuracy", "estimate", "lo", "hi", "p_holm", "p_max"]]
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
