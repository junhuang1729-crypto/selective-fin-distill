"""Check whether the entropy components rank human disagreement in held-out news."""

import numpy as np
import pandas as pd
from src.predict import index, fold
from src.metrics import components, margin, interval_test
from src.inference import adjustment, B
from src.benchmark import write_table


def weighted_auc_parts(x):
    order = np.argsort(x, kind="stable")
    starts = np.r_[0, np.flatnonzero(np.diff(x[order])) + 1]
    return order, starts


def weighted_auc(mask, weight, parts):
    order, starts = parts
    # Pair credit is 1 if the positive has larger score, half for ties.
    yes = np.add.reduceat((mask * weight)[order], starts)
    no = np.add.reduceat(((~mask) * weight)[order], starts)
    return np.sum(yes * (np.cumsum(no) - no * 0.5)) / (np.sum(yes) * np.sum(no))


def main():
    rows, split = index()
    arr = np.empty((len(split), 5))
    for f in range(5):
        obj = fold("kd", f, rows, split)
        p = obj.scaled[:, obj.test]
        h, a, i = components(p)
        arr[obj.test] = np.column_stack([1 - margin(p[0]), h, a, i, p[0].argmax(1)])
    frame = rows.iloc[: len(split)]
    truth = {
        "nonunanimous": frame.tier.values < 3,
        "weakest": frame.tier.values == 0,
        "single_error": frame.y.values != arr[:, 4],
    }
    parts = {
        name: weighted_auc_parts(arr[:, j])
        for j, name in enumerate(["one_minus_margin", "total", "within", "mi"])
    }
    groups = split.group.to_numpy()
    g = groups.max() + 1

    def stat(w):
        return np.array(
            [[weighted_auc(mask, w, sort) for sort in parts.values()] for mask in truth.values()]
        )

    actual = stat(np.ones(len(split)))
    rng = np.random.default_rng(3455)
    boot = np.stack(
        [stat(np.bincount(rng.integers(0, g, size=g), minlength=g)[groups]) for _ in range(B)]
    )
    records = []
    for j, target in enumerate(truth):
        for k, signal in enumerate(parts):
            scores = boot[:, j, k]
            data = interval_test(actual[j, k] - 0.5, scores - 0.5)
            for name in ["estimate", "lo", "hi"]:
                data[name] += 0.5
            records.append(dict(target=target, signal=signal, family="auc", **data))
        records.append(
            dict(
                target=target,
                signal="within_minus_mi",
                family="difference",
                **interval_test(actual[j, 2] - actual[j, 3], boot[:, j, 2] - boot[:, j, 3]),
            )
        )
    summary = adjustment(pd.DataFrame(records), ["family"])
    write_table("annotation_alignment", summary)
    print(summary.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
