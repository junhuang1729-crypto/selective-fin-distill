"""Exploratory alternative arbiters evaluated on precisely the same held-out cases.

The primary cascade is unchanged. Only the prediction on the middle band varies.
No training labels, test agreement, or cost estimates enter the routing decision.
"""

from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.special import softmax

from src.metrics import interval_test
from src.inference import B, adjustment


def compare_arbiters(rows, outputs, teacher):
    score = softmax(teacher["logits"].astype(float) / 1.5, axis=-1).mean(0)
    labels = {name: outputs[name]["p"].argmax(1) for name in ("l2", "ce", "ce_ens", "kd_ens")}
    labels["teacher_mean"] = np.full(len(rows), -1)
    labels["teacher_mean"][teacher["idx"]] = score.argmax(1)
    router = outputs["kd"]
    records = []
    for domain in ["fpb", "twitter"]:
        ids = np.flatnonzero(rows.domain == domain)
        gate = router["gate"][ids]
        y = rows.y.values[ids]
        base = router["p"][ids].argmax(1) == y
        mid = gate == 1
        auto = gate != 2
        # Only the middle-band conditional contrast is tested. Resample occupied groups.
        key = "group" if domain == "fpb" else "hash"
        _, group = np.unique(rows.loc[ids[mid], key].to_numpy(), return_inverse=True)
        n_groups = group.max() + 1
        draws = np.random.default_rng(942).integers(0, n_groups, size=(B, n_groups), dtype=np.int32)
        size = np.bincount(group)[draws].sum(1)
        for name, pred in labels.items():
            assert np.all(pred[ids] >= 0)
            success = pred[ids] == y
            delta = success[mid].astype(int) - base[mid].astype(int)
            change = np.bincount(group, weights=delta)[draws].sum(1) / size
            hybrid = np.where(mid, success, base)
            records.append(
                dict(
                    domain=domain,
                    arbiter=name,
                    n_middle=int(mid.sum()),
                    n_groups=int(n_groups),
                    corrected=int((delta == 1).sum()),
                    spoiled=int((delta == -1).sum()),
                    encoder_middle=base[mid].mean(),
                    arbiter_middle=success[mid].mean(),
                    automated_coverage=auto.mean(),
                    encoder_automated=base[auto].mean(),
                    hybrid_automated=hybrid[auto].mean(),
                    **interval_test(delta.mean(), change),
                )
            )
    return adjustment(pd.DataFrame(records))
