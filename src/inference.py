"""Paired block inference for residual correlations and conditional comparisons."""

from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.stats import kruskal
from src.metrics import blocks, holm, interval_test
from src.markets import CORE, EXPOSURES

B = 4999
TARGETS = ["crisis", "STLFSI", "NFCI", "log_fwd20", "STLFSI_future", "NFCI_future"]


def adjustment(df, group_columns=None):
    out = df.copy()
    if group_columns:
        out["p_holm"] = out.groupby(group_columns, dropna=False)["p"].transform(
            lambda s: holm(s.to_numpy())
        )
    else:
        out["p_holm"] = holm(out.p)
    return out


def controls_for(target, base=CORE):
    extra = []
    if target.startswith("STLFSI"):
        extra.extend(["version2", "version3", "version4"])
    if target.endswith("_future"):
        extra.append(target.replace("_future", ""))
    return list(dict.fromkeys(list(base) + extra))


def weights(n, draws):
    w = np.zeros((len(draws) + 1, n), float)
    w[0] = 1
    np.add.at(w, (np.arange(1, len(w))[:, None], draws), 1)
    return w


def residual_correlations(sample, xcols, target, controls, draws=None):
    """FWL by batched weighted cross-products. Each draw refits both projections.

    A Moore-Penrose inverse handles a version indicator omitted by a resample.
    The output contains the full residual correlation matrix with y as the last column.
    """
    if draws is not None and len(draws) > 5000:
        # Use one full-sample row, then concatenate only the paired bootstrap rows.
        parts = [residual_correlations(sample, xcols, target, controls)]
        for i in range(0, len(draws), 5000):
            parts.append(
                residual_correlations(sample, xcols, target, controls, draws[i : i + 5000])[1:]
            )
        return np.concatenate(parts)
    allvars = controls + xcols + [target]
    assert len(set(allvars)) == len(allvars)
    v = sample[allvars].to_numpy(dtype=np.float64)
    assert np.isfinite(v).all()
    v = (v - v.mean(0)) / np.maximum(v.std(0), 1.0e-12)
    v = np.column_stack([np.ones(len(v)), v])
    k = len(controls) + 1
    n, p = v.shape
    if draws is None:
        w = np.ones((1, n))
    else:
        w = weights(n, draws)
    gram = (w @ (v[:, :, None] * v[:, None, :]).reshape(n, -1)).reshape(-1, p, p)
    z = gram[:, :k, :k]
    b = gram[:, :k, k:]
    schur = gram[:, k:, k:] - b.transpose(0, 2, 1) @ np.linalg.pinv(z, hermitian=True, rcond=1e-10) @ b
    norms = np.sqrt(np.maximum(0, schur.diagonal(axis1=1, axis2=2)))
    valid = norms > 1.0e-5
    denom = norms[:, :, None] * norms[:, None, :]
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = np.where(valid[:, :, None] & valid[:, None, :], schur / denom, np.nan)
    return np.clip(corr, -1, 1)


def infer_vector(vec):
    valid = vec[1:][np.isfinite(vec[1:])]
    assert len(valid) >= 0.95 * (len(vec) - 1)
    return dict(**interval_test(vec[0], valid), draws=len(valid))


def partial_rows(
    data, target, signals, controls, block=8, draw_count=B, seed=294, contrasts=False, draws=None
):
    sample = data[signals + [target] + controls].dropna().reset_index(drop=True)
    n = len(sample)
    assert n > 3 * (len(controls) + 1)
    if draws is None:
        draws = blocks(n, block, draw_count, seed)
    matrix = residual_correlations(sample, signals, target, controls, draws)

    def row(name, vec, family):
        return dict(
            target=target,
            signal=name,
            n=n,
            block=block,
            family=family,
            controls=" ".join(controls),
            **infer_vector(vec),
        )

    results = [row(name, matrix[:, j, -1], "individual") for j, name in enumerate(signals)]
    if contrasts:
        a, i = signals.index("within"), signals.index("mi")
        x, y = matrix[:, a, -1], matrix[:, i, -1]
        xy = matrix[:, a, i]
        results.append(row("within_minus_mi", x - y, "difference"))
        for name, r1, r2 in [("within_given_mi", x, y), ("mi_given_within", y, x)]:
            partial = (r1 - xy * r2) / np.sqrt(np.maximum((1 - xy**2) * (1 - r2**2), 1e-12))
            results.append(row(name, partial, "joint"))
    return results


def increment(panel, block=8, draw_count=B):
    records = []
    for target in TARGETS:
        records.extend(
            partial_rows(
                panel, target, EXPOSURES, controls_for(target), block, draw_count, contrasts=True
            )
        )
    return adjustment(pd.DataFrame(records), ["family"])


def precision_audit(panel, draw_count=99999):
    """Longer, independently seeded repeat of all primary-family resampling calculations.

    Bracket the Monte Carlo tail probabilities using exact binomial intervals and
    propagate the simultaneous bounds through the monotone Holm adjustment.
    The intervals quantify Monte Carlo error only, conditional on the observed sample.
    """
    from scipy.stats import beta

    records = []
    for y in TARGETS:
        records.extend(
            partial_rows(
                panel,
                y,
                EXPOSURES,
                controls_for(y),
                block=8,
                draw_count=draw_count,
                seed=92044,
                contrasts=True,
            )
        )
    result = adjustment(pd.DataFrame(records), ["family"])
    n = result.draws.to_numpy()
    k = np.rint(result.p.to_numpy() * (n + 1) - 1).astype(int)
    assert np.all((k >= 0) & (k <= n))
    result["extreme"] = k
    tail = 0.025 / len(result)
    result["mc_lo"] = np.where(k == 0, 0, beta.ppf(tail, k, n - k + 1))
    result["mc_hi"] = np.where(k == n, 1, beta.ppf(1 - tail, k + 1, n - k))
    for field in ["mc_lo", "mc_hi"]:
        result[field + "_holm"] = result.groupby("family")[field].transform(
            lambda s: holm(s.to_numpy())
        )
    return result


def stripped(panel):
    # Stages of the control adjustment on a common, target-specific sample.
    stages = {
        "raw": [],
        "length_tone": ["log_words", "log_sentences", "sentiment", "dispersion", "lm_mean", "lm_var"],
        "add_novelty": CORE[:8],
        "all_except_novelty": [x for x in CORE if x not in ["novelty", "tfidf"]],
        "full": CORE,
        "extra_design": CORE + ["reused", "lm_uncertain", "unseen", "nearest"],
    }
    results = []
    for target in TARGETS:
        complete = panel.dropna(
            subset=EXPOSURES + controls_for(target, stages["extra_design"]) + [target]
        )
        for label, base in stages.items():
            ctrl = [] if label == "raw" else controls_for(target, base)
            tmp = partial_rows(complete, target, EXPOSURES, ctrl)
            results.extend(dict(**r, stage=label) for r in tmp)
    return adjustment(pd.DataFrame(results), ["stage"])


def lead_lag(panel):
    """Signs are relative to the statement. 'future' means text changes lead price changes."""
    df = panel.copy()
    base = [
        "log_words",
        "log_sentences",
        "sentiment",
        "dispersion",
        "lm_mean",
        "lm_var",
        "novelty",
        "tfidf",
    ]
    for key in base:
        df["d_" + key] = df[key].diff()
    ctrl = ["d_" + key for key in base] + ["trend"]
    results = []
    for market in ["log_vix", "log_rv", "STLFSI", "NFCI"]:
        for segment in ["past", "center", "future"]:
            target = "d_" + market + "_" + segment
            signals = ["d_rejection", "d_within", "d_mi"]
            tmp = partial_rows(df, target, signals, ctrl)
            results.extend(dict(**r, segment=segment, market=market) for r in tmp)
    return adjustment(pd.DataFrame(results))


def quarters(panel):
    cols = ["vix", "sentiment", "rejection", "entropy_single", "total", "within", "mi"]
    q = panel[cols].groupby(panel.date.dt.to_period("Q")).mean()
    q["state"] = pd.cut(q.vix, [-np.inf, 15, 25, np.inf], right=False, labels=["low", "middle", "high"])
    records = []
    names = ["low", "middle", "high"]
    for key in ["sentiment", "rejection", "entropy_single", "total", "within", "mi"]:
        labels = q.state.to_numpy()
        val = q[key].values
        subsets = [val[labels == label] for label in names]
        h, p = kruskal(*subsets)
        shifted = [
            kruskal(*[np.roll(val, j)[labels == label] for label in names]).statistic
            for j in range(1, len(q))
        ]
        p_rotate = (1 + np.sum(np.asarray(shifted) >= h - 1e-12)) / len(q)
        # Pair each quarter's text and its own regime when drawing four-quarter blocks.
        idx = blocks(len(q), 4, seed=4812)

        def avg(mask):
            numerator = (val * mask)[idx].sum(1)
            denominator = mask[idx].sum(1)
            return np.divide(
                numerator, denominator, where=denominator > 0, out=np.full(len(idx), np.nan)
            )

        diffs = avg(labels == "high") - avg(labels == "low")
        ci = infer_vector(np.r_[subsets[2].mean() - subsets[0].mean(), diffs])
        rec = dict(
            signal=key,
            H=h,
            p=p,
            p_circular=p_rotate,
            n=len(q),
            family="original"
            if key in ("sentiment", "rejection", "entropy_single")
            else "decomposition",
            delta=ci["estimate"],
            lo=ci["lo"],
            hi=ci["hi"],
            p_block=ci["p"],
            draws=ci["draws"],
        )
        for label, data in zip(names, subsets):
            rec["n_" + label] = len(data)
            rec[label] = data.mean()
        records.append(rec)
    out = adjustment(pd.DataFrame(records), ["family"])
    for col in ["p_circular", "p_block"]:
        out[col + "_holm"] = out.groupby("family")[col].transform(lambda x: holm(x))
    return q, out


def sensitivity(panel):
    rows = []
    settings = {
        "fold0": panel,
        "scheduled_proxy": panel.loc[
            ~panel.date.dt.strftime("%Y-%m-%d").isin(
                [
                    "2007-08-10",
                    "2007-08-17",
                    "2008-01-22",
                    "2008-03-11",
                    "2008-10-08",
                    "2010-05-09",
                    "2019-10-11",
                    "2020-03-03",
                    "2020-03-23",
                ]
            )
        ],
        "from_2011": panel.loc[panel.date >= "2011-01-01"],
        "before_2020": panel.loc[panel.date < "2020-01-01"],
    }
    for key in panel.episode.unique():
        if key != "Other":
            settings["omit_" + key] = panel.loc[panel.episode != key]
    for label, df in settings.items():
        for target in TARGETS:
            ctrl = controls_for(target)
            sub = df.dropna(subset=ctrl + EXPOSURES + [target])
            if len(sub) < 55:
                continue
            rate = residual_correlations(sub, EXPOSURES, target, ctrl)[0, :-1, -1]
            for name, r in zip(EXPOSURES, rate):
                rows.append(dict(subsample=label, signal=name, target=target, n=len(sub), estimate=r))
    return pd.DataFrame(rows)
