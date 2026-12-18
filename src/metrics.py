"""Statistical primitives. Confidence, selective risk and calibration are distinct."""

from __future__ import annotations
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, xlogy
from sklearn.metrics import f1_score


def temperature(logits, y):
    logits = np.asarray(logits, np.float64)
    y = np.asarray(y, int)
    assert logits.shape == (len(y), 3) and np.isfinite(logits).all()

    def loss(log_t):
        lp = log_softmax(logits / np.exp(log_t), axis=-1)
        return -lp[np.arange(len(y)), y].mean()

    opt = minimize_scalar(
        loss, bounds=(np.log(0.05), np.log(20)), method="bounded", options={"xatol": 1e-9}
    )
    assert opt.success and opt.fun <= loss(0) + 1e-9
    return float(np.exp(opt.x))


def margin(p):
    ordered = np.sort(p, axis=-1)
    return ordered[..., -1] - ordered[..., -2]


def entropy(p):
    p = np.asarray(p, np.float64)
    return -xlogy(p, p).sum(axis=-1) / np.log(p.shape[-1])


def components(probabilities):
    """Entropy of the mixture, mean entropy, and information about a uniform seed index."""
    p = np.asarray(probabilities, np.float64)
    assert p.ndim == 3 and (p >= 0).all() and np.allclose(p.sum(-1), 1)
    total = entropy(p.mean(axis=0))
    within = entropy(p).mean(axis=0)
    mi = total - within
    assert mi.min() > -1e-10
    return total, within, np.maximum(0.0, mi)


def reliability(correct, confidence, bins=15):
    """Equal-width, top-label bins [j/B,(j+1)/B), with one assigned to the last bin."""
    q = np.asarray(confidence, float)
    ok = np.asarray(correct, float)
    assert len(q) and ok.shape == q.shape and np.all((q >= 0) & (q <= 1))
    assignment = np.minimum((q * bins).astype(int), bins - 1)
    n = np.bincount(assignment, minlength=bins)
    hit = np.bincount(assignment, weights=ok, minlength=bins)
    pred = np.bincount(assignment, weights=q, minlength=bins)
    return n, hit / np.maximum(n, 1), pred / np.maximum(n, 1)


def ece(correct, confidence, bins=15):
    n, hit, pred = reliability(correct, confidence, bins)
    return np.abs(hit - pred) @ n / np.sum(n)


def risk_curve(correct, score):
    """Discrete prefix errors, averaged over uniform permutations within tied score blocks."""
    order = np.argsort(-np.asarray(score), kind="stable")
    s = np.asarray(score)[order]
    err = 1.0 - np.asarray(correct, dtype=float)[order]
    assert len(err) == len(s) and np.isfinite(s).all()
    ties = np.flatnonzero(s[1:] != s[:-1]) + 1
    if len(ties) < len(s) - 1:
        start = np.r_[0, ties]
        n = np.diff(np.r_[start, len(s)])
        err = np.repeat(np.add.reduceat(err, start) / n, n)
    k = np.arange(1, len(err) + 1)
    return k / len(err), np.cumsum(err) / k


def aurc(correct, score):
    return float(risk_curve(correct, score)[1].mean())


def rank_metrics(y, pred, score, confidence, ok_conf=None):
    correct = np.asarray(y) == np.asarray(pred)
    _, risk = risk_curve(correct, score)
    if ok_conf is None:
        ok_conf = np.ones(len(y), dtype=bool)
    return dict(
        n=len(y),
        accuracy=correct.mean(),
        macro_f1=f1_score(y, pred, labels=[0, 1, 2], average="macro", zero_division=0),
        ece=ece(correct[ok_conf], confidence[ok_conf]) if ok_conf.any() else np.nan,
        aurc=risk.mean(),
        acc80=1 - risk[int(np.ceil(0.8 * len(y))) - 1],
        valid_rate=ok_conf.mean(),
    )


def metrics(y, p):
    p = np.asarray(p, dtype=float)
    y = np.asarray(y, int)
    assert np.allclose(p.sum(1), 1)
    out = rank_metrics(y, p.argmax(1), margin(p), p.max(1))
    out["nll"] = -np.log(np.maximum(p[np.arange(len(y)), y], 1e-15)).mean()
    out["brier"] = np.square(p - np.eye(3)[y]).sum(1).mean()
    out["aurc_entropy"] = aurc(y == p.argmax(1), -entropy(p))
    out["aurc_maxprob"] = aurc(y == p.argmax(1), p.max(1))
    return out


def thresholds(calibration_p):
    return np.quantile(margin(calibration_p), [0.05, 0.20], method="linear")


def route(p, cutoffs):
    score = margin(p)
    low, high = cutoffs
    assert np.all(low <= high)
    return np.where(score >= high, 0, np.where(score >= low, 1, 2))


def holm(p):
    p = np.asarray(p, dtype=float)
    assert np.isfinite(p).all() and np.all((p >= 0) & (p <= 1))
    idx = np.argsort(p)
    result = np.empty_like(p)
    result[idx] = np.minimum(1.0, np.maximum.accumulate(p[idx] * np.arange(len(p), 0, -1)))
    return result


def blocks(n, size, B=4999, seed=1234):
    """Pairs moving-block bootstrap. Rows of each draw are shared across all variables."""
    if not (1 <= size <= n):
        raise ValueError("Invalid block length")
    rng = np.random.default_rng(seed)
    first = rng.integers(0, n - size + 1, size=(B, (n + size - 1) // size))
    return (first[:, :, None] + np.arange(size)).reshape(B, -1)[:, :n]


def interval_test(point, draws):
    """Percentile intervals and two-sided bootstrap test centered under the null."""
    a = np.asarray(draws, float)
    assert np.isfinite(point) and np.isfinite(a).all()
    lo, hi = np.quantile(a, [0.025, 0.975])
    extreme = np.count_nonzero(np.abs(a - point) >= abs(point))
    return dict(estimate=float(point), lo=float(lo), hi=float(hi), p=(1 + extreme) / (1 + len(a)))


def paired_loss_improvement(baseline, enhanced, indices):
    """100 * (1 - MSE_new / MSE_baseline) and a centered test on loss differentials."""
    a, b = np.asarray(baseline, float), np.asarray(enhanced, float)
    assert a.shape == b.shape and a.ndim == 1
    delta = a - b
    den = a[indices].mean(axis=1)
    boot = delta[indices].mean(axis=1)
    lo, hi = np.quantile(100 * boot / den, [0.025, 0.975])
    return dict(
        estimate=100 * delta.mean() / a.mean(),
        lo=lo,
        hi=hi,
        p=interval_test(delta.mean(), boot)["p"],
        mse_base=a.mean(),
        mse_new=b.mean(),
    )
