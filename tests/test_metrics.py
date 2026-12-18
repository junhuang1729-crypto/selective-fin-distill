import numpy as np
from itertools import permutations
from scipy.special import softmax
from src.metrics import (
    temperature,
    ece,
    aurc,
    holm,
    components,
    entropy,
    blocks,
    paired_loss_improvement,
    route,
    thresholds,
    risk_curve,
)
from src.inference import residual_correlations
import pandas as pd


def test_temperature_against_binomial_solution():
    # With common logits (log 6,0,0), two non-top classes, and 3/5 top-label hits,
    # exp(log(6)/T) / (exp(log(6)/T)+2) = .6, so exp(log(6)/T)=3.
    z = np.tile([np.log(6.0), 0, 0], (5, 1))
    t = temperature(z, [0, 0, 0, 1, 2])
    np.testing.assert_allclose(t, np.log(6) / np.log(3), rtol=1e-6)
    np.testing.assert_array_equal(softmax(z, axis=1).argmax(1), softmax(z / t, axis=1).argmax(1))


def test_ece_inclusive_right_endpoint():
    # First bin accuracy .5 vs confidence .25. Second bin .5 vs .75.
    assert ece([0, 1, 0, 1], [0.1, 0.4, 0.5, 1.0], 2) == 0.25


def test_aurc_prefixes_and_tie_expectation():
    ok = np.array([True, False, True, False])
    expected = np.mean([0, 1 / 2, 1 / 3, 2 / 4])
    assert aurc(ok, [0.9, 0.8, 0.7, 0.3]) == expected
    combos = []
    for ix in permutations([1, 2, 3]):
        combos.append(np.cumsum(1 - ok[[0, *ix]]) / np.arange(1, 5))
    c, risk = risk_curve(ok, [1, 0.5, 0.5, 0.5])
    np.testing.assert_allclose(risk, np.mean(combos, axis=0))
    np.testing.assert_allclose(c, [0.25, 0.5, 0.75, 1])


def test_holm_step_down_and_unsorted():
    np.testing.assert_allclose(holm([0.03, 0.04, 0.01, 0.9]), [0.09, 0.09, 0.04, 0.9])
    np.testing.assert_allclose(holm([0.8, 0.8, 0.8]), 1.0)


def test_three_disjoint_routes():
    p = np.array([[1.0, 0, 0], [0.65, 0.3, 0.05], [0.5, 0.48, 0.02]])
    assert route(p, [0.08, 0.8]).tolist() == [0, 1, 2]
    assert thresholds(p)[0] < thresholds(p)[1]


def test_entropy_decomposition_matches_average_kl():
    p = np.random.default_rng(19).dirichlet([1, 2, 3], size=(5, 20))
    h, a, i = components(p)
    kl = (p * np.log(p / p.mean(axis=0))).sum(-1).mean(0) / np.log(3)
    np.testing.assert_allclose(i, kl, atol=1e-14)
    np.testing.assert_allclose(h, a + i, atol=1e-14)
    np.testing.assert_allclose(components(np.repeat(p[:1], 5, axis=0))[2], 0, atol=1e-14)
    assert entropy(np.eye(3)).max() == 0


def test_paired_blocks_and_null():
    ix = blocks(21, 4, B=41)
    np.testing.assert_equal(np.diff(ix[:, :20].reshape(len(ix), 5, 4), axis=-1), 1)
    assert ix.shape == (41, 21)
    base = np.arange(21.0) + 1
    null = paired_loss_improvement(base, base, ix)
    assert null["p"] == 1.0 and null["lo"] == null["hi"] == null["estimate"] == 0
    gain = paired_loss_improvement(base, base * 0.9, ix)
    np.testing.assert_allclose([gain["estimate"], gain["lo"], gain["hi"]], 10.0)


def test_weighted_projection_refits_each_draw():
    rng = np.random.default_rng(73)
    a = rng.normal(size=(51, 5))
    frame = pd.DataFrame(a, columns=["u", "v", "x", "q", "y"])
    frame["collinear"] = 2 * frame.u
    ix = blocks(len(frame), 6, B=15)
    M = residual_correlations(frame, ["x", "q"], "y", ["u", "v", "collinear"], ix)
    for j, which in enumerate([np.arange(len(frame)), *ix]):
        sample = a[which]
        z = np.column_stack([np.ones(len(a)), sample[:, :2]])
        residual = sample[:, 2:] - z @ np.linalg.lstsq(z, sample[:, 2:], rcond=None)[0]
        np.testing.assert_allclose(M[j], np.corrcoef(residual.T), atol=1e-11)
