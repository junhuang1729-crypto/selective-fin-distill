"""Offline checks that start with the shipped numerical files."""

import json
import gzip
import numpy as np
import pandas as pd
import pytest
from PIL import Image
from sklearn.metrics import roc_auc_score
from src.alignment import weighted_auc, weighted_auc_parts
from src.channels import conditional_shares
from src.download import ROOT, RESULTS, SEEDS, sha
from src.inference import TARGETS
from src.markets import EXPOSURES, CORE
from src.metrics import metrics, holm, entropy
from src.parsing import parse_json, parse_wrapped
from src.predict import full_prediction, index, verify_replay, documents, TABLES


def table(name):
    return pd.read_csv(TABLES / f"{name}.csv", float_precision="round_trip")


def test_strict_json_and_one_fence_only():
    item = '{"label":"negative","confidence":0.8}'
    fenced = "\x60\x60\x60json\n" + item + "\n\x60\x60\x60"
    assert parse_json(item) == parse_wrapped(item) == (0, 0.8)
    assert parse_json(fenced)[0] == -1 and parse_wrapped(fenced) == (0, 0.8)
    for s in [
        "note " + fenced,
        fenced + " thanks",
        item + item,
        "invalid",
        "[]",
        item.replace("0.8", "true"),
        item.replace("0.8", "NaN"),
        item.replace("0.8", "1.05"),
        item.replace("negative", "other"),
        item.replace("0.8", '0.8,"extra":0'),
    ]:
        assert parse_wrapped(s) == (-1, -1.0)


def test_weighted_auc_with_ties_and_zero_mass():
    y = np.array([0, 0, 1, 1, 0, 1], bool)
    s = np.array([0.1, 0.2, 0.3, 0.3, 0.3, 0.9])
    w = np.array([3, 0, 4, 1, 2, 2])
    got = weighted_auc(y, w, weighted_auc_parts(s))
    assert got == pytest.approx(roc_auc_score(y, s, sample_weight=w))


def test_channel_variance_allocation_matches_direct_fits():
    rng = np.random.default_rng(13)
    x = rng.normal(size=(80, 2))
    x[:, 1] += 0.6 * x[:, 0]
    y = x @ np.array([1.2, -0.7]) + rng.normal(size=len(x))

    def r2(a):
        z = np.column_stack([np.ones(len(a)), a])
        return 1 - np.var(y - z @ np.linalg.lstsq(z, y, rcond=None)[0]) / np.var(y)

    r = conditional_shares(np.corrcoef(np.column_stack([x, y]).T)[None, :, :])
    assert r["both"][0] == pytest.approx(r2(x))
    assert r["A"][0] == pytest.approx((r2(x[:, 0]) + r2(x) - r2(x[:, 1])) / 2)
    for _, t in table("channel_shares").groupby("setting"):
        v = t.set_index("component").fraction
        assert v["A"] + v["I"] == pytest.approx(v["both"])


def test_all_50_student_fits_and_numerical_receipts():
    verify_replay()
    base = RESULTS / "replay"
    training = table("training").set_index("name")
    assert len(training) == 50
    for model in ("ce", "kd"):
        for f in range(5):
            for s in SEEDS:
                name = f"{model}_f{f}_s{s}"
                meta = json.loads((base / f"{name}.json").read_text())
                assert meta["sha256"] == sha(base / f"{name}.npz")
                assert meta["original_sha256"] == training.at[name, "sha256"]
                assert meta["epochs"] == 4 and meta["soft_weight"] == (0.25 if model == "kd" else 0.0)
                assert meta["n_train"] == training.at[name, "n_train"]
                assert len(meta["training_loss"]) == 4 and np.isfinite(meta["training_loss"]).all()


def test_reconstruct_oof_calibration_risks_and_disagreement():
    rows, split = index()
    values, _ = full_prediction("kd", rows, split)
    p = values["single"]["p"][: len(split)]
    g = values["single"]["gate"][: len(split)]
    fpb = rows.iloc[: len(split)]
    stats = metrics(fpb.y.values, p)
    released = table("metrics").query("domain=='fpb' and model=='kd'").iloc[0]
    for k, v in stats.items():
        assert released[k] == pytest.approx(v, abs=1e-8)
    agree = table("disagreement").query("model=='kd'").set_index("endpoint")
    for k, flag in [("nonunanimous", fpb.tier.values < 3), ("weakest", fpb.tier.values == 0)]:
        assert flag[g == 0].sum() == agree.at[k, "direct_cases"]
        assert flag[g != 0].sum() == agree.at[k, "refer_cases"]
        assert flag[g != 0].mean() / flag[g == 0].mean() == pytest.approx(agree.at[k, "ratio"])
    casc = table("cascade").query("model=='kd' and domain=='fpb'").iloc[0]
    assert np.mean(g == 0) == pytest.approx(casc.direct)
    assert np.mean(p[g == 0].argmax(1) == fpb.y.values[g == 0]) == pytest.approx(casc.direct_acc)
    assert casc.direct + casc.middle + casc.human == pytest.approx(1.0)
    assert casc.auto_coverage == pytest.approx(1 - casc.human)


def test_two_parsers_use_identical_inputs_and_never_rewrite_valid_json():
    with np.load(RESULTS / "replay" / "l1.npz") as f:
        for key in ("labels", "confidence"):
            ok = f["labels"] >= 0
            assert np.array_equal(f[key][ok], f["wrapped_" + key][ok])
        counts = f["labels"].shape
        assert counts == (2, 4836 + 2388 + 640)
    d = table("metrics").query("model=='l1'")
    assert d.loc[d.valid_rate.eq(0), "ece"].isna().all()


def test_document_aggregation_and_entropy_chain():
    rows, split = index()
    docs, sent = documents("kd", 0, rows, split)
    released = table("statement_signals")
    assert len(docs) == len(released) == 177
    assert int(released.sentences.sum()) == len(sent) == 2547
    for k in EXPOSURES + ["between", "pooled_entropy"]:
        np.testing.assert_allclose(docs[k], released[k], atol=2e-8)
    pooled = entropy(docs[["p_neg", "p_neu", "p_pos"]].values)
    np.testing.assert_allclose(pooled, docs.within + docs.mi + docs.between, atol=1e-12, rtol=0)
    assert (docs[["within", "mi", "between"]] >= -1e-12).all().all()
    delta = table("crisis_means").set_index("signal").estimate["rejection"]
    for _, g in table("composition").groupby("variable"):
        assert g["mix"].sum() + g["within"].sum() == pytest.approx(delta)


def test_public_clock_receipts_and_prefix_errors():
    d = table("asof_dates")
    assert len(d) == 177 and d.date.is_monotonic_increasing
    assert (d.previous_close < d.date).all() and (d.date < d.anchor).all()
    assert (d.anchor < d["first"]).all()
    for term in [5, 20]:
        valid = d.dropna(subset=[f"maturity{term}"])
        assert (valid["first"] < valid[f"maturity{term}"]).all()
    for family in ["STLFSI", "NFCI"]:
        avail = family + "_available"
        valid = d.dropna(subset=[avail])
        assert (valid[family + "_period"] < valid[avail]).all()
        assert (valid[avail] < valid.date).all()
    for key, n in [("prefix", 5), ("novelty_prefix", 3)]:
        a = table(key)
        assert len(a) == n and (a.filter(like="diff").values == 0.0).all()
        assert a.filter(like="diff").shape[1] > 0


def test_family_sizes_holm_and_strong_controls():
    tests = table("increment")
    primary = tests.query("family=='individual'")
    assert len(primary) == len(TARGETS) * len(EXPOSURES)
    assert all(set(CORE) <= set(f.split()) for f in tests.controls)
    for fam, n in [("individual", 24), ("difference", 6), ("joint", 12)]:
        data = tests.loc[tests.family == fam]
        assert len(data) == n
        np.testing.assert_allclose(data.p_holm, holm(data.p), atol=1e-12)
    for key, n in {
        "timing": 36,
        "pair_tests": 9,
        "paired_tests": 19,
        "event_oos": 18,
        "aggregation": 12,
        "channel_adjustment": 18,
        "novelty_horizons": 16,
        "definitions": 28,
        "additional_controls": 32,
    }.items():
        a = table(key)
        assert len(a) == n
        np.testing.assert_allclose(a.p_holm, holm(a.p), atol=1e-12)
    for _, d in table("daily_oos").groupby(["baseline", "period"]):
        np.testing.assert_allclose(d.p_holm, holm(d.p), atol=1e-12)


def test_release_figures_and_curves():
    figs = ROOT / "docs" / "figures"
    png = sorted(figs.glob("*.png"))
    assert len(png) == 9
    for i, f in enumerate(png, 1):
        assert f.name.startswith(f"{i:02d}-")
        assert f.with_suffix(".pdf").read_bytes().startswith(b"%PDF-")
        with Image.open(f) as im:
            assert im.width >= 3000 and im.height >= 1350
            np.testing.assert_allclose(im.info["dpi"], 300, atol=0.1)
            im.verify()
    with gzip.open(TABLES / "risk_curves.csv.gz") as data:
        frame = pd.read_csv(data)
    for _, g in frame.groupby(["model", "transform"]):
        assert len(g) == 4836 and g.coverage.is_monotonic_increasing and g.coverage.iloc[-1] == 1
        assert g.risk.between(0, 1).all()


def test_paired_wall_time_receipt():
    timed = table("online_latency")
    receipt = json.loads((RESULTS / "online_latency.json").read_text())
    assert len(timed) == receipt["n"]
    assert timed.id.is_unique and timed.gate.eq(2).sum() == receipt["human"]
    assert timed.loc[timed.gate == 2, "automated_label"].eq(-1).all()
    assert 1 - timed.cascade_ms.mean() / timed.referee_ms.mean() == pytest.approx(
        receipt["paired_time_reduction"]
    )


def test_monte_carlo_precision_repeat_is_a_same_sample_check():
    a = table("increment")
    b = table("precision")
    assert len(b) == 42 and b.draws.min() > 99000
    pd.testing.assert_frame_equal(
        a[["target", "signal", "controls", "n"]], b[["target", "signal", "controls", "n"]]
    )
    np.testing.assert_allclose(a.estimate, b.estimate, rtol=0, atol=2e-12)
    np.testing.assert_allclose((b.extreme + 1) / (b.draws + 1), b.p, atol=1e-12)
    for _, d in b.groupby("family"):
        np.testing.assert_allclose(holm(d.p), d.p_holm)
        assert (d.mc_lo_holm <= d.p_holm).all() and (d.mc_hi_holm >= d.p_holm).all()


def test_counterfactual_arbiters_use_identical_middle_bands():
    a = table("arbiters")
    c = table("cascade").query("model=='kd'").set_index("domain")
    assert len(a) == 10
    assert a.arbiter.tolist() == ["l2", "ce", "ce_ens", "kd_ens", "teacher_mean"] * 2
    np.testing.assert_allclose(holm(a.p), a.p_holm)
    for key, g in a.groupby("domain"):
        ref = c.loc[key]
        assert g.n_middle.nunique() == 1 and g.n_middle.iloc[0] == round(ref.middle * ref.n)
        np.testing.assert_allclose((g.corrected - g.spoiled) / g.n_middle, g.estimate)
        np.testing.assert_allclose(g.arbiter_middle - g.encoder_middle, g.estimate)
        np.testing.assert_allclose(g.automated_coverage, ref.auto_coverage)
        np.testing.assert_allclose(
            g.hybrid_automated - g.encoder_automated, g.estimate * ref.middle / ref.auto_coverage
        )
        assert g.loc[g.arbiter == "l2", "hybrid_automated"].item() == pytest.approx(ref.auto_acc)
