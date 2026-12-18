"""Cross-check publication files without network access or a GPU."""

from __future__ import annotations

import json
from pathlib import Path
import re
import numpy as np
import pandas as pd
import pytest
from src.download import ROOT
from src.explorer import dataset
from src.metrics import holm
from src.predict import TABLES
from src.release import allow, check, files, RELEASE_TABLES, FIGURES


def test_sweep_uses_only_calibration_quantiles_and_recovers_primary():
    from src.coverage import policy_grid
    from src.predict import index

    rows, split = index()
    t, direct, ok = policy_grid(rows, split)
    d = pd.read_csv(TABLES / "coverage_sweep.csv")
    np.testing.assert_array_equal(t, d.target)
    mask = rows.domain.eq("fpb").values
    np.testing.assert_array_equal(d.news_n, direct[mask].sum(0))
    np.testing.assert_allclose(d.news_accuracy, (direct[mask] * ok[mask, None]).sum(0) / d.news_n)
    assert d.news_n.is_monotonic_increasing
    assert d.sentences_referral.is_monotonic_decreasing
    assert d.posts_referral.is_monotonic_decreasing
    assert (d.simultaneous_lo <= d.lo).all() and (d.simultaneous_hi >= d.hi).all()
    assert (d.p_max >= d.p).all()
    np.testing.assert_allclose(d.p_holm, holm(d.p))
    a = d[d.target.eq(80)].iloc[0]
    b = pd.read_csv(TABLES / "increment.csv").query("target=='crisis' and signal=='rejection'").iloc[0]
    for k in ["estimate", "lo", "hi", "p"]:
        assert a[k] == pytest.approx(b[k], abs=1e-10)
    c = pd.read_csv(TABLES / "cascade.csv").query("domain=='fpb' and model=='kd'").iloc[0]
    assert a.news_coverage == pytest.approx(c.direct)
    assert a.news_accuracy == pytest.approx(c.direct_acc)


def test_standalone_viewer_uses_only_published_statistics():
    html = (ROOT / "docs/explorer.html").read_text("utf-8")
    assert "https://" not in html and "http://" not in html
    assert "fetch(" not in html and "XMLHttpRequest" not in html
    assert "__NUMERICAL_TABLES__" not in html
    loaded = json.loads(
        re.search(r'<script type="application/json" id="numerical">(.*?)</script>', html).group(1)
    )
    assert loaded == dataset()
    assert len(loaded["grid"]) == 46 and len(loaded["main"]) == 24
    assert "default-src 'none'" in html


def test_release_inventory_and_no_unnamed_data():
    names = {name for name, _ in files()}
    assert {"results/tables/" + s for s in RELEASE_TABLES} <= names
    assert {"docs/figures/" + s for s in FIGURES} <= names
    assert "src/explorer.html" in names and "docs/explorer.html" in names
    for name in [
        "results/tables/unknown.csv",
        "results/tables/market.csv.gz",
        "docs/figures/other.png",
        "docs/extra.html",
        "data/extra.json",
        "docs/figures/../../unknown.pdf",
    ]:
        assert not allow(name)
    with pytest.raises(ValueError):
        check("results/tables/training.csv", b"id,text\n12,example\n")


def test_document_links_are_inside_release():
    inventory = {name for name, _ in files()}
    for rel, path in files():
        if not rel.endswith(".md"):
            continue
        for target in re.findall(r"\]\(([^)]+)\)", path.read_text("utf-8")):
            if target.startswith(("https://", "#")):
                continue
            p = (path.parent / target.split("#")[0]).resolve()
            assert ROOT in p.parents
            inside = p.relative_to(ROOT).as_posix()
            if p.is_dir():
                assert any(x.startswith(inside + "/") for x in inventory)
            else:
                assert inside in inventory, (rel, target)


def test_canonical_file_endings_are_protected():
    attrs = (ROOT / ".gitattributes").read_text()
    for extension in ["csv", "json", "jsonl"]:
        assert f"*.{extension} text eol=lf" in attrs
    for f in ["results/row_index.csv", "results/splits.csv", "data/minimal_pairs_fin.jsonl"]:
        assert b"\r" not in (ROOT / Path(f)).read_bytes()


def test_recorded_independent_runs_cover_all_benchmark_outputs():
    from src.compare import inventory

    receipt = json.loads((ROOT / "results" / "verification.json").read_text())
    for mode in ("replay", "full"):
        expected = inventory(mode)
        rec = receipt[mode]
        assert rec["equal"] and rec["groups"].keys() == expected.keys()
        for label, paths in expected.items():
            r = rec["groups"][label]
            assert r["files"] == len(paths)
            assert len(bytes.fromhex(r["reference"])) == 32
            assert r["reference"] == r["candidate"] and not r["differences"]
    assert receipt["identical_epoch_losses"] == 200
    assert receipt["identical_deployment_parameters"] == 124647939
    df = pd.DataFrame(receipt["repeat_request_timings"])
    assert len(df) == receipt["second_timing"]["n"] == 256
    assert (1 - df.cascade_ms.mean() / df.referee_ms.mean()) == pytest.approx(
        receipt["second_timing"]["paired_time_reduction"]
    )
