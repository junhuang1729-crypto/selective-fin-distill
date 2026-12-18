import json
from urllib.parse import urlsplit
import numpy as np
import pandas as pd
import pytest
from src.benchmark import geometry
from src.download import DATA, RESULTS, sha
from src.pairs import pairs
from src.prepare import read_pairs
from src.predict import index
from src.release import allow, check, files


def test_interventions_are_minimal_balanced_and_exactly_reproducible():
    contents = read_pairs()
    assert list(pairs()) == contents and len(contents) == 320
    assert len({x["pair_id"] for x in contents}) == 320
    for p in contents:
        a, b = p["positive"].split(), p["negative"].split()
        assert len(a) == len(b)
        assert [(x, y) for x, y in zip(a, b) if x != y] == [(p["positive_word"], p["negative_word"])]
    df = pd.DataFrame(contents)
    assert (df.groupby("frame").up_good.mean() == 0.5).all()
    assert (df.groupby("topic").frame.nunique() == 8).all()


def test_no_training_calibration_or_test_group_overlap():
    frame, split = index()
    fpb = frame.loc[frame.domain.eq("fpb")]
    assert fpb.hash.nunique() == len(fpb) == len(split)
    assert (fpb.group.values == split.group.values).all()
    test_counts = np.zeros(len(fpb), int)
    for f in range(5):
        role = split[f"fold{f}"]
        assert set(role) == {"train", "cal", "test"}
        assert role.groupby(split.group).nunique().max() == 1
        test_counts += role.eq("test").values
    assert (test_counts == 1).all()
    assert not set(fpb.hash).intersection(frame.loc[frame.domain.ne("fpb"), "hash"])


def test_nested_agreement_accounting_and_hashes():
    frame, split = index()
    metadata = json.loads((RESULTS / "sample.json").read_text())
    assert metadata["kept"] + metadata["conflicting_texts"] == metadata["distinct_sentences"]
    assert metadata["kept"] == len(split)
    assert (
        frame.query("domain=='fpb'").tier.value_counts().sort_index().tolist()
        == metadata["tier_counts"]
    )
    assert metadata["pair_sha256"] == sha(DATA / "minimal_pairs_fin.jsonl")
    assert metadata["row_sha256"] == sha(RESULTS / "row_index.csv")
    assert metadata["split_sha256"] == sha(RESULTS / "splits.csv")
    assert frame.domain.value_counts().to_dict() == metadata["domains"]


def test_energy_identity_on_known_vectors():
    h = np.zeros((640, 3))
    h[:, 0] = np.repeat(np.tile([1, -1], 20), 16)
    h[:, 1] = np.tile([1, -1], 320)
    r = geometry(h, "test")
    assert r["topic"] == pytest.approx(0.5)
    assert r["edit"] == pytest.approx(0.5)
    assert r["frame"] == pytest.approx(0.0)
    assert r["interaction"] == pytest.approx(0.0)


def test_public_input_domains_and_digests():
    allowed_hosts = {
        "www.federalreserve.gov",
        "huggingface.co",
        "cdn.cboe.com",
        "alfred.stlouisfed.org",
        "docs.google.com",
    }
    entries = []
    for f in ["sources", "fed_sources", "fed_indices", "novelty_warmup"]:
        entries += json.loads((DATA / (f + ".json")).read_text())
    entries += list(json.loads((DATA / "alfred_sources.json").read_text()).values())
    entries.append(json.loads((DATA / "lexicon.json").read_text()))
    for item in entries:
        u = urlsplit(item["url"])
        assert u.hostname in allowed_hosts and u.scheme == "https"
        assert u.username is None and u.password is None
        assert len(bytes.fromhex(item["sha256"])) == 32


def test_release_rejects_local_paths_raw_files_and_secrets():
    for path in [
        ".cache/env/python.exe",
        ".cache/downloads/news.csv",
        "data/raw.txt",
        "results/models/pytorch_model.bin",
        "src/../data/x.py",
        "logs/training.log",
        "weights.safetensors",
    ]:
        assert not allow(path)
    with pytest.raises(ValueError):
        check("README.md", ("X:" + chr(92) + "Users" + chr(92) + "example").encode())
    with pytest.raises(ValueError):
        check("README.md", b"hf_" + b"0" * 30)
    with pytest.raises(ValueError):
        check("README.md", b"PrivateData", additional=["privatedata"])
    assert "text" not in pd.read_csv(RESULTS / "row_index.csv", nrows=1).columns


def test_release_content_has_no_private_paths_or_unapproved_tensors():
    for rel, path in files():
        check(rel, path.read_bytes())


def test_reference_and_market_dates_are_strictly_prior():
    d = pd.read_csv(RESULTS / "novelty.csv")
    assert (d.reference_end < d.date).all()
    assert d.date.is_monotonic_increasing and d.date.is_unique
    date_map = pd.read_csv(DATA / "fed_text.csv", dtype=str)
    assert set(d.date) == set(date_map.date)
    assert date_map.loc[date_map.file_key == "20070618", "date"].item() == "2007-06-28"
    assert len(date_map) == 177
    assert date_map.n_sentences.astype(int).sum() == 2547


def test_vintage_lock_excludes_backfill_and_duplicate_updates():
    records = json.loads((DATA / "alfred_sources.json").read_text())
    dates = [(k if k == "NFCI" else "STLFSI", d) for k, row in records.items() for d in row["vintages"]]
    receipt = json.loads((RESULTS / "vintage_audit.json").read_text())
    assert len(dates) - len(set(dates)) == 1
    assert len(set(dates)) == receipt["rows"]
    assert receipt["age_days"]["min"] > 0
    assert all(d <= "2026-12-17" for k, d in dates)
