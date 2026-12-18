"""Package an allowlisted source tree and numerical results, with no caches or raw downloads."""

from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import zipfile
import io
import gzip

from src.download import ROOT, sha, dump

TOP = {
    "README.md",
    "LICENSE",
    "CITATION.cff",
    ".zenodo.json",
    "PROTOCOL.md",
    "requirements.txt",
    "requirements-lock.txt",
    "reproduce.py",
    ".gitignore",
    ".gitattributes",
    "pyproject.toml",
}
DATA = {
    "alfred_sources.json",
    "fed_indices.json",
    "fed_sources.json",
    "fed_text.csv",
    "lexicon.json",
    "market_lock.json",
    "minimal_pairs_fin.jsonl",
    "novelty_warmup.json",
    "sources.json",
}
META = {
    "hardware.json",
    "latency.json",
    "online_latency.json",
    "novelty.csv",
    "row_index.csv",
    "sample.json",
    "splits.csv",
    "study.json",
    "vintage_audit.json",
    "fed_summary.json",
    "verification.json",
}
RELEASE_TABLES = {
    name + ".csv"
    for name in """
    additional_controls aggregation annotation_alignment arbiters asof_dates block_sensitivity
    calibration_fits cascade ce_increment ce_quarters channel_adjustment channel_shares
    composition correlations coverage_sweep crisis_means crisis_slopes daily_oos definitions
    disagreement episodes event_oos folds geometry grid_average increment influence input_controls
    latency metrics novelty_delta novelty_horizons novelty_prefix online_latency paired_tests pairs
    pair_correct pair_tests placebo_schedule precision prefix prompts quarters quarter_states reliability
    repeat_sentences rotation signal_projection stages statement_signals subgroups timing training
    transfer transfer_folds variations
    """.split()
} | {"risk_curves.csv.gz"}
FIGURES = {
    name + "." + suffix
    for suffix in ("pdf", "png")
    for name in (
        "01-cascade",
        "02-polarity",
        "03-selective",
        "04-transfer",
        "05-policy-timeline",
        "06-increment",
        "07-timing",
        "08-decomposition",
        "09-channels",
    )
}
DENY = re.compile(
    r"(?:[A-Za-z]:[\\/](?:Users|Documents|Program Files)[\\/]|/home/[\w.-]+/|"
    r"/(?:Users|root)/[\w.-]+/|hf_[A-Za-z0-9]{28,}|-----BEGIN [A-Z ]*PRIVATE KEY-----)",
    re.I,
)


def allow(path):
    parts = Path(path).parts
    if not parts or ".." in parts or Path(path).is_absolute():
        return False
    if len(parts) == 1:
        return parts[0] in TOP
    if len(parts) == 2:
        folder, name = parts
        if folder in ("src", "tests"):
            return name.endswith(".py") or (folder == "src" and name == "explorer.html")
        if folder == "docs":
            return name.endswith(".md") or name == "explorer.html"
        if folder == "data":
            return name in DATA
        return folder == "results" and name in META
    if len(parts) == 3:
        a, b, c = parts
        if (a, b) == ("docs", "figures"):
            return c in FIGURES
        if (a, b) == ("results", "tables"):
            return c in RELEASE_TABLES
        if (a, b) == ("results", "replay"):
            return bool(
                re.fullmatch(
                    r"(?:hashes|ce_f[0-4]_s\d+|kd_f[0-4]_s\d+|l[12]|latency_(?:l2|kd)|"
                    r"(?:probe|frozen)_(?:bge|roberta|combined|residual))\.(?:npz|json)",
                    c,
                )
            )
    return False


def files(root=ROOT):
    top = [root / f for f in TOP if (root / f).is_file()]
    candidates = top + [
        f
        for folder in ("src", "tests", "data", "docs", "results")
        for f in (root / folder).rglob("*")
        if f.is_file()
    ]
    for path in sorted(candidates):
        rel = path.relative_to(root).as_posix()
        if allow(rel):
            assert not path.is_symlink() and root.resolve() in path.resolve().parents
            yield rel, path


def check(path, content, additional=()):
    if not allow(path):
        raise ValueError("Unexpected release path")
    if path.endswith(".gz"):
        content = gzip.decompress(content)
    if not path.endswith((".pdf", ".png", ".npz")):
        decoded = content.decode("utf-8-sig")
        if DENY.search(decoded):
            raise ValueError("A machine-local reference or credential-like value was found in " + path)
        if path.startswith("results/") and path.endswith((".csv", ".csv.gz")):
            header = set(decoded.splitlines()[0].lower().split(","))
            if header & {
                "text",
                "tweet",
                "headline",
                "body",
                "spx",
                "close",
                "private_key",
                "user",
                "handle",
                "vintage_value",
            }:
                raise ValueError("Unexpected raw field in " + path)
    for term in additional:
        if term.casefold() in path.casefold() or term.casefold().encode("utf-8") in content.lower():
            raise ValueError("Additional exclusion matched in " + path)
    if path.endswith(".npz"):
        import numpy as np

        with np.load(io.BytesIO(content), allow_pickle=False) as f:
            for k in f.files:
                if k not in (
                    "fingerprint",
                    "idx",
                    "ms",
                    "logits",
                    "labels",
                    "confidence",
                    "wrapped_labels",
                    "wrapped_confidence",
                ) and not re.fullmatch("(idx|logits)[0-4]", k):
                    raise ValueError("Unexpected tensor key " + k)
                a = f[k]
                assert a.dtype.kind in "fiu" or (
                    k == "fingerprint" and re.fullmatch("[a-f0-9]{64}_[a-f0-9]{64}", str(a))
                )
                if k.startswith("logits"):
                    assert a.shape[-1] == 3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", type=int, default=1)
    args = ap.parse_args()
    assert args.version > 0
    out = ROOT / "dist"
    out.mkdir(exist_ok=True)
    base = f"selective-fin-distill-v{args.version}"
    path = out / (base + ".zip")
    inputs = list(files())
    names = {rel for rel, _ in inputs}
    assert {
        "README.md",
        "docs/abstention-crisis-mechanism-study.md",
        "docs/explorer.html",
        "results/replay/hashes.json",
        "results/tables/increment.csv",
        "src/study.py",
    } <= names
    assert {"results/tables/" + f for f in RELEASE_TABLES} <= names
    assert {"docs/figures/" + f for f in FIGURES} <= names
    rules = json.loads(os.environ.get("FIN_TEXT_EXTRA_EXCLUSIONS", "[]"))
    manifest = {}

    def add(z, name, content):
        item = zipfile.ZipInfo(name, date_time=(2026, 12, 18, 0, 0, 0))
        item.create_system = 3
        item.external_attr = 0o100644 << 16
        z.writestr(item, content, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)

    with zipfile.ZipFile(path.with_suffix(".part"), mode="w") as z:
        for rel, src in inputs:
            content = src.read_bytes()
            check(rel, content, rules)
            add(z, rel, content)
            manifest[rel] = hashlib.sha256(content).hexdigest()
        add(z, "SHA256SUMS", "".join(f"{h}  {f}\n" for f, h in manifest.items()))
    path.with_suffix(".part").replace(path)
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None
        assert set(z.namelist()) == set(manifest) | {"SHA256SUMS"}
        for name, h in manifest.items():
            assert hashlib.sha256(z.read(name)).hexdigest() == h
    info = dict(
        archive=path.name,
        bytes=path.stat().st_size,
        files=len(manifest) + 1,
        sha256=sha(path),
        additional_exclusion_count=len(rules),
        matched=0,
    )
    dump(out / (base + ".json"), info)
    print(info)


if __name__ == "__main__":
    main()
