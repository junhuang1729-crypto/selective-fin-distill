"""Compare an independent local run with this checkout, excluding clock noise.

Run e.g. python -m src.compare .cache/replica --mode full
Both directories must be copies of this benchmark. No output files are modified.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

from src.download import ROOT, SEEDS, sha
from src.release import FIGURES, RELEASE_TABLES

HELD = {"geometry.csv", "online_latency.csv", "novelty_prefix.csv"}
TIMED = {"online_latency.csv", "training.csv", "latency.csv"}


def inventory(mode):
    if mode not in ("replay", "full"):
        raise ValueError(mode)
    result = {
        "tables": [
            "results/tables/" + name
            for name in sorted(RELEASE_TABLES - (HELD if mode == "replay" else TIMED))
        ],
        "figures": ["docs/figures/" + name for name in sorted(FIGURES)],
        "explorer": ["docs/explorer.html"],
        "market_intermediates": [
            ".cache/" + name + ".csv"
            for name in (
                "sessions",
                "stress_vintages",
                "statement_market",
                "daily_predictions",
                "event_predictions",
            )
        ],
    }
    if mode == "full":
        result["text_and_partitions"] = [
            "data/minimal_pairs_fin.jsonl",
            "results/row_index.csv",
            "results/splits.csv",
            "results/novelty.csv",
            ".cache/fed_sentences.csv",
            ".cache/rows.csv",
        ]
        names = [f"{k}_f{f}_s{s}" for k in ("ce", "kd") for f in range(5) for s in SEEDS]
        names += ["l1", "l2", "probe_bge", "probe_combined", "probe_residual", "probe_roberta"]
        result["model_outputs"] = ["results/models/" + name + ".npz" for name in names]
    return result


def fingerprint(directory, files):
    root = directory.resolve()
    checksums = {}
    for file in files:
        p = (root / file).resolve()
        if root not in p.parents:
            raise ValueError("Path escaped the benchmark copy")
        checksums[file] = sha(p) if p.is_file() else None
    if None in checksums.values():
        return checksums, None
    content = json.dumps(checksums, sort_keys=True, separators=(",", ":")).encode()
    return checksums, sha256(content).hexdigest()


def compare(reference, candidate, mode):
    if candidate.resolve() == reference.resolve():
        raise ValueError("Choose a separate run")
    out = {"mode": mode, "equal": True, "groups": {}}
    for group, files in inventory(mode).items():
        a, x = fingerprint(reference, files)
        b, y = fingerprint(candidate, files)
        diff = [f for f in files if a[f] is None or a[f] != b[f]]
        if diff:
            out["equal"] = False
        out["groups"][group] = dict(files=len(files), reference=x, candidate=y, differences=diff)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("candidate", type=Path)
    ap.add_argument("--mode", choices=["replay", "full"], default="replay")
    args = ap.parse_args()
    folder = args.candidate.resolve()
    if (ROOT / ".cache") not in folder.parents or not (folder / "src/benchmark.py").is_file():
        ap.error("Place the independent checkout under the repository's local cache directory.")
    out = compare(ROOT, folder, args.mode)
    print(json.dumps(out, indent=2))
    if not out["equal"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
