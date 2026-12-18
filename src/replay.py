"""Export compact numerical model receipts. No text, token IDs or hidden states."""

from __future__ import annotations
import json
import numpy as np
from src.download import RESULTS, SEEDS, dump, sha

SRC = RESULTS / "models"
DEST = RESULTS / "replay"


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    learned = [f"{k}_f{f}_s{s}" for k in ("ce", "kd") for f in range(5) for s in SEEDS]
    extra = [
        "l1",
        "l2",
        "latency_l2",
        "latency_kd",
        "probe_bge",
        "probe_residual",
        "probe_combined",
        "probe_roberta",
    ]
    hashes = {}
    for name in learned + extra:
        path = SRC / (name + ".npz")
        if name in learned + ["l1", "l2"]:
            meta = json.loads(path.with_suffix(".json").read_text())
            assert sha(path) == meta["sha256"]
        with np.load(path, allow_pickle=False) as a:
            keep = [k for k in a.files if k not in ("hidden", "pair_ids")]
            out = DEST / path.name
            np.savez_compressed(out, **{k: a[k] for k in keep})
        hashes[out.name] = sha(out)
        if name in learned + ["l1", "l2"]:
            meta["original_sha256"] = meta.pop("sha256")
            meta["sha256"] = hashes[out.name]
            dump(out.with_suffix(".json"), meta)
    for key in ["frozen_bge", "frozen_roberta"]:
        dump(DEST / (key + ".json"), json.loads((SRC / (key + ".json")).read_text()))
    dump(DEST / "hashes.json", hashes)
    print(len(hashes), "numeric files exported")


if __name__ == "__main__":
    main()
