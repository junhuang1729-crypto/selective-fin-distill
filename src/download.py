"""Download public, pinned snapshots into a disposable local cache. No HF login."""

from __future__ import annotations
import argparse
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".cache"
RAW = CACHE / "downloads"
MODELS = CACHE / "models"
RESULTS = ROOT / "results"
DATA = ROOT / "data"
SEEDS = [17, 43, 71, 101, 137]
for directory in (CACHE, RAW, MODELS, RESULTS, DATA, ROOT / "logs"):
    directory.mkdir(exist_ok=True, parents=True)
REPOS = {
    "fpb": (
        "datasets/takala/financial_phrasebank",
        "8d3fe0c36d5feec6b3cc5e455b0fcb4820fb9964",
        "CC-BY-NC-SA-3.0",
        ["data/FinancialPhraseBank-v1.0.zip", "README.md"],
    ),
    "twitter": (
        "datasets/zeroshot/twitter-financial-news-sentiment",
        "ccbe24de388e287beb92dd393a335c376b350ac3",
        "MIT (card), underlying content rights reserved",
        ["sent_valid.csv", "sent_train.csv", "README.md", "sent_dataset_meta.txt"],
    ),
    "roberta": (
        "FacebookAI/roberta-base",
        "e2da8e2f811d1448a5b465c236feacd80ffbac7b",
        "MIT",
        ["config.json", "tokenizer.json", "vocab.json", "merges.txt", "model.safetensors", "README.md"],
    ),
    "bge": (
        "BAAI/bge-small-en-v1.5",
        "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a",
        "MIT",
        [
            "config.json",
            "tokenizer_config.json",
            "tokenizer.json",
            "special_tokens_map.json",
            "vocab.txt",
            "model.safetensors",
            "README.md",
        ],
    ),
    "qwen": (
        "Qwen/Qwen2.5-1.5B-Instruct",
        "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
        "Apache-2.0",
        [
            "config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "generation_config.json",
            "vocab.json",
            "merges.txt",
            "model.safetensors",
            "README.md",
            "LICENSE",
        ],
    ),
}
CBOE = "https://cdn.cboe.com/api/global/us_indices/daily_prices/"
MAX_DATE = "2026-12-17"


def dump(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )
    tmp.replace(path)


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch(url, path, expected=None, attempts=6):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    if path.exists():
        if expected and sha(path) != expected:
            raise ValueError(f"Local hash mismatch: {path.name}")
        return path
    assert url.startswith("https://")
    part = path.with_suffix(path.suffix + ".part")
    for retry in range(attempts):
        start = part.stat().st_size if part.exists() else 0
        headers = {"User-Agent": "SelectiveFinancialText/1.0 (academic replication)"}
        if start:
            headers["Range"] = f"bytes={start}-"
        try:
            with requests.get(url, headers=headers, stream=True, timeout=(25, 120)) as r:
                if r.status_code == 416:
                    part.unlink(missing_ok=True)
                r.raise_for_status()
                if r.status_code == 206:
                    assert r.headers["Content-Range"].startswith(f"bytes {start}-")
                    size = int(r.headers["Content-Range"].split("/")[-1])
                else:
                    start, size = 0, int(r.headers.get("Content-Length", 0))
                with part.open("ab" if start else "wb") as f:
                    for block in r.iter_content(chunk_size=256 * 1024):
                        f.write(block)
                if size and not r.headers.get("Content-Encoding") and part.stat().st_size != size:
                    raise IOError("File size mismatch")
                checksum = sha(part)
                remote_hash = next(
                    (
                        q.headers["X-Linked-Etag"].strip('"')
                        for q in r.history
                        if "X-Linked-Etag" in q.headers
                    ),
                    "",
                )
                if (expected and checksum != expected) or (
                    len(remote_hash) == 64 and remote_hash != checksum
                ):
                    part.unlink(missing_ok=True)
                    raise ValueError(f"Changed source or failed checksum: {path.name}")
                part.replace(path)
                print(path.relative_to(ROOT), path.stat().st_size, checksum, flush=True)
                return path
        except (requests.RequestException, IOError) as e:
            print(
                path.name,
                retry,
                type(e).__name__,
                getattr(getattr(e, "response", None), "status_code", None),
                flush=True,
            )
            if retry + 1 == attempts:
                raise RuntimeError("Download failed: " + url) from None
            time.sleep(min(30, 2**retry))


def entries():
    for ticker in ("SPX", "VIX"):
        name = f"{ticker}_History.csv"
        yield (
            "cboe",
            CBOE + name,
            RAW / name,
            "Cboe public history, proprietary, local research only",
            MAX_DATE,
        )
    for key, (repo, rev, lic, files) in REPOS.items():
        for name in files:
            path = (RAW if repo.startswith("datasets/") else MODELS) / key / Path(name).name
            yield key, f"https://huggingface.co/{repo}/resolve/{rev}/{name}", path, lic, rev


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", nargs="+")
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    manifest = DATA / "sources.json"
    locked = (
        {e["file"]: e for e in json.loads(manifest.read_text("utf-8"))} if manifest.exists() else {}
    )

    def one(item):
        key, url, path, lic, rev = item
        dest = path.relative_to(CACHE).as_posix()
        old = locked.get(dest, {})
        # Cboe appends rows. Its canonical, date-limited series is also hashed in markets.py.
        fetch(url, path, old.get("sha256") if key != "cboe" else None)
        return dict(
            file=dest,
            dataset=key,
            url=url,
            revision=rev,
            license=lic,
            size=path.stat().st_size,
            sha256=sha(path),
        )

    with ThreadPoolExecutor(args.workers) as pool:
        items = list(pool.map(one, (e for e in entries() if not args.only or e[0] in args.only)))
    if not args.only:
        dump(RESULTS / "download_receipt.json", items)
        if not manifest.exists():
            dump(manifest, items)


if __name__ == "__main__":
    main()
