"""GPU-only training and timing utilities. Load only local public safetensors."""

from __future__ import annotations
import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import random
import platform
import time
import numpy as np
import pandas as pd
import torch
import transformers
from src.download import CACHE, RESULTS, MODELS, dump, sha
from transformers import AutoTokenizer

OUT = RESULTS / "models"
OUT.mkdir(parents=True, exist_ok=True)


def environment():
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(), (
        "Requires a BF16-capable CUDA GPU."
    )
    p = torch.cuda.get_device_properties(0)
    torch.set_num_threads(4)
    dump(
        RESULTS / "hardware.json",
        dict(
            device=p.name,
            capability=[p.major, p.minor],
            memory_bytes=p.total_memory,
            torch=torch.__version__,
            cuda=torch.version.cuda,
            transformers=transformers.__version__,
            python=platform.python_version(),
            os=platform.system(),
            compute="bfloat16 autocast, fp32 reductions and optimizer for encoder training",
        ),
    )


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=False)


def now():
    torch.cuda.synchronize()
    return time.perf_counter()


def rows():
    rows = pd.read_csv(CACHE / "rows.csv", keep_default_na=False)
    split = pd.read_csv(RESULTS / "splits.csv")
    assert np.array_equal(rows.id.values, np.arange(len(rows)))
    assert (rows.iloc[: len(split)].domain == "fpb").all()
    assert pd.read_csv(RESULTS / "row_index.csv").hash.equals(rows.hash)
    return rows, split


def tokenizer(model):
    return AutoTokenizer.from_pretrained(MODELS / model, local_files_only=True, trust_remote_code=False)


def encode(tokenizer, texts, limit=512):
    return tokenizer(
        list(texts),
        padding=False,
        truncation=True,
        max_length=limit,
        return_token_type_ids=False,
        return_attention_mask=False,
    )["input_ids"]


def minibatch(tok, ids, idx, limit=None):
    seq = [ids[i] for i in idx]
    if limit:
        seq = [s if len(s) <= limit else s[: limit - 1] + [s[-1]] for s in seq]
    batch = tok.pad(
        {"input_ids": seq},
        padding=True,
        pad_to_multiple_of=8,
        return_tensors="pt",
        return_attention_mask=True,
        verbose=False,
    )
    return {k: v.to("cuda") for k, v in batch.items()}


def ordered_batches(ids, idx, size=48, tokens=4096):
    ids_sorted = sorted(idx, key=lambda i: len(ids[i]))
    i = 0
    while i < len(ids_sorted):
        n = min(size, len(ids_sorted) - i)
        while n > 1 and n * len(ids[ids_sorted[i + n - 1]]) > tokens:
            n -= 1
        yield ids_sorted[i : i + n]
        i += n


def atomic_npz(path, **kwargs):
    tmp = path.with_suffix(".part.npz")
    np.savez_compressed(tmp, **kwargs)
    tmp.replace(path)


def fingerprint():
    return sha(RESULTS / "row_index.csv") + "_" + sha(RESULTS / "splits.csv")


def bench_indices(df, split, n=256):
    candidates = np.flatnonzero(split.fold0 == "test")
    return np.random.default_rng(198).choice(candidates, size=n, replace=False)


def timings(ids, call, warmups=24):
    """Warm single-item wall time including tokenization, transfers and synchronization."""
    for i in ids[:warmups]:
        call(i)
    elapsed = []
    for i in ids:
        start = now()
        call(i)
        elapsed.append(1000 * (now() - start))
    return np.asarray(elapsed)
