"""L1 strict generative baseline and L2 option-restricted teacher and referee."""

from __future__ import annotations
import argparse
from src.parsing import parse_json, parse_wrapped
import numpy as np
from src.neural import (
    OUT,
    MODELS,
    CACHE,
    rows,
    environment,
    now,
    seed_everything,
    minibatch,
    ordered_batches,
    atomic_npz,
    tokenizer,
    bench_indices,
    timings,
    fingerprint,
)
from src.prepare import LABELS
from src.download import dump, sha
import torch
from transformers import AutoModelForCausalLM

SYSTEM = "You classify financial news from an investor's perspective. Follow the requested output format exactly."
TASK = (
    "Classify the likely effect of the news on the named company's stock price. "
    "Use only the stated facts. Use neutral if the news has no clear financial direction."
)
JSON_RULE = (
    'Return only one JSON object with keys "label" (negative, neutral or positive) '
    'and "confidence" (a number from 0 to 1 giving the probability that your label is correct).'
)
CHUNK = 512


def prompt(text, kind, version=0):
    if kind == "l1":
        if version == 0:
            return f"{TASK}\n{JSON_RULE}\nNews: {text}"
        return f"News: {text}\n{TASK}\n{JSON_RULE}"
    choices = [LABELS[(k + version) % 3] for k in range(3)]
    options = ", ".join(f"{c} = {name}" for c, name in zip("ABC", choices))
    return (
        f"{TASK}\nOptions: {options}.\nNews: {text}\n"
        "Reply with the single letter A, B or C. No punctuation or explanation."
    )


def chat(tok, p):
    return tok.apply_chat_template(
        [{"role": "system", "content": SYSTEM}, {"role": "user", "content": p}],
        tokenize=False,
        add_generation_prompt=True,
    )


def codes(tok):
    ids = [tok.encode(letter, add_special_tokens=False) for letter in "ABC"]
    assert all(len(i) == 1 for i in ids)
    return [i[0] for i in ids]


@torch.inference_mode()
def option_scores(model, batch, token_ids, v):
    z = model(**batch, use_cache=False, logits_to_keep=1).logits[:, -1, token_ids].float()
    return torch.roll(z, shifts=v, dims=1).cpu().numpy()


@torch.inference_mode()
def generate(model, tok, batch):
    n = batch["input_ids"].shape[1]
    output = model.generate(
        **batch,
        max_new_tokens=28,
        do_sample=False,
        pad_token_id=tok.pad_token_id,
        temperature=None,
        top_k=None,
        top_p=None,
        use_cache=True,
    )
    return tok.batch_decode(output[:, n:], skip_special_tokens=True)


def execute(kind, model, tok, frame, split):
    path = OUT / (kind + ".npz")
    receipt = OUT / (kind + ".json")
    sig = fingerprint()
    if path.exists() and receipt.exists():
        assert str(np.load(path)["fingerprint"]) == sig
        return
    selection = frame.domain.isin(["fpb", "twitter", "pairs"])
    idx = frame.index[selection].to_numpy()
    assert np.array_equal(idx, np.arange(len(idx)))
    texts = frame.text.to_list()
    variants = 3 if kind == "l2" else 2
    token_ids = codes(tok)
    values = []
    elapsed = []
    nbytes = []
    cache = CACHE / "chunks"
    cache.mkdir(exist_ok=True)
    for v in range(variants):
        prompts = [chat(tok, prompt(texts[i], kind, v)) for i in idx]
        ids = tok(prompts, add_special_tokens=False, return_attention_mask=False)["input_ids"]
        assert max(map(len, ids)) < 1024
        order = np.argsort(list(map(len, ids)), kind="stable")
        array = np.empty((len(idx), 3 if kind == "l2" else 4), dtype=np.float32)
        seconds = 0.0
        peak = 0
        for j in range(0, len(idx), CHUNK):
            piece = order[j : j + CHUNK]
            prefix = "l1_paired" if kind == "l1" else kind
            part = cache / f"{prefix}_{v}_{j}.npz"
            if part.exists():
                with np.load(part) as saved:
                    assert str(saved["fingerprint"]) == sig and np.array_equal(saved["idx"], piece)
                    array[piece] = saved["data"]
                    seconds += float(saved["elapsed"])
                    peak = max(peak, int(saved["peak"]))
                continue
            torch.cuda.reset_peak_memory_stats()
            t0 = now()
            for ix in ordered_batches(ids, piece, size=32, tokens=4096):
                batch = minibatch(tok, ids, ix)
                if kind == "l2":
                    array[ix] = option_scores(model, batch, token_ids, v)
                else:
                    output = generate(model, tok, batch)
                    array[ix] = np.array([(*parse_json(s), *parse_wrapped(s)) for s in output])
            dt = now() - t0
            seconds += dt
            peak = max(peak, torch.cuda.max_memory_allocated())
            atomic_npz(part, idx=piece, data=array[piece], elapsed=dt, peak=peak, fingerprint=sig)
            print(kind, v, j + len(piece), "/", len(idx), round(seconds, 1), "sec", flush=True)
        elapsed.append(seconds)
        nbytes.append(peak)
        values.append(array)
    result = np.stack(values)
    if kind == "l2":
        sample = bench_indices(frame, split)

        def one(i):
            p = chat(tok, prompt(texts[i], kind, 0))
            batch = tok(p, return_tensors="pt", add_special_tokens=False).to("cuda")
            return option_scores(model, batch, token_ids, 0)

        ms = timings(sample, one)
        atomic_npz(OUT / "latency_l2.npz", idx=sample, ms=ms)
        atomic_npz(path, idx=idx, logits=result, fingerprint=sig)
    else:
        atomic_npz(
            path,
            idx=idx,
            labels=result[:, :, 0].astype(int),
            confidence=result[:, :, 1],
            wrapped_labels=result[:, :, 2].astype(int),
            wrapped_confidence=result[:, :, 3],
            fingerprint=sig,
        )
    dump(
        receipt,
        dict(
            rows=len(idx),
            parameters=sum(p.numel() for p in model.parameters()),
            seconds_per_template=elapsed,
            peak_bytes=nbytes,
            option_ids=token_ids,
            wrapped_validity=(result[:, :, 2] >= 0).mean(axis=1).tolist() if kind == "l1" else None,
            syntax_validity=(result[:, :, 0] >= 0).mean(axis=1).tolist() if kind == "l1" else None,
            sha256=sha(path),
            signature=sig,
        ),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["l1", "l2", "both"])
    args = ap.parse_args()
    environment()
    seed_everything(17)
    frame, split = rows()
    tok = tokenizer("qwen")
    tok.padding_side = "left"
    model = (
        AutoModelForCausalLM.from_pretrained(
            MODELS / "qwen",
            use_safetensors=True,
            local_files_only=True,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
        )
        .to("cuda")
        .eval()
    )
    for kind in ["l2", "l1"] if args.kind == "both" else [args.kind]:
        execute(kind, model, tok, frame, split)


if __name__ == "__main__":
    main()
