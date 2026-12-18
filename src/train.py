"""L4 in grouped cross-validation. The holdout has no role in learning weights."""

from __future__ import annotations
import argparse
import gc
import math
import json
from src.neural import (
    OUT,
    MODELS,
    CACHE,
    rows,
    environment,
    now,
    seed_everything,
    encode,
    minibatch,
    ordered_batches,
    atomic_npz,
    tokenizer,
    bench_indices,
    timings,
    fingerprint,
)
import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, get_linear_schedule_with_warmup
from src.download import SEEDS, dump, sha
from scipy.special import softmax

EPOCHS = 4
LR = 2e-5
BATCH = 32
ALPHA = 0.25


def soft_targets(frame, train, kd):
    y = frame.y.to_numpy()[train]
    targets = np.eye(3, dtype=np.float32)[y]
    if kd:
        with np.load(OUT / "l2.npz") as teacher:
            assert str(teacher["fingerprint"]) == fingerprint()
            assert np.array_equal(teacher["idx"][train], train)
            soft = softmax(teacher["logits"][:, train, :].astype(np.float64) / 1.5, axis=-1).mean(
                axis=0
            )
        targets = (1 - ALPHA) * targets + ALPHA * soft
    assert np.allclose(targets.sum(1), 1)
    return torch.as_tensor(targets, dtype=torch.float32, device="cuda")


@torch.inference_mode()
def predict(model, tok, ids, idx, pair_ids):
    model.eval()
    out = np.zeros((len(ids), 3), np.float32)
    reps = np.zeros((len(pair_ids), model.config.hidden_size), np.float32)
    positions = {int(i): k for k, i in enumerate(pair_ids)}
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for ix in ordered_batches(ids, idx, 64, 4096):
            batch = minibatch(tok, ids, ix)
            h = model.roberta(**batch).last_hidden_state
            out[ix] = model.classifier(h).float().cpu().numpy()
            selected = [j for j, i in enumerate(ix) if i in positions]
            if selected:
                reps[[positions[ix[j]] for j in selected]] = h[selected, 0].float().cpu().numpy()
    assert np.isfinite(out[idx]).all() and np.linalg.norm(reps, axis=1).min() > 0
    return out[idx], reps


def run_one(frame, split, ids, tok, fold, seed, kind, save_model=False):
    name = f"{kind}_f{fold}_s{seed}"
    path = OUT / (name + ".npz")
    receipt = OUT / (name + ".json")
    kd = kind == "kd"
    signature = fingerprint() + ("_" + sha(OUT / "l2.npz") if kd else "")
    if path.exists() and receipt.exists():
        assert json.loads(receipt.read_text())["signature"] == signature
        print("reusing", name, flush=True)
        return
    seed_everything(seed)
    train = np.flatnonzero(split[f"fold{fold}"] == "train")
    valid = np.flatnonzero(split[f"fold{fold}"] != "train")
    idx = np.r_[valid, np.arange(len(split), len(frame))]
    pairs = frame.index[frame.domain == "pairs"].to_numpy()
    assert not np.intersect1d(train, idx).size
    torch.cuda.reset_peak_memory_stats()
    target = soft_targets(frame, train, kd)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODELS / "roberta",
        num_labels=3,
        use_safetensors=True,
        local_files_only=True,
        attn_implementation="sdpa",
    ).cuda()
    parameters = sum(x.numel() for x in model.parameters())
    model.train()
    decay, no_decay = [], []
    for name_param, param in model.named_parameters():
        (no_decay if param.ndim == 1 else decay).append(param)
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": 0.01}, {"params": no_decay, "weight_decay": 0.0}],
        lr=LR,
        eps=1e-8,
        fused=True,
    )
    nsteps = math.ceil(len(train) / BATCH) * EPOCHS
    schedule = get_linear_schedule_with_warmup(opt, round(0.06 * nsteps), nsteps)
    rng = np.random.default_rng(seed)
    hist = []
    start = now()
    print(name, "start", len(train), "N parameters", parameters, flush=True)
    for epoch in range(EPOCHS):
        model.train()
        order = rng.permutation(len(train))
        loss_sum = torch.zeros((), device="cuda")
        for step in range(0, len(train), BATCH):
            subset = order[step : step + BATCH]
            batch = minibatch(tok, ids, train[subset], limit=128)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(**batch).logits
                loss = torch.nn.functional.cross_entropy(logits.float(), target[subset])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            schedule.step()
            loss_sum.add_(loss.detach() * len(subset))
        hist.append(float(loss_sum.cpu()) / len(train))
        assert math.isfinite(hist[-1])
        print(
            name,
            "epoch",
            epoch + 1,
            "loss",
            round(hist[-1], 5),
            "elapsed",
            round(now() - start, 2),
            flush=True,
        )
    fit_secs = now() - start
    peak = int(torch.cuda.max_memory_allocated())
    del opt, schedule
    start = now()
    pred, reps = predict(model, tok, ids, idx, pairs)
    eval_secs = now() - start
    if fold == 0 and seed == SEEDS[0] and (kd or save_model):
        dest = CACHE / "deployment" / kind
        model.save_pretrained(dest, safe_serialization=True)
        tok.save_pretrained(dest)
        sample = bench_indices(frame, split)
        texts = frame.text.to_list()

        @torch.inference_mode()
        def one(i):
            data = tok(texts[i], return_tensors="pt", max_length=512, truncation=True).to("cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                return model(**data).logits.float().cpu().numpy()

        ms = timings(sample, one)
        atomic_npz(OUT / f"latency_{kind}.npz", idx=sample, ms=ms)
    atomic_npz(path, idx=idx, logits=pred, pair_ids=pairs, hidden=reps)
    dump(
        receipt,
        dict(
            name=name,
            signature=signature,
            n_train=len(train),
            n_eval=len(idx),
            fold=fold,
            seed=seed,
            soft_weight=ALPHA if kd else 0,
            parameters=parameters,
            epochs=EPOCHS,
            steps=nsteps,
            lr=LR,
            batch_size=BATCH,
            training_seconds=fit_secs,
            eval_seconds=eval_secs,
            peak_fit_bytes=peak,
            training_loss=hist,
            train_truncated=sum(len(ids[i]) > 128 for i in train),
            sha256=sha(path),
        ),
    )
    print(name, "finished", round(fit_secs, 2), round(eval_secs, 2), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=["ce", "kd"], required=True)
    ap.add_argument("--folds", nargs="+", type=int, default=list(range(5)))
    ap.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    args = ap.parse_args()
    environment()
    frame, split = rows()
    tok = tokenizer("roberta")
    ids = encode(tok, frame.text)
    for f in args.folds:
        for seed in args.seeds:
            run_one(frame, split, ids, tok, f, seed, args.kind)
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
