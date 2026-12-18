"""L3. Match a frozen encoder to probes with and without a topic tangent feature."""

from __future__ import annotations
import re
import numpy as np
from src.neural import (
    OUT,
    MODELS,
    rows,
    environment,
    now,
    seed_everything,
    encode,
    minibatch,
    ordered_batches,
    atomic_npz,
    tokenizer,
    fingerprint,
)
import torch
from transformers import AutoModel
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from src.download import dump, sha

CUES = re.compile(
    r"\b(?:rose|fell|rise[sn]?|fallen|fall[s]?|rising|falling|risen|grew|grow[s]?|grown|"
    r"shrank|shrink[s]?|increase[sd]?|decrease[sd]?|growth|declin(?:e[ds]?|ing)|gain(?:s|ed)?|"
    r"dropped|drop[s]?|jump(?:s|ed)?|up|down|above|below|higher|lower|expan(?:d(?:ed|s)?|sion)|"
    r"improv(?:e[ds]?|ement)|reduc(?:e[ds]?|tion)|weaker|stronger|boost(?:ed)?|cut[s]?)\b",
    re.I,
)


def unit(z):
    return z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-12)


def tangent(z, anchor, active):
    # Tangent component of the displacement at the topic-only point on the unit sphere.
    x, u = unit(z.astype(np.float64)), unit(anchor.astype(np.float64))
    delta = x - np.sum(x * u, axis=1, keepdims=True) * u
    delta[~active] = 0
    return delta


@torch.inference_mode()
def hidden(model, tok, text):
    ids = encode(tok, text)
    result = np.empty((len(ids), model.config.hidden_size), dtype=np.float32)
    # Use FP32 for comparing near-collinear unit vectors.
    for ix in ordered_batches(ids, list(range(len(ids))), 64, 4096):
        out = model(**minibatch(tok, ids, ix)).last_hidden_state
        result[ix] = out[:, 0].float().cpu().numpy()
    assert np.isfinite(result).all()
    return result


def fit_probe(features, frame, split):
    preds = []
    for f in range(5):
        train = np.flatnonzero(split[f"fold{f}"] == "train")
        idx = np.r_[np.flatnonzero(split[f"fold{f}"] != "train"), np.arange(len(split), len(frame))]
        scaler = StandardScaler().fit(features[train])
        model = LogisticRegression(C=0.01, max_iter=2000, solver="lbfgs", random_state=17)
        model.fit(scaler.transform(features[train]), frame.y.to_numpy()[train])
        assert np.array_equal(model.classes_, np.arange(3))
        preds.append((idx, model.decision_function(scaler.transform(features[idx]))))
    return preds


def run(model_name, frame, split):
    tok = tokenizer(model_name)
    model = (
        AutoModel.from_pretrained(
            MODELS / model_name,
            local_files_only=True,
            use_safetensors=True,
            add_pooling_layer=False,
            attn_implementation="sdpa",
        )
        .cuda()
        .eval()
    )
    t0 = now()
    z = hidden(model, tok, frame.text)
    secs = now() - t0
    features = {model_name: unit(z)}
    meta = dict(n_rows=len(frame), seconds=secs, parameters=sum(p.numel() for p in model.parameters()))
    if model_name == "bge":
        masked = [CUES.sub(tok.mask_token, t) for t in frame.text]
        active = frame.text.to_numpy() != np.array(masked)
        t0 = now()
        anchor = z.copy()
        anchor[active] = hidden(model, tok, [t for t, use in zip(masked, active) if use])
        meta["anchor_seconds"] = now() - t0
        meta["masked_rows"] = int(active.sum())
        meta["masked_fpb_fraction"] = float(active[: len(split)].mean())
        delta = tangent(z, anchor, active)
        meta["max_tangent_dot"] = float(
            np.max(np.abs(np.sum(delta * unit(anchor.astype(float)), axis=1)))
        )
        features["residual"] = unit(delta)
        features["combined"] = np.hstack([features["bge"], features["residual"]])
        pairs = frame.domain == "pairs"
        assert np.all(np.array(masked)[pairs][0::2] == np.array(masked)[pairs][1::2])
    for name, x in features.items():
        t0 = now()
        result = fit_probe(x.astype(float), frame, split)
        path = OUT / f"probe_{name}.npz"
        atomic_npz(
            path,
            **{f"idx{f}": idx for f, (idx, _) in enumerate(result)},
            **{f"logits{f}": logits for f, (_, logits) in enumerate(result)},
            hidden=x[frame.domain == "pairs"].astype(np.float32),
            fingerprint=fingerprint(),
        )
        meta[name] = dict(probe_seconds=now() - t0, sha256=sha(path))
        print(name, meta[name], flush=True)
    dump(OUT / f"frozen_{model_name}.json", meta)


def main():
    environment()
    seed_everything(17)
    frame, split = rows()
    for model in ["bge", "roberta"]:
        run(model, frame, split)


if __name__ == "__main__":
    main()
