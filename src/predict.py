"""Reconstruct strictly held-out predictions, calibration fits and transfer statistics."""

from __future__ import annotations
from dataclasses import dataclass
from functools import lru_cache
import json
import os
import numpy as np
import pandas as pd
from scipy.special import softmax
from src.download import RESULTS, SEEDS, sha
from src.metrics import entropy, components, temperature, thresholds, route, margin

REPLAY = (
    os.environ.get("FIN_TEXT_REPLAY", "0" if (RESULTS / "models" / "l2.npz").is_file() else "1") == "1"
)
OUT = RESULTS / ("replay" if REPLAY else "models")
TABLES = RESULTS / "tables"
TABLES.mkdir(exist_ok=True, parents=True)


@lru_cache(maxsize=1)
def verify_replay():
    hashes = json.loads((RESULTS / "replay" / "hashes.json").read_text())
    actual = {p.name: sha(p) for p in (RESULTS / "replay").glob("*.npz")}
    if actual != hashes or len(hashes) != 58:
        raise ValueError("Unexpected or modified model receipts")


def index():
    if REPLAY:
        verify_replay()
    return pd.read_csv(RESULTS / "row_index.csv", keep_default_na=False), pd.read_csv(
        RESULTS / "splits.csv"
    )


def load_logits(model, f, seed, rows):
    data = np.full((len(rows), 3), np.nan)
    if model in ("ce", "kd"):
        with np.load(OUT / f"{model}_f{f}_s{seed}.npz") as a:
            data[a["idx"]] = a["logits"]
    elif model.startswith("probe_"):
        with np.load(OUT / (model + ".npz")) as a:
            data[a[f"idx{f}"]] = a[f"logits{f}"]
    elif model == "l2":
        with np.load(OUT / "l2.npz") as a:
            data[a["idx"]] = a["logits"][0]
    else:
        raise KeyError(model)
    return data


@dataclass
class Fold:
    cal: np.ndarray
    test: np.ndarray
    temperatures: np.ndarray
    scaled: np.ndarray
    raw: np.ndarray
    common: np.ndarray
    logits: np.ndarray

    def policy(self, ensemble=False):
        p = self.scaled.mean(0) if ensemble else self.scaled[0]
        th = thresholds(p[self.cal])
        return p, route(p, th), th


def fold(model, f, rows, split):
    cal = np.flatnonzero(split[f"fold{f}"] == "cal")
    test = np.flatnonzero(split[f"fold{f}"] == "test")
    seeds = SEEDS if model in ["ce", "kd"] else [17]
    logits = np.stack([load_logits(model, f, seed, rows) for seed in seeds])
    y = rows.y.to_numpy()
    temperatures = np.array([temperature(z[cal], y[cal]) for z in logits])
    assert np.all(np.isfinite(logits[:, test]))
    if model != "l2":
        train = np.flatnonzero(split[f"fold{f}"] == "train")
        assert np.isnan(logits[:, train]).all()
    raw = softmax(logits, axis=-1)
    scaled = softmax(logits / temperatures[:, None, None], axis=-1)
    common = softmax(logits / temperatures.mean(), axis=-1)
    return Fold(cal, test, temperatures, scaled, raw, common, logits)


def documents(model, f, rows, split):
    """One sentence per row, then one equally weighted observation per release."""
    x = fold(model, f, rows, split)
    idx = np.flatnonzero(rows.domain == "fed")
    df = rows.loc[idx, ["date", "words", "hash"]].copy()
    df.date = pd.to_datetime(df.date)
    p1, gate, cutoff = x.policy()
    mix, gate_mix, _ = x.policy(True)
    df["rejection"] = (gate[idx] != 0).astype(float)
    df["human"] = (gate[idx] == 2).astype(float)
    df["reject_mix"] = (gate_mix[idx] != 0).astype(float)
    df["gap"] = margin(p1[idx])
    df["sentiment"] = mix[idx, 2] - mix[idx, 0]
    df["sentiment_single"] = p1[idx, 2] - p1[idx, 0]
    df["predicted"] = p1[idx].argmax(1)
    df["p_neg"], df["p_neu"], df["p_pos"] = mix[idx].T
    df["entropy_single"] = entropy(p1[idx])
    df["neg_rate"] = (mix[idx].argmax(1) == 0).astype(float)
    for q in [0.10, 0.30]:
        t = np.quantile(margin(p1[x.cal]), q)
        df["reject" + str(int(100 * q))] = (df.gap < t).astype(float)
    for suffix, tensor in [("", x.scaled), ("_raw", x.raw), ("_common", x.common)]:
        h, a, i = components(tensor[:, idx])
        for name, z in zip(["total", "within", "mi"], [h, a, i]):
            df[name + suffix] = z
    df["variance"] = np.var(x.scaled[:, idx, :], axis=0).sum(1)
    for j, seed in enumerate(SEEDS):
        q = x.scaled[j]
        df[f"r_s{seed}"] = (route(q[idx], thresholds(q[x.cal])) != 0).astype(float)
    # Keep a prior-only exact repetition measure. New text can also share words with earlier text.
    df["reused"] = df.date.gt(df.groupby("hash").date.transform("min")).astype(float)
    groups = df.groupby("date", sort=True)
    event = groups.mean(numeric_only=True)
    event["sentences"] = groups.size()
    event["words"] = groups.words.sum()
    event["log_sentences"] = np.log(event.sentences)
    event["log_words"] = np.log(event.words)
    event["dispersion"] = groups.sentiment.var(ddof=0)
    event["pooled_entropy"] = entropy(event[["p_neg", "p_neu", "p_pos"]].to_numpy())
    event["between"] = event["pooled_entropy"] - event.total
    assert event.between.min() > -1.0e-10
    event.drop(columns="predicted", inplace=True)
    event["reject_seedavg"] = event[[f"r_s{s}" for s in SEEDS]].mean(axis=1)
    event["date"] = event.index
    event.reset_index(drop=True, inplace=True)
    novelty = pd.read_csv(RESULTS / "novelty.csv", parse_dates=["date", "reference_end"])
    event = event.merge(novelty, on="date", validate="one_to_one")
    assert len(event) == df.date.nunique() and event.reference_end.lt(event.date).all()
    assert np.allclose(event.total, event.within + event.mi, atol=1e-12, rtol=0)
    return event, df.reset_index(drop=True)


def full_prediction(model, rows, split):
    """Copy only outer test rows; use the fixed fold-zero model for external rows."""
    ensembles = {}
    variants = ["single", "ensemble"] if model in ["ce", "kd"] else ["single"]
    for variant in variants:
        ensembles[variant] = dict(
            p=np.full((len(rows), 3), np.nan),
            unscaled=np.full((len(rows), 3), np.nan),
            gate=np.full(len(rows), -1, dtype=int),
            fold=np.full(len(rows), -1, dtype=int),
        )
    records = []
    for f in range(5):
        out = fold(model, f, rows, split)
        take = np.r_[out.test, np.arange(len(split), len(rows))] if f == 0 else out.test
        for j, t in enumerate(out.temperatures):
            q = thresholds(out.scaled[j, out.cal])
            records.append(
                dict(
                    model=model,
                    fold=f,
                    seed=(SEEDS[j] if model in ["ce", "kd"] else 0),
                    temperature=t,
                    lower=q[0],
                    upper=q[1],
                    n_cal=len(out.cal),
                    n_test=len(out.test),
                )
            )
        for variant, result in ensembles.items():
            ensemble = variant == "ensemble"
            p, gate, th = out.policy(ensemble)
            if ensemble:
                records.append(
                    dict(
                        model=model + "_ens",
                        fold=f,
                        seed=-1,
                        temperature=None,
                        lower=th[0],
                        upper=th[1],
                        n_cal=len(out.cal),
                        n_test=len(out.test),
                    )
                )
            result["unscaled"][take] = (out.raw.mean(0) if ensemble else out.raw[0])[take]
            result["p"][take] = p[take]
            result["gate"][take] = gate[take]
            result["fold"][take] = f
    for result in ensembles.values():
        assert np.all(result["fold"] >= 0)
    return ensembles, records
