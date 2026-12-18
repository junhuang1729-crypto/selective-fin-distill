"""Deduplication, outer group folds, inner holdouts and transfer rows."""

from __future__ import annotations
import hashlib
import json
import re
import zipfile
from collections import defaultdict
import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedGroupKFold
from src.download import CACHE, DATA, RAW, RESULTS, dump, sha

LABELS = ["negative", "neutral", "positive"]
TIERS = ["50", "66", "75", "All"]


def digest(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def norm(s):
    return " ".join(s.split()).strip()


def fpb():
    observations = defaultdict(set)
    tier = {}
    raw = []
    previous = None
    with zipfile.ZipFile(RAW / "fpb" / "FinancialPhraseBank-v1.0.zip") as z:
        for k, t in enumerate(TIERS):
            name = f"FinancialPhraseBank-v1.0/Sentences_{t}Agree.txt"
            lines = z.read(name).splitlines()
            current = set()
            for line in lines:
                s, y = line.decode("latin1").rsplit("@", 1)
                key = (norm(s), LABELS.index(y))
                current.add(key)
                observations[key[0]].add(key[1])
                tier[key] = k
            raw.append(len(lines))
            if previous is not None:
                assert current <= previous
            previous = current
    keep = [
        dict(text=s, y=next(iter(ys)), tier=tier[s, next(iter(ys))])
        for s, ys in observations.items()
        if len(ys) == 1
    ]
    df = pd.DataFrame(keep)
    df["group"] = group_templates(df.text)
    summary = dict(
        raw_sizes=raw,
        distinct_sentences=len(observations),
        kept=len(df),
        conflicting_texts=len(observations) - len(df),
        groups=int(df.group.nunique()),
        largest_group=int(df.group.value_counts().max()),
        tier_counts=df.tier.value_counts().sort_index().tolist(),
        class_counts=df.y.value_counts().sort_index().tolist(),
    )
    return df, summary


def group_templates(texts):
    # No labels or agreement used to detect duplicates. All connected near-duplicates travel together.
    norm_text = [re.sub(r"\d+(?:[.,]\d+)*", "0", t.lower()) for t in texts]
    mat = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, dtype=np.float32
    ).fit_transform(norm_text)
    from scipy.sparse import vstack

    parts = []
    for start in range(0, len(norm_text), 256):
        sim = (mat[start : start + 256] @ mat.T).tocsr()
        sim.data[sim.data < 0.90] = 0
        sim.eliminate_zeros()
        parts.append(sim)
    return connected_components(vstack(parts), directed=False)[1]


def split_folds(df):
    split = pd.DataFrame(dict(group=df.group))
    cv = StratifiedGroupKFold(5, shuffle=True, random_state=417)
    for f, (remain, test) in enumerate(cv.split(df, df.y, df.group)):
        inner = StratifiedGroupKFold(8, shuffle=True, random_state=1900 + f)
        _, hold = next(inner.split(df.iloc[remain], df.y.iloc[remain], df.group.iloc[remain]))
        role = np.repeat("train", len(df))
        role[remain[hold]] = "cal"
        role[test] = "test"
        split[f"fold{f}"] = role
        assert (split.groupby("group")[f"fold{f}"].nunique() == 1).all()
    assert ((split.iloc[:, 1:] == "test").sum(axis=1) == 1).all()
    return split


def read_pairs():
    return [
        json.loads(line) for line in (DATA / "minimal_pairs_fin.jsonl").read_text("utf-8").splitlines()
    ]


def transfer():
    tw = pd.read_csv(RAW / "twitter" / "sent_valid.csv", keep_default_na=False)
    tw["text"] = tw.text.str.replace(r"https?://\S+", "", regex=True).map(norm)
    tw["y"] = tw.label.map({0: 0, 1: 2, 2: 1})
    assert tw.y.notna().all() and tw.text.str.len().min() > 0
    pairs = pd.DataFrame(
        [
            dict(text=row[name], y=LABELS.index(name), pair_id=row["pair_id"])
            for row in read_pairs()
            for name in ("positive", "negative")
        ]
    )
    fed = pd.read_csv(CACHE / "fed_sentences.csv")
    para = fed.groupby(["date", "para"], as_index=False).text.agg(" ".join)
    return {"pairs": pairs, "twitter": tw[["text", "y"]], "fed": fed, "paragraph": para}


def main():
    frame, summary = fpb()
    split = split_folds(frame)
    tr = transfer()
    combined = pd.concat(
        [d.assign(domain=k) for k, d in {"fpb": frame, **tr}.items()], ignore_index=True
    )
    for col in ["tier", "y", "para", "sentence", "group"]:
        combined[col] = combined[col].fillna(-1).astype(int)
    combined["hash"] = combined.text.map(digest)
    combined["id"] = np.arange(len(combined))
    assert set(combined.loc[combined.domain == "fpb", "hash"]).isdisjoint(
        combined.loc[combined.domain != "fpb", "hash"]
    )
    combined.to_csv(CACHE / "rows.csv", index=False, lineterminator="\n")
    identifiers = combined.drop(columns="text")
    identifiers["words"] = combined.text.str.split().str.len()
    identifiers.to_csv(RESULTS / "row_index.csv", index=False, lineterminator="\n")
    split.to_csv(RESULTS / "splits.csv", index=False, lineterminator="\n")
    summary.update(
        domains=combined.domain.value_counts().to_dict(),
        folds=[split[f"fold{f}"].value_counts().to_dict() for f in range(5)],
        row_sha256=sha(RESULTS / "row_index.csv"),
        split_sha256=sha(RESULTS / "splits.csv"),
        pair_sha256=sha(DATA / "minimal_pairs_fin.jsonl"),
    )
    dump(RESULTS / "sample.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
