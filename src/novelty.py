"""Prior-only input novelty controls, separate from classifier uncertainty."""

from __future__ import annotations
import collections
import hashlib
import re
import math
import json
from urllib.parse import urljoin
import numpy as np
import pandas as pd
from bs4 import BeautifulSoup
from sklearn.feature_extraction.text import TfidfVectorizer
from src.download import CACHE, DATA, RAW, RESULTS, dump, sha, fetch
from src.fed_fetch import FED, BASE
from src.fed import clean

HISTORY = 24
VOCAB = 2**18
TOKEN = re.compile(r"[a-z]+(?:'[a-z]+)?|[0-9]+(?:[.,][0-9]+)*")


def words(text):
    return ["<num>" if t[0].isdigit() else t for t in TOKEN.findall(text.lower())]


def prior_documents():
    lock = DATA / "novelty_warmup.json"
    if lock.exists():
        sources = json.loads(lock.read_text())
    else:
        sources = []
        for year in range(2003, 2006):
            path = fetch(
                BASE + f"/monetarypolicy/fomchistorical{year}.htm", FED / f"historical{year}.htm"
            )
            soup = BeautifulSoup(path.read_bytes(), "lxml")
            for tag in soup.select("a[href]"):
                if tag.get_text(strip=True).lower() == "statement":
                    href = tag["href"]
                    key = re.search(r"/(\d{8})/", href)[1]
                    sources.append(dict(date=key, url=urljoin(BASE, href)))
    prior = {}
    for item in sources:
        assert item["url"].startswith(BASE + "/boarddocs/")
        path = fetch(item["url"], FED / "prior" / (item["date"] + ".htm"), expected=item.get("sha256"))
        item["sha256"] = sha(path)
        soup = BeautifulSoup(path.read_bytes(), "lxml")
        parts = []
        for p in soup.select("p"):
            line = clean(p.get_text(" ", strip=True))
            if line.startswith("Voting"):
                break
            if len(line) > 60:
                parts.append(line)
        assert parts
        prior[pd.to_datetime(item["date"])] = " ".join(parts)
    if not lock.exists():
        dump(lock, sources)
    assert len(prior) == HISTORY
    return prior


def symbols(tokens):
    # A fixed vocabulary of buckets avoids learning a vocabulary from future texts.
    return [
        int.from_bytes(hashlib.blake2s(t.encode(), digest_size=4).digest(), "little") % VOCAB
        for t in tokens
    ]


def score_input(history, document):
    """Mean negative log probability under an interpolated word trigram, in nats.
    P1 has total prior mass 50. Higher orders shrink to shorter contexts with mass 5.
    """
    uni = collections.Counter()
    bi = collections.Counter()
    tri = collections.Counter()
    left1 = collections.Counter()
    left2 = collections.Counter()
    for text in history:
        vals = [-2, -1] + symbols(words(text))
        for a, b, c in zip(vals, vals[1:], vals[2:]):
            uni[c] += 1
            bi[b, c] += 1
            tri[a, b, c] += 1
            left1[b] += 1
            left2[a, b] += 1
    N = sum(uni.values())
    tok = [-2, -1] + symbols(words(document))
    nll = []
    novel = []
    for a, b, c in zip(tok, tok[1:], tok[2:]):
        p = (uni[c] + 50 / VOCAB) / (N + 50)
        p = (bi[b, c] + 5 * p) / (left1[b] + 5)
        p = (tri[a, b, c] + 5 * p) / (left2[a, b] + 5)
        nll.append(-math.log(p))
        novel.append(tri[a, b, c] == 0)
    tf = TfidfVectorizer(
        analyzer="word",
        tokenizer=words,
        token_pattern=None,
        lowercase=False,
        ngram_range=(1, 2),
        norm="l2",
        sublinear_tf=True,
    )
    matrix = tf.fit_transform(history)
    point = tf.transform([document])
    sim = (matrix @ point.T).toarray().ravel()
    return dict(
        novelty=float(np.mean(nll)),
        unseen=float(np.mean(novel)),
        tfidf=1 - float(sim.mean()),
        nearest=1 - float(sim.max()),
    )


def rolling_novelty(documents, prior, window=HISTORY):
    assert (window is None or 0 < window <= len(prior)) and max(prior) < min(documents)
    history = [prior[t] for t in sorted(prior)]
    dates = sorted(prior)
    records = []
    for date in sorted(documents):
        assert dates[-1] < date
        reference = history if window is None else history[-window:]
        records.append(
            dict(date=date, reference_end=dates[-1], **score_input(reference, documents[date]))
        )
        history.append(documents[date])
        dates.append(date)
    return pd.DataFrame(records)


def multiscale(documents, prior):
    """The 24-report model is primary. The two other histories are sensitivity checks."""
    raw = rolling_novelty(documents, prior)
    for n, label in [(8, "short"), (None, "expanding")]:
        x = rolling_novelty(documents, prior, n)
        pd.testing.assert_frame_equal(raw[["date", "reference_end"]], x[["date", "reference_end"]])
        for k in ["novelty", "tfidf"]:
            raw[k + "_" + label] = x[k]
    return raw


def get_documents():
    df = pd.read_csv(CACHE / "fed_sentences.csv", parse_dates=["date"])
    return df.groupby("date").text.agg(" ".join).to_dict()


def lexicon_scores():
    """Conservative dictionary benchmark, using only entries still flagged 2009."""
    source = json.loads((DATA / "lexicon.json").read_text())
    path = fetch(source["url"], RAW / "lm.csv", expected=source["sha256"])
    master = pd.read_csv(path, keep_default_na=False, encoding="latin1")
    pos, neg, unc = [
        set(master.loc[master[k] == 2009, "Word"].str.lower())
        for k in ["Positive", "Negative", "Uncertainty"]
    ]

    def evaluate(s):
        w = words(s)
        n = max(len(w), 1)
        return sum((t in pos) - (t in neg) for t in w) / n, sum(t in unc for t in w) / n

    df = pd.read_csv(CACHE / "fed_sentences.csv", parse_dates=["date"])
    df["tone"], df["uncertain"] = zip(*df.text.map(evaluate))
    return df.groupby("date", as_index=False).agg(
        lm_mean=("tone", "mean"),
        lm_var=("tone", lambda s: s.var(ddof=0)),
        lm_uncertain=("uncertain", "mean"),
    )


def main():
    docs = get_documents()
    prior = prior_documents()
    scores = multiscale(docs, prior).merge(lexicon_scores(), on="date", validate="one_to_one")
    scores.to_csv(RESULTS / "novelty.csv", index=False, lineterminator="\n")
    print(scores.nlargest(5, "novelty").to_string(index=False))
    print(scores[["novelty", "tfidf", "unseen"]].describe())


if __name__ == "__main__":
    main()
