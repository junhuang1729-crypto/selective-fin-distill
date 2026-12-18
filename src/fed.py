"""Extract deliberative text, with a date and content audit. HTML stays local."""

from __future__ import annotations
from datetime import datetime
import hashlib
import json
import re
import pandas as pd
from bs4 import BeautifulSoup
from src.download import CACHE, DATA, RESULTS, dump, MAX_DATE
from src.fed_fetch import FED

STOP = re.compile(
    r"^(?:Voting\b|In a related action|Information on (?:Related )?Actions|For media inquiries|More information about these plans|Implementation Note|For additional information|For release|Contact:|For further information)",
    re.I,
)


def clean(s):
    return re.sub(r"\s+([.,;:])", r"\1", " ".join(s.split())).replace("\u200b", "")


def split_sentence(text):
    # Only split after punctuation followed by a capital letter. Protect common abbreviations.
    tmp = re.sub(
        r"\b(?:U\.S\.|U\.K\.|e\.g\.|i\.e\.|Mr\.|Ms\.|Dr\.|St\.|Inc\.|No\.|Jr\.)",
        lambda m: m[0].replace(".", "\x01"),
        text,
    )
    return [s.replace("\x01", ".") for s in re.split(r'(?<=[.!?])\s+(?=[A-Z"])', tmp) if s]


def parse(path):
    article = BeautifulSoup(path.read_bytes(), "lxml").select_one("#article")
    raw_date = clean(article.select_one(".article__time").get_text(" ", strip=True))
    date = datetime.strptime(raw_date, "%B %d, %Y").strftime("%Y-%m-%d")
    time_text = clean(article.select_one(".releaseTime").get_text(" ", strip=True)).replace(
        " Share", ""
    )
    paras = []
    for p in article.select("p:not(.article__time):not(.releaseTime), li"):
        if (
            p.find_parent(["blockquote", "nav", "aside", "footer"])
            or p.select_one("p")
            or p.find_parent(class_="share")
        ):
            continue
        text = clean(p.get_text(" ", strip=True))
        if STOP.match(text) or "following domestic policy directive:" in text:
            break
        if (
            text == "Joint Statement by Central Banks"
            or "approved the following statement for release" in text
        ):
            continue
        if len(text.split()) < 5 or (p.name == "li" and "2019-10-11" != date):
            continue
        if text.startswith(("Information on Related", "Information on Actions")):
            break
        text = re.sub(r"^(?:Federal Reserve Actions|Joint Statement by Central Banks) ", "", text)
        if text not in paras:
            paras.append(text)
    assert paras and date <= MAX_DATE, (date, paras)
    return date, time_text, paras


def main():
    records = []
    all_rows = []
    for r in json.loads((DATA / "fed_sources.json").read_text("utf-8")):
        file_id = r["date"]
        date, time_text, paras = parse(FED / (file_id + ".htm"))
        rows = []
        for i, para in enumerate(paras):
            for j, s in enumerate(split_sentence(para)):
                rows.append(dict(date=date, para=i, sentence=j, text=s))
        records.append(
            dict(
                file_key=file_id,
                date=date,
                posted=time_text,
                n_paragraphs=len(paras),
                n_sentences=len(rows),
                words=sum(len(s.split()) for s in paras),
                sha256=hashlib.sha256("\n".join(paras).encode()).hexdigest(),
            )
        )
        all_rows += rows
    out = pd.DataFrame(records)
    assert out.date.is_unique and out.date.is_monotonic_increasing
    lock = DATA / "fed_text.csv"
    if lock.exists():
        prev = pd.read_csv(lock, dtype=str)
        pd.testing.assert_frame_equal(prev[["date", "sha256"]], out[["date", "sha256"]])
    else:
        out.to_csv(lock, index=False, lineterminator="\n")
    df = pd.DataFrame(all_rows)
    df.to_csv(CACHE / "fed_sentences.csv", index=False)
    print(out[["n_paragraphs", "n_sentences", "words"]].describe())
    print(out.loc[out.file_key != out.date.str.replace("-", ""), ["file_key", "date"]])
    print("N", len(df), "length distribution", df.text.str.split().str.len().describe())
    dump(
        RESULTS / "fed_summary.json",
        dict(
            releases=len(out),
            paragraphs=int(out.n_paragraphs.sum()),
            sentences=len(df),
            start=out.date.min(),
            end=out.date.max(),
            words=int(out.words.sum()),
        ),
    )


if __name__ == "__main__":
    main()
