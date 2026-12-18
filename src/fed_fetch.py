"""Construct public FOMC release manifest from Board calendar and annual archives."""

import re
import time
import json
from collections import Counter
from urllib.parse import urljoin
from concurrent.futures import ThreadPoolExecutor
from src.download import DATA, RAW, MAX_DATE, RESULTS, dump, fetch, sha

BASE = "https://www.federalreserve.gov"
FED = RAW / "fed"


def discover():
    urls = {}
    indices = []
    for index in ["calendars"] + [f"historical{y}" for y in range(2006, 2021)]:
        url = f"{BASE}/monetarypolicy/fomc{index}.htm"
        path = fetch(url, FED / f"{index}.htm")
        indices.append(dict(url=url, sha256=sha(path)))
        page = path.read_text("utf-8-sig", errors="replace")
        links = re.findall(r"""<a[^>]*?href=["']([^"']+)["'][^>]*>(.*?)</a>""", page, flags=re.I | re.S)
        for target, label in links:
            m = re.search(r"/monetary/?(\d{8})[a-z]\.htm$", target)
            if not m or label.strip().lower() != ("html" if index == "calendars" else "statement"):
                continue
            key = m[1]
            if "20060101" <= key <= MAX_DATE.replace("-", ""):
                link = urljoin(BASE, target)
                assert link.startswith(BASE + "/newsevents/")
                if key in urls:
                    assert link == urls[key]
                urls[key] = link
    dump(DATA / "fed_indices.json", indices)
    return [dict(date=k, url=v) for k, v in sorted(urls.items())]


def main():
    lock = DATA / "fed_sources.json"
    items = json.loads(lock.read_text("utf-8")) if lock.exists() else discover()
    print("Index counts", Counter(r["date"][:4] for r in items))

    def download(rec):
        assert rec["url"].startswith(BASE + "/newsevents/")
        path = FED / (rec["date"] + ".htm")
        if not path.exists():
            time.sleep(0.5)
        fetch(rec["url"], path)
        return dict(date=rec["date"], url=rec["url"], sha256=sha(path))

    with ThreadPoolExecutor(2) as pool:
        records = list(pool.map(download, items))
    if not lock.exists():
        dump(lock, records)
    dump(RESULTS / "fed_receipt.json", records)
    print("HTML changes vs lock", sum(i.get("sha256") != j["sha256"] for i, j in zip(items, records)))
    # Canonical text checksums in fed.py are binding even when a menu changes.


if __name__ == "__main__":
    main()
