"""ALFRED public bulk form. Keep the last released observation at each vintage.
Only date stamps and hashes are committed. Never carry a current vintage backwards.
"""

from __future__ import annotations
import io
import json
import time
import zipfile
import pandas as pd
import requests
from bs4 import BeautifulSoup
from src.download import RAW, DATA, CACHE, RESULTS, MAX_DATE, fetch, sha, dump

SERIES = ["STLFSI", "STLFSI2", "STLFSI3", "STLFSI4", "NFCI"]
BASE = "https://alfred.stlouisfed.org/series/downloaddata?seid="
DEST = RAW / "alfred"
START = "2009-01-02"
END = dict(zip(SERIES, ["2020-03-13", "2022-01-07", "2022-10-28", "2026-12-11", "2026-12-11"]))


def dates_for(series):
    page = fetch(BASE + series, DEST / (series + ".html"))
    dom = BeautifulSoup(page.read_bytes(), "lxml")
    return [
        x["value"] for x in dom.select("#form_selected_vintage_dates option") if x["value"] <= MAX_DATE
    ]


def matrix(series, dates, part=""):
    DEST.mkdir(parents=True, exist_ok=True)
    csv = DEST / (series + part + ".csv")
    if series == "NFCI" and not part:
        # Smaller bulk exports avoid timeouts on a wide vintage matrix.
        paths = [matrix(series, dates[i : i + 112], f"_{i:03}") for i in range(0, len(dates), 112)]
        csv = DEST / "NFCI_combined.csv"
        frames = [pd.read_csv(p, dtype=str, keep_default_na=False, index_col=0) for p in paths]
        pd.concat(frames, axis=1).sort_index().to_csv(csv, lineterminator="\n")
        return csv
    if not csv.exists():
        data = {
            "form[units]": "lin",
            "form[obs_start_date]": START,
            "form[obs_end_date]": END[series],
            "form[selected_vintage_dates][]": dates,
            "form[entered_vintage_dates]": "",
            "form[file_type]": "2",
            "form[file_format]": "csv",
            "form[download_data]": "",
        }
        # Read-only public data export. No local texts, credentials or model outputs go into this request.
        for trial in range(4):
            try:
                r = requests.post(BASE + series, data=data, timeout=(20, 120))
                r.raise_for_status()
                with zipfile.ZipFile(io.BytesIO(r.content)) as z:
                    files = [v for v in z.namelist() if v.endswith(".csv")]
                    assert len(files) == 1
                    content = z.read(files[0])
                    print(series, len(content), content[:80], flush=True)
                    csv.write_bytes(content)
                    print("export", csv.name, flush=True)
                break
            except (requests.RequestException, zipfile.BadZipFile):
                if trial == 3:
                    raise
                time.sleep(2 ** (trial + 1))
    return csv


def last_observations(series, path, dates):
    frame = pd.read_csv(path, index_col=0, na_values=[".", "NA", ""])
    frame.index = pd.to_datetime(frame.index)
    assert len(frame.columns) == len(dates), (series, len(frame.columns), len(dates))
    result = []
    for col, date in zip(frame.columns, dates):
        assert date.replace("-", "") in col, (date, col)
        obs = frame[col].dropna()
        if obs.empty:
            continue
        key = obs.index[-1]
        age = (pd.Timestamp(date) - key).days
        assert 0 <= age <= 35, (date, key, age)
        result.append(
            dict(
                series=series,
                version=SERIES.index(series) + 1,
                available=date,
                period_end=key.date().isoformat(),
                value=float(obs.iloc[-1]),
            )
        )
    return result


def main():
    lock = DATA / "alfred_sources.json"
    locked = json.loads(lock.read_text()) if lock.exists() else {}
    manifest = {}
    all_obs = []
    for series in SERIES:
        dates = locked.get(series, {}).get("vintages") or dates_for(series)
        path = matrix(series, dates)
        table = last_observations(series, path, dates)
        all_obs.extend(table)
        manifest[series] = dict(
            url=BASE + series,
            sha256=sha(path),
            obs_start=START,
            obs_end=END[series],
            n=len(table),
            license="FRED/ALFRED terms, source attribution, no raw redistribution",
            vintages=dates,
        )
        print(series, len(table), table[0], table[-1])
        if series in locked:
            assert sha(path) == locked[series]["sha256"], f"{series} source differs from lock"
    full = pd.DataFrame(all_obs).sort_values(["available", "version"])
    full["family"] = full.series.where(full.series == "NFCI", "STLFSI")
    full = full.drop_duplicates(["available", "family"], keep="last")
    full.to_csv(CACHE / "stress_vintages.csv", index=False, lineterminator="\n")
    if not lock.exists():
        dump(lock, manifest)
    dump(
        RESULTS / "vintage_audit.json",
        dict(
            rows=len(full),
            sha256=sha(CACHE / "stress_vintages.csv"),
            by_version=full.groupby("series").size().to_dict(),
            age_days=(pd.to_datetime(full.available) - pd.to_datetime(full.period_end))
            .dt.days.describe()
            .to_dict(),
        ),
    )


if __name__ == "__main__":
    main()
