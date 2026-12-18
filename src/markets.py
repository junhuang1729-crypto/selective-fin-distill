"""Timing and targets for local SPX, VIX and real-time ALFRED vintages."""

from __future__ import annotations
import json
import pandas as pd
import numpy as np
import exchange_calendars as xc
from src.download import RAW, DATA, CACHE, RESULTS, MAX_DATE, dump, sha

START = "2005-01-01"
WINDOWS = [
    ("GFC", "2007-12", "2009-06"),
    ("US_Europe_2011", "2011-08", "2011-10"),
    ("China_oil", "2015-08", "2016-02"),
    ("Q4_2018", "2018-10", "2018-12"),
    ("Pandemic", "2020-02", "2020-04"),
    ("Tightening", "2022-01", "2022-10"),
    ("Banks", "2023-03", "2023-05"),
    ("Tariffs", "2025-04", "2025-04"),
]
OFFSETS = (-42, -14, 14, 42)
CORE = [
    "log_words",
    "log_sentences",
    "sentiment",
    "dispersion",
    "lm_mean",
    "lm_var",
    "novelty",
    "tfidf",
    "log_vix",
    "log_rv",
    "trend",
]
EXPOSURES = ["rejection", "total", "within", "mi"]


def prices():
    sessions = xc.get_calendar("XNYS", start=START, end=MAX_DATE).sessions
    panel = pd.DataFrame(index=sessions)
    panel.index.name = "date"
    excluded = {}
    for sym, col in [("SPX", "SPX"), ("VIX", "CLOSE")]:
        d = pd.read_csv(RAW / f"{sym}_History.csv")
        d.index = pd.to_datetime(d.DATE, format="%m/%d/%Y")
        d = d.loc[(d.index >= START) & (d.index <= MAX_DATE)]
        other = d.index.difference(sessions)
        excluded[sym] = list(other.strftime("%Y-%m-%d"))
        assert d.index.is_unique
        panel[sym] = d[col].reindex(sessions)
    assert panel.notna().all().all() and (panel > 0).all().all()
    path = CACHE / "sessions.csv"
    panel.to_csv(path, lineterminator="\n", float_format="%.6f")
    record = dict(
        sessions=len(panel),
        excluded=excluded,
        first=str(sessions[0].date()),
        last=str(sessions[-1].date()),
        sha256=sha(path),
    )
    lock = DATA / "market_lock.json"
    if lock.exists():
        if json.loads(lock.read_text())["sha256"] != record["sha256"]:
            raise ValueError("In-window market history changed. Compare with the original fingerprint.")
    else:
        dump(lock, record)
    dump(RESULTS / "market_receipt.json", record)
    return panel


def vintages():
    return pd.read_csv(CACHE / "stress_vintages.csv", parse_dates=["available", "period_end"])


def asof_vintage(stress, family, cutoffs, max_date):
    """Strictly prior releases only. No carry past observation censoring."""
    right = stress.loc[
        stress.family.eq(family), ["available", "period_end", "value", "version"]
    ].sort_values("available")
    assert right.available.is_unique and right.period_end.le(right.available).all()
    q = pd.DataFrame({"cutoff": pd.to_datetime(list(cutoffs))})
    out = pd.merge_asof(
        q.sort_values("cutoff"),
        right,
        left_on="cutoff",
        right_on="available",
        direction="backward",
        allow_exact_matches=False,
        tolerance=pd.Timedelta(days=21),
    )
    out = out.set_index("cutoff").reindex(q.cutoff)
    assert (out.available.dropna() < out.available.dropna().index).all()
    out.loc[out.index > pd.Timestamp(max_date) + pd.Timedelta(days=1), :] = np.nan
    return out.reset_index(drop=True)


def price_history(mkt):
    r = np.log(mkt.SPX).diff()
    out = pd.DataFrame({"log_vix": np.log(mkt.VIX), "ret1": r}, index=mkt.index)
    for k in [5, 20, 63]:
        out[f"ret{k}"] = np.log(mkt.SPX / mkt.SPX.shift(k))
        out[f"log_rv{k}"] = np.log(np.sqrt(r.pow(2).rolling(k).mean() * 252))
    out["dd20"] = 1 - mkt.SPX / mkt.SPX.rolling(20).max()
    return out


def targets(mkt, h):
    """Indexed by FIRST return date. Include the last known close in the drawdown path."""
    if h < 1:
        raise ValueError("horizon must be positive")
    s = mkt.SPX.to_numpy()
    path = np.lib.stride_tricks.sliding_window_view(s, h + 1)
    rv = np.sqrt(np.mean(np.diff(np.log(path), axis=1) ** 2, axis=1) * 252)
    dd = (1 - path / np.maximum.accumulate(path, axis=1)).max(axis=1)
    start = mkt.index[1 : len(path) + 1]
    return pd.DataFrame(dict(rv=rv, dd=dd, maturity=mkt.index[h:]), index=start).reindex(mkt.index)


def daily_features(mkt, docs):
    """Features for first return t. Latest report must strictly precede the t-1 date."""
    hist = price_history(mkt).shift(1)
    hist.index.name = "first"
    hist["cutoff"] = hist.index.to_series().shift(1)
    left = hist.iloc[1:].reset_index()
    right = docs.sort_values("date").copy()
    merged = pd.merge_asof(
        left, right, left_on="cutoff", right_on="date", direction="backward", allow_exact_matches=False
    )
    assert ((merged.date < merged.cutoff) | merged.date.isna()).all()
    merged["age"] = np.log1p((merged.cutoff - merged.date).dt.days)
    return merged.set_index("first")


def historical_values(s, dates, max_date):
    dt = pd.DatetimeIndex(dates)
    ix = s.index.searchsorted(dt, side="left") - 1
    out = np.full(len(dt), np.nan)
    use = (ix >= 0) & (dt <= pd.Timestamp(max_date) + pd.Timedelta(days=1))
    out[use] = s.to_numpy()[ix[use]]
    return out


def events(mkt, stress, docs):
    """Event controls are pre-release. Calendar windows explicitly use outcomes after release."""
    doc = docs.sort_values("date").reset_index(drop=True).copy()
    d = doc.date
    positions = mkt.index.searchsorted(d, side="left") - 1
    assert np.all(positions >= 0)
    prev = mkt.index[positions]
    assert (prev < d).all()
    doc["previous_close"] = prev
    history = price_history(mkt)
    doc["log_vix"] = history.log_vix.reindex(prev).to_numpy()
    doc["log_rv"] = history.log_rv20.reindex(prev).to_numpy()
    doc["vix"] = mkt.VIX.reindex(prev).to_numpy()
    doc["trend"] = (d - pd.Timestamp("2006-01-01")).dt.days / 3652.5
    doc["episode"] = "Other"
    for name, a, b in WINDOWS:
        flag = d.dt.strftime("%Y-%m").between(a, b)
        assert doc.loc[flag, "episode"].eq("Other").all()
        doc.loc[flag, "episode"] = name
    doc["crisis"] = (doc.episode != "Other").astype(int)
    last = mkt.index[-1]
    for family in ["STLFSI", "NFCI"]:
        before = asof_vintage(stress, family, d, last)
        after = asof_vintage(stress, family, d + pd.Timedelta(days=28), last)
        doc[family] = before.value
        doc[family + "_available"] = before.available
        doc[family + "_period"] = before.period_end
        doc[family + "_version"] = before.version
        doc[family + "_future"] = after.value
        doc[family + "_future_version"] = after.version
        doc[family + "_maturity"] = d + pd.Timedelta(days=28)
        if family == "STLFSI":
            for version in [2, 3, 4]:
                doc[f"version{version}"] = (before.version == version).astype(float)
            # Changes across redefinitions have no common scale.
            doc.loc[before.version != after.version, family + "_future"] = np.nan
    for key in ["log_vix", "log_rv", "STLFSI", "NFCI"]:
        series = []
        versions = []
        for offset in OFFSETS:
            dt = d + pd.Timedelta(days=offset)
            if key in ("log_vix", "log_rv"):
                series.append(
                    historical_values(history["log_vix" if key == "log_vix" else "log_rv20"], dt, last)
                )
            else:
                snapshots = asof_vintage(stress, key, dt, last)
                series.append(snapshots.value.values)
                versions.append(snapshots.version.values)
        for i, tag in enumerate(["past", "center", "future"]):
            change = series[i + 1] - series[i]
            if versions:
                change[versions[i + 1] != versions[i]] = np.nan
            doc[f"d_{key}_{tag}"] = change
    # Wait for a full session after the release. First measured return begins at that close.
    cut = mkt.index.searchsorted(d, side="right")
    valid = cut + 1 < len(mkt)
    doc["anchor"] = pd.NaT
    doc["first"] = pd.NaT
    doc.loc[valid, "anchor"] = mkt.index[cut[valid]]
    doc.loc[valid, "first"] = mkt.index[cut[valid] + 1]
    for h in (5, 20):
        future = targets(mkt, h).reindex(doc["first"])
        doc[f"log_fwd{h}"] = np.log(future.rv.values)
        doc[f"dd_fwd{h}"] = future.dd.values
        doc[f"maturity{h}"] = future.maturity.values
    for key in EXPOSURES:
        if key in doc:
            doc["d_" + key] = doc[key].diff()
    return doc


if __name__ == "__main__":
    market = prices()
    st = vintages()
    dates = pd.read_csv(DATA / "fed_text.csv", parse_dates=["date"])[["date"]]
    panel = events(market, st, dates)
    print(panel[["log_vix", "log_rv", "STLFSI", "NFCI", "log_fwd20"]].describe())
    print(panel.episode.value_counts())
    print(panel[["date", "previous_close", "anchor", "first", "maturity20"]].tail())
    panel.to_csv(CACHE / "event_clock.csv", index=False)
