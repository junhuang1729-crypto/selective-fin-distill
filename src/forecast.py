"""Expanding-origin forecasts. Each fit first drops all unmatured training labels."""

from __future__ import annotations
import numpy as np
import pandas as pd
from src.metrics import blocks, paired_loss_improvement
from src.markets import CORE, EXPOSURES, daily_features, targets, events
from src.inference import B, adjustment, controls_for

PRICE = ["log_vix", "ret1", "ret5", "ret20", "ret63", "log_rv5", "log_rv20", "log_rv63", "dd20", "age"]
TEXT = [
    "log_words",
    "log_sentences",
    "sentiment",
    "dispersion",
    "lm_mean",
    "lm_var",
    "novelty",
    "tfidf",
]
ABLATIONS = {
    "R": ["rejection"],
    "H": ["total"],
    "A": ["within"],
    "I": ["mi"],
    "A+I": ["within", "mi"],
    "R+A+I": ["rejection", "within", "mi"],
}


def ridge(train_x, train_y, test_x, penalty=0.05):
    """Minimize mean squared error plus 0.05 times squared standardized slopes."""
    mu = train_x.mean(axis=0)
    std = train_x.std(axis=0)
    std = np.where(std < 1e-10, 1, std)
    z = (train_x - mu) / std
    target = train_y - train_y.mean()
    weights = np.linalg.solve(z.T @ z / len(z) + penalty * np.eye(z.shape[1]), z.T @ target / len(z))
    # Fix reduction order within each row, independently of the size of the test suffix.
    scores = np.ascontiguousarray((test_x - mu) / std) * weights[None, :]
    return train_y.mean() + scores.sum(axis=1)


def expanding(df, fields, start_year, min_fit=30, positive=False):
    """df contains origin, feature columns, maturity and outcome. Origins are sorted."""
    results = []
    eligible = df[["origin"] + fields].notna().all(axis=1)
    observed = df.outcome.notna() & df.maturity.notna()
    for year in range(start_year, int(df.origin.dt.year.max()) + 1):
        use = (df.origin.dt.year == year) & eligible
        if not use.any():
            continue
        first = df.loc[use, "origin"].min()
        fit = eligible & observed & (df.maturity < first) & (df.origin < first)
        if fit.sum() < min_fit:
            continue
        x = df.loc[fit, fields].to_numpy(dtype=float)
        y = df.loc[fit, "outcome"].to_numpy(dtype=float)
        z = df.loc[use, fields].to_numpy(dtype=float)
        pred = ridge(x, y, z)
        results.append(
            pd.DataFrame(
                dict(
                    origin=df.loc[use, "origin"],
                    maturity=df.loc[use, "maturity"],
                    outcome=df.loc[use, "outcome"],
                    estimate=np.maximum(0, pred) if positive else pred,
                    n_train=int(fit.sum()),
                    last_train_maturity=df.loc[fit, "maturity"].max(),
                )
            )
        )
    if not results:
        return pd.DataFrame()
    out = pd.concat(results).sort_values("origin").reset_index(drop=True)
    assert (out.last_train_maturity < out.origin).all()
    return out


def predict_set(data, base, extra, start_year, positive=False):
    full = expanding(data, base, start_year, positive=positive).rename(columns={"estimate": "base"})
    for name, features in extra.items():
        addon = expanding(data, base + features, start_year, positive=positive)
        pd.testing.assert_series_equal(addon.origin, full.origin)
        full[name] = addon.estimate
    return full


def compare(predictions, names, block, seed):
    subset = predictions.dropna(subset=["outcome"])
    draws = blocks(len(subset), block, B, seed)
    base = ((subset.base - subset.outcome) ** 2).to_numpy()
    output = []
    # Slice resamples rather than materializing a large multidimensional loss tensor.
    for name in names:
        alt = ((subset[name] - subset.outcome) ** 2).to_numpy()
        stats = paired_loss_improvement(base, alt, draws)
        output.append(
            dict(
                added=name,
                n=len(subset),
                block=block,
                start=subset.origin.min(),
                end=subset.origin.max(),
                **stats,
            )
        )
    return output


def daily(mkt, docs):
    features = daily_features(mkt, docs)
    assert features.index.is_monotonic_increasing
    records = []
    full = []
    for h in [5, 20]:
        aim = targets(mkt, h)
        for outcome in ["rv", "dd"]:
            data = features.assign(
                origin=features.index, outcome=aim[outcome], maturity=aim.maturity
            ).reset_index(drop=True)
            for label, base, adds in [
                (
                    "prices",
                    PRICE,
                    {"S": ["sentiment"], "R": ["rejection"], "S+R": ["sentiment", "rejection"]},
                ),
                ("full", PRICE + TEXT, ABLATIONS),
            ]:
                predictions = predict_set(data, base, adds, 2015, positive=True)
                full.append(predictions.assign(horizon=h, target=outcome, baseline=label))
                for start in [2015, 2025]:
                    subset = predictions.loc[predictions.origin.dt.year >= start]
                    for item in compare(subset, adds, 63, 700 + h):
                        records.append(
                            dict(**item, baseline=label, period=start, horizon=h, target=outcome)
                        )
    final = adjustment(pd.DataFrame(records), ["baseline", "period"])
    return final, pd.concat(full, ignore_index=True)


def event_forecasts(panel):
    scores = []
    full = []
    for key in ["log_fwd20", "STLFSI_future", "NFCI_future"]:
        mat = "maturity20" if key == "log_fwd20" else key.split("_")[0] + "_maturity"
        data = panel.assign(origin=panel.date, maturity=panel[mat], outcome=panel[key])
        if key != "log_fwd20":
            # Mark unavailable labels, including version changes, as censored.
            data.loc[data.outcome.isna(), "maturity"] = pd.NaT
        base = controls_for(key)
        pred = predict_set(data, base, ABLATIONS, 2018)
        full.append(pred.assign(target=key))
        for row in compare(pred, ABLATIONS, 8, 253):
            scores.append(dict(**row, target=key))
    return adjustment(pd.DataFrame(scores)), pd.concat(full, ignore_index=True)


def prefix_audit(mkt, stress, docs):
    """Compare every overlapping feature and eligible prediction after cutting raw inputs."""
    all_f = daily_features(mkt, docs)
    all_evt = events(mkt, stress, docs)
    checks = []
    for at in ["2017-09-21", "2020-03-25", "2022-10-14", "2025-07-02", "2026-11-12"]:
        end = pd.Timestamp(at)
        m = mkt.loc[:end].copy()
        d = docs.loc[docs.date <= end].copy()
        s = stress.loc[stress.available <= end].copy()
        sub = daily_features(m, d)
        left = all_f.loc[sub.index]
        pd.testing.assert_frame_equal(left, sub, check_exact=True)
        daily_error = float(
            (left[PRICE + TEXT + EXPOSURES] - sub[PRICE + TEXT + EXPOSURES]).abs().max().max()
        )
        ev = events(m, s, d)
        fields = CORE + EXPOSURES + ["STLFSI", "NFCI", "vix"]
        pd.testing.assert_frame_equal(all_evt.loc[ev.index, fields], ev[fields], check_exact=True)
        event_error = float((all_evt.loc[ev.index, fields] - ev[fields]).abs().max().max())

        def pred(f, market):
            aim = targets(market, 20)
            data = f.assign(origin=f.index, outcome=aim.rv, maturity=aim.maturity)
            return expanding(data, PRICE + TEXT + EXPOSURES, 2015, positive=True)

        a = pred(all_f, mkt)
        b = pred(sub, m)
        z = a[a.origin <= end].reset_index(drop=True)
        pd.testing.assert_series_equal(z.origin, b.origin)
        pred_error = float(np.abs(z.estimate - b.estimate).max())
        checks.append(
            dict(
                cutoff=at,
                daily_rows=len(sub),
                events=len(ev),
                predictions=len(b),
                feature_max_diff=daily_error,
                event_max_diff=event_error,
                prediction_max_diff=pred_error,
            )
        )
    return pd.DataFrame(checks)
