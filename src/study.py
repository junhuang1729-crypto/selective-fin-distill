"""Direct tests of crisis association, decomposition, chronology and forecast value."""

from __future__ import annotations
import time
import numpy as np
import pandas as pd
from src.download import CACHE, RESULTS, dump, SEEDS
from src.predict import index, documents, REPLAY
from src.benchmark import write_table
from src.markets import prices, vintages, events, CORE, EXPOSURES, WINDOWS
from src.inference import (
    increment,
    precision_audit,
    stripped,
    lead_lag,
    quarters,
    sensitivity,
    partial_rows,
    controls_for,
    TARGETS,
    residual_correlations,
    adjustment,
    B,
)
from src.forecast import prefix_audit, daily, event_forecasts
from src.metrics import blocks, interval_test
from src.novelty import multiscale, get_documents, prior_documents
from src.diagnostics import diagnose
from src.channels import audit_channels
from src.coverage import policy_sweep


def variation(panels):
    rows = []
    for (kind, f), panel in panels.items():
        alternatives = (
            EXPOSURES
            + [
                "reject_mix",
                "reject_seedavg",
                "reject10",
                "reject30",
                "within_raw",
                "mi_raw",
                "within_common",
                "mi_common",
                "variance",
                "entropy_single",
                "human",
                "gap",
            ]
            + [f"r_s{s}" for s in SEEDS]
        )
        for target in TARGETS:
            ctrl = controls_for(target)
            d = panel.dropna(subset=ctrl + [target] + alternatives)
            vals = residual_correlations(d, alternatives, target, ctrl)[0, :-1, -1]
            for k, r in zip(alternatives, vals):
                rows.append(dict(kind=kind, fold=f, signal=k, target=target, n=len(d), r=r))
    return pd.DataFrame(rows)


def composition(panel, sents):
    # Reweighting by sentence origin is descriptive and has no market labels.
    repeated = (
        sents.groupby("reused")
        .agg(
            n=("date", "size"),
            R=("rejection", "mean"),
            H=("total", "mean"),
            A=("within", "mean"),
            I=("mi", "mean"),
        )
        .reset_index()
    )
    write_table("repeat_sentences", repeated)
    rows = []
    for period in [x[0] for x in WINDOWS] + ["Other"]:
        d = panel.loc[panel.episode == period]
        metrics = [
            "vix",
            "rejection",
            "total",
            "within",
            "mi",
            "sentiment",
            "dispersion",
            "novelty",
            "reused",
            "words",
        ]
        rows.append(dict(period=period, n=len(d), **d[metrics].mean().to_dict()))
    write_table("episodes", rows)
    fields = [
        "rejection",
        "total",
        "within",
        "mi",
        "sentiment",
        "dispersion",
        "lm_mean",
        "lm_var",
        "lm_uncertain",
        "novelty",
        "tfidf",
        "log_words",
        "log_sentences",
        "log_vix",
        "log_rv",
        "trend",
        "reused",
    ]
    write_table("correlations", panel[fields].corr().rename_axis("signal").reset_index())
    # Which fraction of each uncertainty signal is already spanned by the nuisance variables?
    measures = []
    for key in EXPOSURES:
        y = panel[key].values
        settings = [
            ("length", CORE[:2]),
            ("length_tone", CORE[:6]),
            ("add_novelty", CORE[:8]),
            ("full", CORE),
        ]
        for label, features in settings:
            z = np.column_stack([np.ones(len(y)), panel[features].values])
            e = y - z @ np.linalg.lstsq(z, y, rcond=None)[0]
            measures.append(
                dict(signal=key, stage=label, r2=1 - e.var() / y.var(), residual_sd=e.std(), sd=y.std())
            )
    write_table("signal_projection", measures)


def mechanism_controls(panel):
    """Check whether input novelty or sentiment beats the same controls on its own."""
    families = {
        "tone": ("sentiment", "dispersion", "lm_mean", "lm_var"),
        "novelty": ("novelty", "tfidf"),
        "word_uncertainty": ("lm_uncertain",),
    }
    out = []
    for target in TARGETS:
        for label, signals in families.items():
            for key in signals:
                features = [k for k in CORE if k != key]
                record = partial_rows(panel, target, [key], controls_for(target, features))[0]
                out.append(dict(**record, benchmark=label))
    return adjustment(pd.DataFrame(out))


def univariate_change(panel):
    # Explicit paired comparisons of pre- vs post-control associations, using identical draws.
    records = []
    for y in TARGETS:
        c = controls_for(y)
        sample = panel.dropna(subset=c + [y] + EXPOSURES).reset_index(drop=True)
        draws = blocks(len(sample), 8, B, 294)
        before = [x for x in c if x not in ["novelty", "tfidf"]]
        r0 = residual_correlations(sample, EXPOSURES, y, before, draws)[:, :-1, -1]
        r1 = residual_correlations(sample, EXPOSURES, y, c, draws)[:, :-1, -1]
        for j, k in enumerate(EXPOSURES):
            gap = r1[:, j] - r0[:, j]
            records.append(
                dict(
                    target=y,
                    signal=k,
                    before=r0[0, j],
                    after=r1[0, j],
                    **interval_test(gap[0], gap[1:]),
                )
            )
    return adjustment(pd.DataFrame(records))


def novelty_checks():
    prior = prior_documents()
    docs = get_documents()
    saved = pd.read_csv(RESULTS / "novelty.csv", parse_dates=["date"])
    cols = [
        "novelty",
        "tfidf",
        "unseen",
        "nearest",
        "novelty_short",
        "tfidf_short",
        "novelty_expanding",
        "tfidf_expanding",
    ]
    full = multiscale(docs, prior)
    assert np.allclose(full[cols], saved[cols], atol=1e-12, rtol=0)
    for end in ["2009-09-02", "2020-04-30", "2025-05-07"]:
        sub = {d: v for d, v in docs.items() if d <= pd.Timestamp(end)}
        a = multiscale(sub, prior)
        b = full.iloc[: len(sub)]
        pd.testing.assert_frame_equal(a, b, check_exact=True)
        assert np.allclose(a[cols], saved[cols].iloc[: len(a)], atol=1e-12, rtol=0)
        yield dict(cutoff=end, n=len(sub), max_difference=float((a[cols] - b[cols]).abs().max().max()))


def grid_average(panels):
    """Sensitivity only. Do not treat overlapping training splits as independent samples."""
    records = []
    for kind in ["ce", "kd"]:
        panel = panels[kind, 0].copy()
        assignments = [panels[kind, f] for f in range(5)]
        for name in ["sentiment", "dispersion", "within", "mi", "total", "rejection", "between"]:
            source = "reject_seedavg" if name == "rejection" else name
            panel[name] = np.mean([df[source].values for df in assignments], axis=0)
        for target in TARGETS:
            rows = partial_rows(panel, target, EXPOSURES, controls_for(target))
            records.extend(dict(kind=kind, **row) for row in rows)
    return adjustment(pd.DataFrame(records))


def main():
    start = time.perf_counter()
    rows, split = index()
    mkt, stress = prices(), vintages()
    panels = {}
    for kind in ["kd", "ce"]:
        for f in range(5):
            doc, sen = documents(kind, f, rows, split)
            panels[kind, f] = events(mkt, stress, doc)
            if kind == "kd" and f == 0:
                docs, sents = doc, sen
    panel = panels["kd", 0]
    diagnose(panel, sents, mkt)
    audit_channels(panel, rows, split)
    write_table("coverage_sweep", policy_sweep(panel, rows, split))
    write_table("statement_signals", docs)
    # Only derived document features are for sharing. Keep local licensed series and per-day targets out of releases.
    panel.to_csv(CACHE / "statement_market.csv", index=False)
    write_table(
        "asof_dates",
        panel[
            [
                "date",
                "previous_close",
                "anchor",
                "first",
                "maturity5",
                "maturity20",
                "STLFSI_period",
                "STLFSI_available",
                "STLFSI_version",
                "NFCI_period",
                "NFCI_available",
                "reference_end",
            ]
        ],
    )
    composition(panel, sents)
    write_table("variations", variation(panels))
    write_table("grid_average", grid_average(panels))
    write_table("influence", sensitivity(panel))
    q, kw = quarters(panel)
    q.to_csv(CACHE / "quarters.csv")
    write_table("quarter_states", q[["state"]].rename_axis("quarter").reset_index())
    write_table("quarters", kw)
    write_table("ce_quarters", quarters(panels["ce", 0])[1])
    write_table("ce_increment", increment(panels["ce", 0]))
    core = increment(panel)
    write_table("increment", core)
    write_table("precision", precision_audit(panel))
    print(
        core.query("family=='individual'")[
            ["target", "signal", "n", "estimate", "lo", "hi", "p", "p_holm"]
        ]
        .round(4)
        .to_string(index=False),
        flush=True,
    )
    write_table(
        "block_sensitivity",
        pd.concat([increment(panel, 4), core, increment(panel, 12)], ignore_index=True),
    )
    write_table("stages", stripped(panel))
    write_table("novelty_delta", univariate_change(panel))
    write_table("input_controls", mechanism_controls(panel))
    write_table("timing", lead_lag(panel))
    print("fitted conditional contrasts", round(time.perf_counter() - start, 1), flush=True)
    checks = prefix_audit(mkt, stress, docs)
    assert checks.filter(like="diff").to_numpy().max() == 0.0
    write_table("prefix", checks)
    if not REPLAY:
        write_table("novelty_prefix", list(novelty_checks()))
    event_result, event_pred = event_forecasts(panel)
    write_table("event_oos", event_result)
    event_pred.to_csv(CACHE / "event_predictions.csv", index=False)
    daily_result, daily_pred = daily(mkt, docs)
    write_table("daily_oos", daily_result)
    daily_pred.to_csv(CACHE / "daily_predictions.csv", index=False)
    summary = dict(
        releases=len(panel),
        sentences=len(sents),
        seeds=SEEDS,
        bootstrap_draws=B,
        n_episodes=int((panel.crisis == 1).sum()),
        quarters=len(q),
        max_entropy_difference=float((panel.total - panel.within - panel.mi).abs().max()),
        time_seconds=time.perf_counter() - start,
    )
    dump((CACHE if REPLAY else RESULTS) / "study.json", summary)
    print(summary, flush=True)


if __name__ == "__main__":
    main()
