"""Tables for L1--L4, controlled interventions, calibration and referrals."""

from __future__ import annotations
import json
import numpy as np
import pandas as pd
from scipy.special import softmax
from src.download import RESULTS, SEEDS, dump
from src.metrics import (
    metrics,
    rank_metrics,
    entropy,
    margin,
    interval_test,
    risk_curve,
    reliability,
    thresholds,
    route,
)
from src.predict import index, fold, full_prediction, OUT, TABLES, REPLAY
from src.prepare import read_pairs
from src.inference import adjustment, B
from src.pairs import FRAMES
from src.arbitration import compare_arbiters

LEVELS = ["l2", "probe_bge", "probe_residual", "probe_combined", "probe_roberta", "ce", "kd"]
DOMAINS = ["fpb", "twitter", "pairs"]
NAMES = {
    "l1": "L1 strict JSON",
    "l1_fence": "L1 unwrap",
    "l2": "L2 option",
    "probe_bge": "BGE",
    "probe_residual": "Tangent",
    "probe_combined": "BGE + tangent",
    "probe_roberta": "Frozen RoBERTa",
    "ce": "Gold",
    "ce_ens": "Gold ×5",
    "kd": "Distilled",
    "kd_ens": "Distilled ×5",
}


def write_table(title, rows):
    df = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    df.to_csv(TABLES / (title + ".csv"), index=False, lineterminator="\n")
    return df


def geometry(h, model):
    """Orthogonal two-way decomposition on the balanced topic x frame x edit grid."""
    h = h.astype(float)
    h /= np.maximum(np.linalg.norm(h, axis=1, keepdims=True), 1e-12)
    g = h.reshape(-1, len(FRAMES), 2, h.shape[-1])
    pair = g.mean(axis=2, keepdims=True)
    grand = pair.mean(axis=(0, 1), keepdims=True)
    topic = pair.mean(axis=1, keepdims=True) - grand
    frame = pair.mean(axis=0, keepdims=True) - grand
    parts = [topic, frame, pair - grand - topic - frame, g - pair]

    def energy(x):
        return np.mean(np.sum(x**2, axis=-1))

    total = energy(g - grand)
    shares = [energy(z) / total for z in parts]
    assert abs(sum(shares) - 1) < 1e-8
    cos = np.sum(g[:, :, 0] * g[:, :, 1], axis=-1)
    return dict(
        model=model,
        mean_pair_cos=cos.mean(),
        p10=np.quantile(cos, 0.1),
        median=np.median(cos),
        p90=np.quantile(cos, 0.9),
        topic=shares[0],
        frame=shares[1],
        interaction=shares[2],
        edit=shares[3],
        centered_energy=total,
    )


def pair_scores(name, pred, info):
    ys = pred.reshape(-1, 2)
    correct = (ys[:, 0] == 2) & (ys[:, 1] == 0)
    equal = (ys[:, 0] == ys[:, 1]) & (ys[:, 0] >= 0)
    up = info.up_good.values
    draws = np.random.default_rng(3721).integers(
        0, info.topic.nunique(), size=(B, info.topic.nunique())
    )
    boot = correct.reshape(-1, len(FRAMES)).mean(1)[draws].mean(1)
    intervals = np.quantile(boot, [0.025, 0.975])
    return dict(
        model=name,
        both=correct.mean(),
        same=equal.mean(),
        inverted=((ys[:, 0] == 0) & (ys[:, 1] == 2)).mean(),
        up_good=correct[up].mean(),
        up_bad=correct[~up].mean(),
        lo=intervals[0],
        hi=intervals[1],
        positive_correct=(ys[:, 0] == 2).mean(),
        negative_correct=(ys[:, 1] == 0).mean(),
    ), correct


def referrals_and_tests(frame, outputs):
    y = frame.y.to_numpy()
    group = frame.group.to_numpy()
    ids = frame.id.to_numpy()
    methods = ["kd", "kd_ens", "ce", "probe_bge", "l2"]
    pred = {k: outputs[k]["p"][ids].argmax(1) for k in methods}
    scores = {k: margin(outputs[k]["p"][ids]) for k in methods}
    raw = outputs["kd"]["unscaled"][ids]
    scores.update(kd_raw=margin(raw), kd_entropy=-entropy(outputs["kd"]["p"][ids]))
    pred.update(kd_raw=pred["kd"], kd_entropy=pred["kd"])
    order = {k: np.argsort(-s, kind="stable") for k, s in scores.items()}
    error = {k: (pred[k] != y).astype(float) for k in scores}
    tie = {}
    for k in order:
        sorted_score = scores[k][order[k]]
        starts = np.r_[0, np.flatnonzero(np.diff(sorted_score) != 0) + 1]
        tie[k] = (starts, np.diff(np.r_[starts, len(sorted_score)]))
    endpoints = dict(nonunanimous=(frame.tier.values < 3), weakest=(frame.tier.values == 0))

    def run(w):
        stats = {}
        for k in scores:
            rank = order[k]
            counts = w[rank]
            starts, lens = tie[k]
            err = error[k][rank]
            if len(starts) < len(rank):
                sizes = np.add.reduceat(counts, starts)
                missed = np.add.reduceat(err * counts, starts)
                err = np.repeat(missed / np.maximum(sizes, 1), lens)
            prefix = np.repeat(err, counts).cumsum()
            risk = prefix / np.arange(1, len(prefix) + 1)
            stats[k] = [risk.mean(), 1 - risk[int(np.ceil(0.8 * len(risk))) - 1]]
        differences = {}
        for k in ["ce", "probe_bge", "l2", "kd_raw", "kd_entropy", "kd_ens"]:
            differences["aurc_" + k] = stats[k][0] - stats["kd"][0]
            differences["acc80_" + k] = stats["kd"][1] - stats[k][1]
        gate = outputs["kd"]["gate"][ids]
        direct = gate == 0
        middle = gate == 1
        for name, flag in endpoints.items():
            a = np.average(flag[~direct], weights=w[~direct])
            b = np.average(flag[direct], weights=w[direct])
            differences["ratio_" + name] = a / b
            differences["gap_" + name] = a - b
        differences["gain_middle"] = np.average((error["kd"] - error["l2"])[middle], weights=w[middle])
        differences["gain_routed"] = np.average(
            ((error["kd"] - error["l2"]) * middle)[gate != 2], weights=w[gate != 2]
        )
        differences["select_vs_all"] = np.average(error["kd"], weights=w) - np.average(
            error["kd"][direct], weights=w[direct]
        )
        return differences

    point = run(np.ones(len(frame), int))
    rng = np.random.default_rng(451)
    _, groups = np.unique(group, return_inverse=True)
    m = groups.max() + 1
    trials = []
    for _ in range(B):
        w = np.bincount(rng.integers(0, m, size=m), minlength=m)[groups]
        trials.append(run(w))
    samples = pd.DataFrame(trials)
    tests = []
    for name, v in point.items():
        if name.startswith("ratio_"):
            p = interval_test(np.log(v), np.log(samples[name].values))
            for key in ["estimate", "lo", "hi"]:
                p[key] = np.exp(p[key])
        else:
            p = interval_test(v, samples[name].values)
        tests.append(dict(comparison=name, **p))
    return adjustment(pd.DataFrame(tests))


def cascade(rows, outputs):
    stats = []
    disagreement = []
    strat = []
    for domain in ["fpb", "twitter"]:
        loc = rows.domain == domain
        y = rows.y.to_numpy()[loc]
        l2 = outputs["l2"]["p"][loc].argmax(1)
        for name in ["ce", "ce_ens", "kd", "kd_ens"]:
            out = outputs[name]
            pred = out["p"][loc].argmax(1)
            g = out["gate"][loc]
            fast = g == 0
            mid = g == 1
            referral = ~fast
            auto = g != 2
            hybrid = np.where(mid, l2, pred)
            stats.append(
                dict(
                    model=name,
                    domain=domain,
                    n=len(y),
                    direct=fast.mean(),
                    direct_acc=(pred[fast] == y[fast]).mean(),
                    middle=mid.mean(),
                    middle_encoder=(pred[mid] == y[mid]).mean(),
                    middle_arbiter=(l2[mid] == y[mid]).mean(),
                    human=(g == 2).mean(),
                    human_band_encoder=(pred[~auto] == y[~auto]).mean(),
                    auto_coverage=auto.mean(),
                    auto_acc=(hybrid[auto] == y[auto]).mean(),
                    same_set_encoder=(pred[auto] == y[auto]).mean(),
                    referral_error=(pred[referral] != y[referral]).mean(),
                    captured_errors=((pred != y) & referral).sum() / (pred != y).sum(),
                )
            )
            if domain == "fpb":
                tier = rows.tier.values[loc]
                for label, flag in [("nonunanimous", tier < 3), ("weakest", tier == 0)]:
                    disagreement.append(
                        dict(
                            model=name,
                            endpoint=label,
                            direct_n=fast.sum(),
                            refer_n=referral.sum(),
                            direct_cases=flag[fast].sum(),
                            refer_cases=flag[referral].sum(),
                            direct=flag[fast].mean(),
                            refer=flag[referral].mean(),
                            ratio=flag[referral].mean() / flag[fast].mean(),
                            capture=referral[flag].mean(),
                        )
                    )
                for col, v in [("tier", tier), ("gold", y)]:
                    for level in sorted(set(v)):
                        w = v == level
                        strat.append(
                            dict(
                                model=name,
                                variable=col,
                                level=level,
                                n=w.sum(),
                                reject=referral[w].mean(),
                                accuracy=(pred[w] == y[w]).mean(),
                                direct_acc=(pred[w & fast] == y[w & fast]).mean(),
                            )
                        )
    write_table("disagreement", disagreement)
    write_table("subgroups", strat)
    return write_table("cascade", stats)


def timings_table(rows, outputs):
    timing = {}
    ids = None
    for k in ["l2", "kd"]:
        sample = np.load(OUT / f"latency_{k}.npz")
        if ids is None:
            ids = sample["idx"]
        assert np.array_equal(ids, sample["idx"])
        timing[k] = sample["ms"]
    tab = pd.DataFrame(dict(id=ids, encoder_ms=timing["kd"], arbiter_ms=timing["l2"]))
    tab["band"] = outputs["kd"]["gate"][ids]
    tab["component_ms"] = tab.encoder_ms + tab.arbiter_ms * (tab.band == 1)
    write_table("latency", tab)
    t = tab[["encoder_ms", "arbiter_ms", "component_ms"]].agg(["mean", "median"]).to_dict()
    for col in t:
        t[col]["p95"] = float(tab[col].quantile(0.95))
    t["n"] = len(tab)
    t["fraction_middle"] = (tab.band == 1).mean()
    t["estimated_time_saving"] = 1 - tab.component_ms.mean() / tab.arbiter_ms.mean()
    rng = np.random.default_rng(123)
    boot = rng.integers(0, len(tab), size=(B, len(tab)))
    ratios = 1 - tab.component_ms.values[boot].mean(1) / tab.arbiter_ms.values[boot].mean(1)
    t["ci95"] = np.quantile(ratios, [0.025, 0.975]).tolist()
    dump(RESULTS / "latency.json", t)


def transfer_tables(rows, outputs):
    result = []
    for name in ["ce", "ce_ens", "kd", "kd_ens"]:
        out = outputs[name]
        for dom in ["fpb", "twitter", "fed", "paragraph"]:
            mask = rows.domain.eq(dom)
            for tag, m in [("all", mask), ("15_to_30_words", mask & rows.words.between(15, 30))]:
                p = out["p"][m]
                g = out["gate"][m]
                result.append(
                    dict(
                        model=name,
                        domain=dom,
                        subset=tag,
                        n=len(g),
                        words=rows.words[m].mean(),
                        rejection=(g != 0).mean(),
                        human=(g == 2).mean(),
                        margin=margin(p).mean(),
                        entropy=entropy(p).mean(),
                        neutral=(p.argmax(1) == 1).mean(),
                    )
                )
    return write_table("transfer", result)


def training_and_seeds(rows, split):
    scores = []
    costs = []
    robustness = []
    for model in ["ce", "kd"]:
        for f in range(5):
            q = fold(model, f, rows, split)
            for seed in SEEDS:
                rec = json.loads((OUT / f"{model}_f{f}_s{seed}.json").read_text())
                if "original_sha256" in rec:
                    rec["sha256"] = rec.pop("original_sha256")
                costs.append({k: v for k, v in rec.items() if k not in ["signature", "training_loss"]})
            for j, seed in enumerate(SEEDS + [-1]):
                p = q.scaled.mean(0) if seed == -1 else q.scaled[j]
                th = thresholds(p[q.cal])
                scores.append(
                    dict(model=model, fold=f, seed=seed, **metrics(rows.y.values[q.test], p[q.test]))
                )
                for dom in ["twitter", "fed", "paragraph"]:
                    ids = np.flatnonzero(rows.domain == dom)
                    g = route(p[ids], th)
                    robustness.append(
                        dict(
                            model=model,
                            fold=f,
                            seed=seed,
                            domain=dom,
                            n=len(ids),
                            rejection=(g != 0).mean(),
                            human=(g == 2).mean(),
                            entropy=entropy(p[ids]).mean(),
                        )
                    )
    write_table("folds", scores)
    write_table("training", costs)
    write_table("transfer_folds", robustness)


def main():
    rows, split = index()
    outputs = {}
    calibration = []
    for model in LEVELS:
        p, rec = full_prediction(model, rows, split)
        calibration.extend(rec)
        for key, data in p.items():
            outputs[model + ("_ens" if key == "ensemble" else "")] = data
    write_table("calibration_fits", calibration)
    info = pd.DataFrame(read_pairs())
    all_scores = []
    pair_table = []
    diagnostics = []
    prompt_rows = []
    rc = []
    rel = []
    l1 = np.load(OUT / "l1.npz")
    l2 = np.load(OUT / "l2.npz")
    assert np.array_equal(l1["idx"], l2["idx"])
    pair_success = {}
    per_pair = info[["pair_id", "frame", "up_good"]].copy()
    probability = {}
    for domain in DOMAINS:
        ix = np.flatnonzero(rows.domain == domain)
        y = rows.y.to_numpy()[ix]
        for label, prefix in [("l1", ""), ("l1_fence", "wrapped_")]:
            pred = l1[prefix + "labels"][:, ix]
            cf = l1[prefix + "confidence"][:, ix]
            for v in range(len(pred)):
                valid = pred[v] >= 0
                m = rank_metrics(y, pred[v], cf[v], cf[v], valid)
                prompt_rows.append(
                    dict(model=label, domain=domain, variant=v, change=(pred[v] != pred[0]).mean(), **m)
                )
                if v == 0:
                    all_scores.append(dict(model=label, domain=domain, **m))
            if domain == "pairs":
                stat, pair_success[label] = pair_scores(label, pred[0], info)
                pair_table.append(stat)
        for v, z in enumerate(l2["logits"][:, ix]):
            p = softmax(z.astype(float), axis=-1)
            prompt_rows.append(
                dict(
                    model="l2",
                    domain=domain,
                    variant=v,
                    change=(p.argmax(1) != l2["logits"][0, ix].argmax(1)).mean(),
                    **metrics(y, p),
                )
            )
        for name, obj in outputs.items():
            p = obj["p"][ix]
            raw = obj["unscaled"][ix]
            m = metrics(y, p)
            b = metrics(y, raw)
            all_scores.append(
                dict(
                    model=name,
                    domain=domain,
                    **m,
                    ece_raw=b["ece"],
                    nll_raw=b["nll"],
                    aurc_raw=b["aurc"],
                    acc80_raw=b["acc80"],
                )
            )
            if domain == "pairs":
                stat, pair_success[name] = pair_scores(name, p.argmax(1), info)
                pair_table.append(stat)
            if domain in ("fpb", "twitter"):
                probability[domain + "_" + name] = p
                probability[domain + "_" + name + "_gate"] = obj["gate"][ix]
            if domain == "fpb":
                for transform, a in [("scaled", p), ("raw", raw)]:
                    ok = a.argmax(1) == y
                    cov, risk = risk_curve(ok, margin(a))
                    rc.append(
                        pd.DataFrame(dict(model=name, transform=transform, coverage=cov, risk=risk))
                    )
                    n, acc, conf = reliability(ok, a.max(1))
                    rel.append(
                        pd.DataFrame(
                            dict(
                                model=name,
                                transform=transform,
                                bin=range(len(n)),
                                count=n,
                                accuracy=acc,
                                confidence=conf,
                            )
                        )
                    )
    for name, hit in pair_success.items():
        per_pair[name] = hit.astype(int)
    rng = np.random.default_rng(751)
    draw = rng.integers(0, info.topic.nunique(), size=(B, info.topic.nunique()))
    changes = []
    for comparator in [
        "l1",
        "l1_fence",
        "l2",
        "probe_bge",
        "probe_residual",
        "probe_combined",
        "probe_roberta",
        "ce",
        "kd_ens",
    ]:
        delta = (
            (pair_success["kd"].astype(float) - pair_success[comparator])
            .reshape(-1, len(FRAMES))
            .mean(1)
        )
        changes.append(
            dict(
                comparison="kd_minus_" + comparator, **interval_test(delta.mean(), delta[draw].mean(1))
            )
        )
    write_table("pair_tests", adjustment(pd.DataFrame(changes)))
    if not REPLAY:
        for key in [
            "probe_bge",
            "probe_combined",
            "probe_residual",
            "probe_roberta",
            "ce_f0_s17",
            "kd_f0_s17",
        ]:
            diagnostics.append(geometry(np.load(OUT / f"{key}.npz")["hidden"], key))
        write_table("geometry", diagnostics)
    write_table("pair_correct", per_pair)
    write_table("pairs", pair_table)
    write_table("prompts", prompt_rows)
    write_table("metrics", all_scores)
    write_table("reliability", pd.concat(rel, ignore_index=True))
    pd.concat(rc, ignore_index=True).to_csv(
        TABLES / "risk_curves.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
        float_format="%.12g",
    )
    np.savez_compressed(RESULTS / "probabilities.npz", **probability)
    training_and_seeds(rows, split)
    transfer_tables(rows, outputs)
    timings_table(rows, outputs)
    cascade(rows, outputs)
    write_table("arbiters", compare_arbiters(rows, outputs, l2))
    write_table("paired_tests", referrals_and_tests(rows.loc[rows.domain == "fpb"], outputs))
    print(
        pd.DataFrame(all_scores)
        .query("domain=='fpb'")[["model", "accuracy", "macro_f1", "ece", "aurc", "acc80"]]
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
