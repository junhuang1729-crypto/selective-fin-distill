"""Generate print-ready figures from released tables, without model or market downloads."""

from __future__ import annotations
import os
from src.download import ROOT, CACHE

os.environ.setdefault("MPLCONFIGDIR", str(CACHE / "mpl"))
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import matplotlib.dates as mdates
from matplotlib.ticker import PercentFormatter, MultipleLocator
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
from src.markets import WINDOWS
from src.predict import TABLES
from src.benchmark import NAMES

DEST = ROOT / "docs" / "figures"
DEST.mkdir(parents=True, exist_ok=True)
INK = "#142C42"
MUTED = "#4B6174"
GRID = "#D9E2EA"
TEAL = "#007D77"
GOLD = "#B75816"
BLUE = "#3468AC"
PLUM = "#8A4B82"
PALE = "#E8F3F2"
LIGHT = "#EFF4F9"
COL = {"rejection": TEAL, "total": INK, "within": BLUE, "mi": GOLD}
SHORT = {"rejection": "Referral", "total": "Total entropy", "within": "Mean entropy", "mi": "Seed MI"}
TARGETS = {
    "crisis": "Dated windows",
    "STLFSI": "STLFSI now",
    "NFCI": "NFCI now",
    "log_fwd20": "Forward RV, 20d",
    "STLFSI_future": "STLFSI +4wk",
    "NFCI_future": "NFCI +4wk",
}
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.4,
        "axes.labelsize": 9.5,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.titlecolor": INK,
        "axes.labelcolor": MUTED,
        "text.color": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.edgecolor": GRID,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.axisbelow": True,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "xtick.major.pad": 5,
        "ytick.major.pad": 5,
        "grid.linewidth": 0.7,
        "grid.color": GRID,
        "legend.frameon": False,
        "legend.fontsize": 8.5,
        "legend.handlelength": 1.5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
)


def table(name):
    return pd.read_csv(TABLES / f"{name}.csv")


def header(number, title, subtitle, size=(12, 5.45)):
    fig = plt.figure(figsize=size)
    fig.text(0.04, 0.945, f"{number:02d}", color=TEAL, fontsize=15, weight="bold", va="center")
    fig.text(0.086, 0.945, title, fontsize=15, weight="bold", va="center")
    fig.text(0.04, 0.88, subtitle, fontsize=9.7, color=MUTED, va="center")
    return fig


def save(fig, name, caption):
    fig.text(0.04, 0.038, caption, fontsize=8.5, color=MUTED, va="center")
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    bounds = fig.bbox
    for t in fig.findobj(mpl.text.Text):
        if t.get_visible() and t.get_text() and t.get_in_layout():
            box = t.get_window_extent(renderer)
            if (
                box.width
                and box.height
                and (
                    box.x0 < bounds.x0 - 1
                    or box.y0 < bounds.y0 - 1
                    or box.x1 > bounds.x1 + 1
                    or box.y1 > bounds.y1 + 1
                )
            ):
                if t in fig.texts:
                    raise ValueError(f"Caption out of bounds: {name}, {t.get_text()}")
    fig.savefig(
        DEST / (name + ".pdf"),
        dpi=300,
        metadata={"Creator": "Financial text benchmark", "CreationDate": None},
    )
    fig.savefig(DEST / (name + ".png"), dpi=300)
    plt.close(fig)
    print(name, flush=True)


def percent(ax, axis="y"):
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(PercentFormatter(1, decimals=0))


def panel(ax, title, grid="x"):
    ax.set_title(title, loc="left", pad=12)
    if grid:
        ax.grid(axis=grid)
    return ax


def framework():
    d = table("cascade").query("model=='kd' and domain=='fpb'").iloc[0]
    fig = header(
        1,
        "One encoder pass, three possible routes",
        "Training uses public labels and local teacher scores. Only the middle band calls the teacher at inference.",
        (12, 5.3),
    )
    ax = fig.add_axes([0.025, 0.10, 0.95, 0.72])
    ax.set(xlim=(0, 100), ylim=(0, 40))
    ax.axis("off")

    def box(x, y, w, h, title, sub, fc, edge, ft=10):
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle="round,pad=0.24,rounding_size=.8",
                linewidth=1,
                facecolor=fc,
                edgecolor=edge,
            )
        )
        ax.text(x + 1.35, y + h * 0.68, title, fontsize=ft, weight="bold", va="center")
        ax.text(x + 1.35, y + h * 0.29, sub, fontsize=8.8, va="center", color=MUTED)

    def arrow(a, b):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=11, lw=1.05, color=MUTED))

    box(2, 29, 25, 9, "PhraseBank training folds", "Gold labels + soft targets", LIGHT, GRID)
    box(2, 16, 25, 9, "Local Qwen2.5 teacher", "Cyclic A / B / C permutations", LIGHT, GRID)
    arrow((14.5, 25.2), (14.5, 28.8))
    box(32, 29, 25, 9, "RoBERTa-base student", "124.65M parameters · 4 epochs", PALE, TEAL)
    arrow((27.3, 33.5), (31.7, 33.5))
    box(32, 16, 25, 9, "Held-out calibration", "Temperature and two cutoffs", PALE, TEAL)
    arrow((44.5, 28.7), (44.5, 25.3))
    for label, sub, y, c in [
        (f"{d.direct:.1%}    Direct", f"Encoder accuracy {d.direct_acc:.1%}", 29, TEAL),
        (f"{d.middle:.1%}    Model review", f"Qwen accuracy {d.middle_arbiter:.1%}", 17, BLUE),
        (f"{d.human:.1%}    Human review", "Accuracy unobserved", 5, GOLD),
    ]:
        box(68, y, 30, 9, label, sub, "white", c)
        arrow((57.3, 20.5), (67.6, y + 4.5))
    box(
        2,
        1,
        55,
        9,
        "Frozen transfer to policy statements",
        "Release-level referral, seed disagreement and input novelty",
        LIGHT,
        GRID,
    )
    arrow((44.5, 15.7), (44.5, 10.4))
    save(
        fig,
        "01-cascade",
        "Shares use five out-of-fold test sets with margins fixed before testing. A referral is any case outside the direct band.",
    )


def polarity():
    tab = table("metrics").query("domain=='fpb'").set_index("model")
    pair = table("pairs").set_index("model")
    geom = table("geometry").set_index("model")
    keys = [
        "l1",
        "l1_fence",
        "l2",
        "probe_bge",
        "probe_residual",
        "probe_combined",
        "probe_roberta",
        "ce",
        "kd",
        "kd_ens",
    ]
    fig = header(
        2,
        "Direction depends on what moved",
        "A pair passes only if the model gets both signs right. Every direction frame appears with both profit-like and loss-like metrics.",
        (12, 5.9),
    )
    a = panel(fig.add_axes([0.16, 0.18, 0.36, 0.56]), "A   News and 320 controlled pairs")
    x = np.arange(len(keys))
    for j, k in enumerate(keys):
        a.plot([tab.at[k, "accuracy"], pair.at[k, "both"]], [j, j], color=GRID, lw=2)
    a.scatter(tab.loc[keys, "accuracy"], x, s=38, color=BLUE, label="News accuracy", zorder=3)
    a.scatter(
        pair.loc[keys, "both"], x, s=40, marker="D", color=TEAL, label="Both signs correct", zorder=4
    )
    a.set(
        yticks=x, yticklabels=[NAMES[k] for k in keys], xlim=(-0.02, 1.03), ylim=(len(keys) - 0.5, -0.5)
    )
    percent(a, "x")
    a.legend(loc="lower left", bbox_to_anchor=(-0.05, -0.23), ncol=2)
    b = panel(fig.add_axes([0.67, 0.19, 0.295, 0.55]), "B   Centered embedding energy")
    keys2 = ["probe_bge", "probe_roberta", "ce_f0_s17", "kd_f0_s17"]
    vals = geom.loc[keys2]
    start = np.zeros(len(vals))
    for k, c, label in [
        ("topic", BLUE, "Metric"),
        ("frame", "#A7BDD6", "Frame"),
        ("interaction", "#D7DEDF", "Interaction"),
        ("edit", GOLD, "Edit"),
    ]:
        b.barh(range(len(vals)), vals[k], left=start, color=c, label=label, height=0.5)
        start += vals[k].to_numpy()
    for j, v in enumerate(vals.edit):
        b.text(0.995, j + 0.41, f"Edit {v:.1%}", ha="right", va="center", color=GOLD, fontsize=8)
    b.set(
        yticks=np.arange(4),
        yticklabels=["BGE", "Frozen RoBERTa", "Gold", "Distilled"],
        xlim=(0, 1),
        ylim=(3.65, -0.48),
    )
    percent(b, "x")
    b.legend(loc="lower center", bbox_to_anchor=(0.43, -0.28), ncol=2, columnspacing=1.3)
    save(
        fig,
        "02-polarity",
        "Energy is the mean squared distance from the grand mean of unit CLS vectors. The edit component includes all interactions with the changed word.",
    )


def selective():
    rc = pd.read_csv(TABLES / "risk_curves.csv.gz")
    rel = table("reliability")
    rates = table("disagreement").query("model=='kd'").set_index("endpoint")
    fig = header(
        3,
        "Selective accuracy and annotator agreement",
        "Risk uses every coverage prefix. Reliability bins use top-label confidence. Agreement comes from nested human annotation subsets.",
    )
    a = panel(fig.add_axes([0.068, 0.235, 0.275, 0.50]), "A   Risk vs coverage", "y")
    for key, c, style in [
        ("l2", MUTED, ":"),
        ("probe_bge", BLUE, "--"),
        ("ce", GOLD, "-"),
        ("kd", TEAL, "-"),
    ]:
        d = rc[(rc.model == key) & (rc["transform"] == "scaled")]
        a.plot(d.coverage, d.risk, label=NAMES[key], color=c, linestyle=style, lw=1.75)
    a.axvline(0.8, color=GRID, lw=1)
    a.set(xlim=(0, 1), ylim=(0, None), xlabel="Coverage")
    percent(a)
    percent(a, "x")
    a.legend(loc="upper left", fontsize=8)
    b = panel(fig.add_axes([0.392, 0.235, 0.25, 0.50]), "B   Distilled reliability", "y")
    b.plot([0.3, 1], [0.3, 1], color="#A0ADBB", linestyle="--", lw=1)
    for label, c in [("raw", GOLD), ("scaled", TEAL)]:
        d = rel[(rel.model == "kd") & (rel["transform"] == label) & (rel["count"] > 0)]
        b.plot(d.confidence, d.accuracy, color=c, lw=1)
        b.scatter(
            d.confidence,
            d.accuracy,
            s=12 + 85 * d["count"] / d["count"].max(),
            color=c,
            label="Raw" if label == "raw" else "Scaled",
            zorder=3,
        )
    b.set(xlim=(0.28, 1.025), ylim=(-0.015, 1.045), xlabel="Predicted confidence")
    percent(b)
    percent(b, "x")
    b.legend(loc="upper left")
    c = panel(fig.add_axes([0.706, 0.235, 0.25, 0.50]), "C   Human disagreement", "y")
    for key, offset, color, title in [
        ("direct", -0.175, TEAL, "Direct"),
        ("refer", 0.175, GOLD, "Referred"),
    ]:
        bars = c.bar(
            np.arange(2) + offset,
            rates.loc[["nonunanimous", "weakest"], key],
            width=0.31,
            color=color,
            label=title,
        )
        c.bar_label(bars, labels=[f"{b.get_height():.1%}" for b in bars], fontsize=8.5, padding=3)
    c.set(ylim=(0, 1), xticks=[0, 1], xticklabels=["Non-unanimous", "Weakest tier"])
    percent(c)
    c.legend(loc="lower center", bbox_to_anchor=(0.5, -0.33), ncol=2)
    save(
        fig,
        "03-selective",
        "News results are out of fold. Marker size reflects bin count. The weakest tier contains cases present in the 50 file but absent from the 66 file.",
    )


def transfer():
    d = table("transfer").query("model=='kd'")
    keys = ["fpb", "twitter", "fed", "paragraph"]
    fig = header(
        4,
        "A change of genre is different from a change of market state",
        "The news baseline is out of fold. Transfer uses one frozen model and its own calibration cutoffs. Statements have no sentiment labels.",
        (12, 5.6),
    )
    a = panel(fig.add_axes([0.145, 0.235, 0.305, 0.50]), "A   Fraction sent for review")
    y = np.arange(4)
    for j, (tag, c, label) in enumerate(
        [("all", TEAL, "All lengths"), ("15_to_30_words", GOLD, "15–30 words")]
    ):
        f = d[d["subset"] == tag].set_index("domain").loc[keys]
        a.barh(y + 0.17 * (2 * j - 1), f.rejection, height=0.28, color=c, label=label)
        for k, (v, n) in enumerate(zip(f.rejection, f.n)):
            a.text(v + 0.011, y[k] + 0.17 * (2 * j - 1), f"{v:.1%}", va="center", fontsize=8.1)
    a.set(
        yticks=y,
        yticklabels=["News", "Posts", "Policy sentences", "Policy paragraphs"],
        ylim=(3.55, -0.55),
        xlim=(0, d.rejection.max() + 0.11),
    )
    percent(a, "x")
    a.legend(ncol=2, loc="lower center", bbox_to_anchor=(0.5, -0.33))
    q = table("quarters").set_index("signal")
    b = panel(fig.add_axes([0.555, 0.235, 0.397, 0.50]), "B   Quarterly means by pre-release VIX", "y")
    entries = ["sentiment", "rejection", "within", "mi"]
    for j, (group, c, label) in enumerate(
        [("low", "#A7BDD6", "Below 15"), ("middle", BLUE, "15 to <25"), ("high", GOLD, "25 or more")]
    ):
        b.bar(np.arange(4) + (j - 1) * 0.24, q.loc[entries, group], width=0.215, color=c, label=label)
    b.axhline(0, color=GRID, lw=0.8)
    b.set(
        ylim=(min(-0.02, q.loc[entries, ["low", "middle", "high"]].values.min() - 0.01), 0.58),
        xticks=range(4),
        xticklabels=["Net tone", "Referral", "Mean H", "Seed MI"],
    )
    b.legend(loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.33))
    save(
        fig,
        "04-transfer",
        "The length restriction is descriptive. It does not match vocabulary or topics. Referral excludes direct answers and includes both review bands.",
    )


def timeline():
    d = table("statement_signals")
    d.date = pd.to_datetime(d.date)
    fig = header(
        5,
        "Tracking uncertainty within and across policy sentences",
        "Dots are individual releases. Lines average the four latest releases. Shading marks the dated stress windows used in the event study.",
        (12, 7.35),
    )
    panels = [
        ("sentiment", "Net tone", TEAL),
        ("rejection", "Referral", GOLD),
        ("within", "Mean H", BLUE),
        ("mi", "Seed MI", PLUM),
        ("between", "Sentence JS", INK),
    ]
    for j, (key, label, c) in enumerate(panels):
        ax = fig.add_axes([0.154, 0.713 - j * 0.139, 0.804, 0.115])
        for name, lo, hi in WINDOWS:
            ax.axvspan(pd.Period(lo).start_time, pd.Period(hi).end_time, facecolor="#F3EAE2", zorder=0)
        ax.scatter(d.date, d[key], s=8, color=c, alpha=0.36, linewidth=0)
        ax.plot(d.date, d[key].rolling(4, min_periods=1).mean(), lw=1.45, color=c)
        ax.set_xlim(pd.Timestamp("2005-12-20"), pd.Timestamp("2026-12-26"))
        ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(nbins=3, prune="both"))
        ax.text(
            -0.059,
            0.5,
            label,
            ha="right",
            va="center",
            color=c,
            weight="bold",
            transform=ax.transAxes,
            fontsize=9.2,
        )
        ax.xaxis.set_major_locator(mdates.YearLocator(2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        if j < 4:
            ax.tick_params(axis="x", labelbottom=False)
        if key == "sentiment":
            ax.axhline(0, color=GRID, lw=0.7)
        if key == "rejection":
            percent(ax)
    save(
        fig,
        "05-policy-timeline",
        "Entropy is normalized by log 3. Across-sentence disagreement is the entropy of the statement mixture minus mean sentence entropy.",
    )


def forest(ax, df, labels, colors, title, xlimits=(-0.5, 0.5)):
    panel(ax, title)
    y = np.arange(len(df))
    ax.axvline(0, color=INK, lw=0.8)
    for j, ((_, row), c) in enumerate(zip(df.iterrows(), colors)):
        ax.plot([row.lo, row.hi], [j, j], color=c, lw=1.55)
        ax.scatter(
            [row.estimate],
            [j],
            color=c if row.p_holm < 0.05 else "white",
            s=42,
            edgecolor=c,
            linewidth=1.4,
            zorder=5,
        )
    ax.set(yticks=y, yticklabels=labels, ylim=(len(y) - 0.45, -0.55), xlim=xlimits)
    ax.set_xlabel("Partial correlation")


def controls():
    tab = table("increment").query("family=='individual'")
    d = table("stages").query("target=='crisis'")
    fig = header(
        6,
        "An inverse association survives for dated windows",
        "In panel A, bars are 95% moving-block intervals and filled markers pass Holm correction. Panel B adds controls in stages.",
        (12, 6.35),
    )
    a = panel(fig.add_axes([0.156, 0.19, 0.347, 0.56]), "A   Six outcomes with shared controls")
    a.axvline(0, color=INK, lw=0.9)
    for j, k in enumerate(COL):
        for i, t in enumerate(TARGETS):
            r = tab[(tab.target == t) & (tab.signal == k)].iloc[0]
            y = i + (j - 1.5) * 0.174
            a.plot([r.lo, r.hi], [y, y], lw=1.3, color=COL[k], alpha=0.95)
            a.scatter(
                r.estimate,
                y,
                s=24,
                facecolor=COL[k] if r.p_holm < 0.05 else "white",
                edgecolor=COL[k],
                linewidth=1.15,
                zorder=3,
            )
    a.set(
        xlim=(-0.48, 0.46),
        ylim=(5.48, -0.48),
        yticks=range(6),
        yticklabels=list(TARGETS.values()),
        xlabel="Partial correlation",
    )
    b = panel(fig.add_axes([0.665, 0.19, 0.30, 0.56]), "B   Adjusting the window contrast")
    stages = ["raw", "length_tone", "add_novelty", "full"]
    for k in COL:
        w = d[d.signal == k].set_index("stage").loc[stages]
        b.plot(w.estimate, np.arange(4), color=COL[k], marker="o", ms=4.3, lw=1.7, label=SHORT[k])
    b.axvline(0, lw=0.9, color=GRID)
    b.set(
        ylim=(3.35, -0.35),
        xlim=(-0.36, 0.025),
        yticks=range(4),
        yticklabels=["Raw", "+ length, tone", "+ input novelty", "+ market, trend"],
        xlabel="Correlation",
    )
    b.legend(loc="lower center", bbox_to_anchor=(0.5, -0.233), ncol=2, fontsize=8.1, columnspacing=1)
    save(
        fig,
        "06-increment",
        "Panel A uses 24 tests. Each forward stress regression also conditions on its own starting level. Panel B is descriptive and uses the same outcome.",
    )


def timing():
    tab = table("timing")
    oos = table("event_oos")
    fig = header(
        7,
        "Changes around releases and out-of-sample errors",
        "Left, changes since the prior release against changes in four-week blocks. Right, expanding-window forecasts starting in 2018.",
        (12, 6.3),
    )
    ax = fig.add_axes([0.152, 0.207, 0.341, 0.54])
    market = ["log_vix", "log_rv", "STLFSI", "NFCI"]
    mat = tab.pivot(index=["market", "signal"], columns="segment", values="estimate")
    vals = np.array(
        [
            mat.loc[(k, "d_" + v), ["past", "center", "future"]].to_numpy()
            for k in market
            for v in ["rejection", "within", "mi"]
        ]
    )
    cmap = LinearSegmentedColormap.from_list("correlation", ["#C07330", "#F8FAFC", "#479B96"])
    ax.imshow(vals, aspect="auto", vmin=-0.25, vmax=0.25, cmap=cmap)
    panel(ax, "A   Conditional correlations", None)
    for j in range(12):
        for k in range(3):
            ax.text(k, j, f"{vals[j, k]:+.2f}", ha="center", va="center", fontsize=8)
        if j in [2, 5, 8]:
            ax.axhline(j + 0.5, lw=2, color="white")
    ax.set_xticks([0, 1, 2], ["Before", "Around", "After"])
    ax.set_yticks(
        range(12),
        [
            f"{name}  ·  {sig}"
            for name in ["VIX", "Trailing RV", "STLFSI", "NFCI"]
            for sig in ["R", "A", "I"]
        ],
    )
    b = panel(fig.add_axes([0.652, 0.207, 0.303, 0.54]), "B   Forecast error reduction")
    b.axvline(0, lw=0.85, color=INK)
    markets = ["log_fwd20", "STLFSI_future", "NFCI_future"]
    for j, key in enumerate(["R", "A", "I"]):
        col = [TEAL, BLUE, GOLD][j]
        sub = oos[oos.added == key].set_index("target").loc[markets]
        for i, (_, r) in enumerate(sub.iterrows()):
            y = i + (j - 1) * 0.22
            b.plot([r.lo, r.hi], [y, y], color=col, lw=1.6)
            b.scatter(
                [r.estimate],
                [y],
                s=35,
                edgecolor=col,
                color=col if r.p_holm < 0.05 else "white",
                zorder=3,
                label=key if i == 0 else None,
            )
    b.set(
        yticks=range(3),
        yticklabels=["Forward RV", "STLFSI +4wk", "NFCI +4wk"],
        ylim=(2.42, -0.42),
        xlabel="MSE reduction (%)",
    )
    b.legend(loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.255))
    save(
        fig,
        "07-timing",
        "R is referral, A is mean entropy and I is seed MI. Positive values in B favor the added signal. No term passes Holm at 5%.",
    )


def decomposition():
    d = table("crisis_means").set_index("signal")
    fig = header(
        8,
        "Where the uncertainty changes",
        "Crisis minus other releases, equally weighted. The three components on the left sum to the change in pooled entropy.",
        (12, 5.9),
    )
    a = panel(fig.add_axes([0.168, 0.207, 0.307, 0.54]), "A   Entropy accounting")
    keys = ["within", "mi", "between", "pooled_entropy"]
    a.axvline(0, color=INK, lw=0.85)
    for i, k in enumerate(keys):
        col = [BLUE, GOLD, TEAL, INK][i]
        r = d.loc[k]
        a.barh(i, r.estimate, height=0.4, color=col, alpha=0.88)
        a.plot([r.lo, r.hi], [i, i], color=INK, lw=1)
        a.plot([r.lo, r.hi], [i, i], color=INK, marker="|", linestyle="None", ms=6)
        a.text(
            r.estimate if i != 1 else -0.018,
            i + 0.36,
            f"{r.estimate:+.3f}",
            ha="center",
            fontsize=8.7,
            color=col,
        )
    a.xaxis.set_major_locator(MultipleLocator(0.05))
    a.set(
        ylim=(3.55, -0.45),
        yticks=range(4),
        yticklabels=["Mean entropy", "Seed MI", "Across sentences", "Pooled entropy"],
        xlabel="Difference in normalized entropy",
    )
    b = fig.add_axes([0.672, 0.207, 0.288, 0.54])
    d2 = table("definitions").query("signal=='rejection'").set_index("target")
    keys2 = ["narrow1", "wide1", "wide3", "recession", "drawdown10", "vix25", "rv_floor"]
    forest(
        b,
        d2.loc[keys2],
        [
            "Trim 1 month",
            "Widen 1 month",
            "Widen 3 months",
            "Recessions",
            "Drawdown ≥10%",
            "VIX ≥25",
            "Trailing RV ≥25%",
        ],
        [TEAL] * 7,
        "B   Alternative crisis definitions",
        (-0.48, 0.27),
    )
    save(
        fig,
        "08-decomposition",
        "These are exploratory checks. Panel B shows referral and uses Holm over 28 tests. A threshold variable is excluded from its own adjustment set.",
    )


def channel_figure():
    fig = header(
        9,
        "What remains after controlling for unusual language?",
        "Both panels measure the partial correlation of referral with dated crisis windows. Panel B excludes the routing seed from the controls.",
        (12, 5.5),
    )
    a = fig.add_axes([0.163, 0.205, 0.305, 0.53])
    b = fig.add_axes([0.65, 0.205, 0.305, 0.53])
    novel = table("novelty_horizons").query("signal=='rejection'").set_index("setting")
    ch = table("channel_adjustment").query("setting=='exclude_gate_seed'").set_index("spec")
    forest(
        a,
        novel.loc[["short", "reference", "expanding", "all"]],
        ["Last 8 releases", "Last 24 releases", "Expanding history", "All three histories"],
        [TEAL] * 4,
        "A   Input novelty histories",
        (-0.44, 0.085),
    )
    forest(
        b,
        ch.loc[["base", "given_A", "given_I", "given_A_I"]],
        ["Base controls", "+ mean entropy", "+ seed MI", "+ both"],
        [TEAL, BLUE, GOLD, INK],
        "B   Additional uncertainty controls",
        (-0.44, 0.085),
    )
    for ax in [a, b]:
        ax.xaxis.set_major_locator(MultipleLocator(0.10))
    save(
        fig,
        "09-channels",
        "Bars show 95% block intervals. Filled markers pass Holm within each exploratory family. Changes in panel B do not pass a paired Holm test.",
    )


def main():
    for draw in [
        framework,
        polarity,
        selective,
        transfer,
        timeline,
        controls,
        timing,
        decomposition,
        channel_figure,
    ]:
        draw()


if __name__ == "__main__":
    main()
