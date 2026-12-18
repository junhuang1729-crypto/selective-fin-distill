"""Generate a crossed, deterministic collection of original, one-token interventions."""

import json
from src.download import DATA

# Intended sign conditional on the metric alone, other cash flows held fixed.
FAVORABLE_UP = (
    "operating profit",
    "gross profit",
    "net income",
    "earnings per share",
    "operating margin",
    "gross margin",
    "return on equity",
    "return on assets",
    "recurring revenue",
    "free cash flow",
    "net profit margin",
    "cash from operations",
    "after-tax profit",
    "pretax income",
    "adjusted operating income",
    "net interest income",
    "diluted earnings per share",
    "return on invested capital",
    "subscription revenue",
    "contribution margin",
)
ADVERSE_UP = (
    "operating loss",
    "net loss",
    "loss per share",
    "pretax loss",
    "bad debt expense",
    "credit loss rate",
    "customer default rate",
    "loan delinquency rate",
    "interest expense",
    "net charge-off rate",
    "customer churn rate",
    "fraud loss rate",
    "warranty expense",
    "defect rate",
    "cost per unit",
    "borrowing cost",
    "cash burn rate",
    "debt service burden",
    "impairment expense",
    "after-tax loss",
)
# Each relation is a single changed word. Both orientations occur with every frame.
FRAMES = (
    ("The company's {x} {d} by 12% year on year.", "rose", "fell"),
    ("The firm reported that its {x} {d} by 8% during the quarter.", "increased", "decreased"),
    ("In the latest fiscal year, the group's {x} moved {d} by 6%.", "up", "down"),
    ("The company's {x} came in 10% {d} the consensus forecast.", "above", "below"),
    ("Management expects the firm's {x} to {d} next quarter.", "grow", "shrink"),
    ("The board expects a {d} in the company's {x} this year.", "rise", "fall"),
    ("The firm now projects {d} {x} than it did in March.", "higher", "lower"),
    ("The group recorded a 9% {d} in its {x} in the first half.", "jump", "drop"),
)


def pairs():
    for i, topic in enumerate(FAVORABLE_UP + ADVERSE_UP):
        for j, (frame, up, down) in enumerate(FRAMES):
            pos, neg = (up, down) if i < len(FAVORABLE_UP) else (down, up)
            yield dict(
                pair_id=f"t{i:02d}f{j:02d}",
                topic=topic,
                frame=j,
                up_good=i < len(FAVORABLE_UP),
                positive=frame.format(x=topic, d=pos),
                negative=frame.format(x=topic, d=neg),
                positive_word=pos,
                negative_word=neg,
            )


if __name__ == "__main__":
    dest = DATA / "minimal_pairs_fin.jsonl"
    dest.write_text("".join(json.dumps(r) + "\n" for r in pairs()), encoding="utf-8", newline="\n")
    print(dest.name, len(list(pairs())))
