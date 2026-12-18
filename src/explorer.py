"""Build a self-contained bilingual viewer. Its only inputs are released CSV tables."""

import csv
import json
from pathlib import Path

from src.download import RESULTS, ROOT


def dataset():
    def read(stem):
        with (RESULTS / "tables" / (stem + ".csv")).open(encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))

    grid = [{k: float(v) for k, v in x.items()} for x in read("coverage_sweep")]
    assert [r["target"] for r in grid] == list(range(50, 96))
    main = [
        {k: r[k] for k in ("signal", "target", "n", "estimate", "lo", "hi", "p_holm")}
        for r in read("increment")
        if r["family"] == "individual"
    ]
    assert len(main) == 24
    return {"grid": grid, "main": main}


def main():
    source = Path(__file__).with_suffix(".html").read_text("utf-8")
    data = json.dumps(dataset(), separators=(",", ":"), allow_nan=False)
    assert source.count("__NUMERICAL_TABLES__") == 1 and "<" not in data
    target = ROOT / "docs" / "explorer.html"
    target.write_text(source.replace("__NUMERICAL_TABLES__", data), encoding="utf-8", newline="\n")
    print(target.name, target.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
