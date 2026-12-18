"""Single-entry local reproduction. Run with Python 3.13 from the repository root."""

from __future__ import annotations
import argparse
import os
import subprocess
import sys
import venv
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = "Scripts/python.exe" if os.name == "nt" else "bin/python"
DEFAULT_ENV = ROOT / ".cache" / "env"


def command(parts, env):
    print(">", *map(str, parts), flush=True)
    subprocess.run(parts, check=True, cwd=ROOT, env=env)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "mode",
        choices=["full", "replay", "verify", "figures", "benchmark", "study", "package"],
        nargs="?",
        default="full",
    )
    ap.add_argument(
        "--current-env",
        action="store_true",
        help="Do not install anything. Use the invoking interpreter.",
    )
    args = ap.parse_args()
    if sys.version_info < (3, 11):
        ap.error("Use Python 3.13 for the locked environment.")
    env = dict(
        os.environ,
        PYTHONUTF8="1",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONNOUSERSITE="1",
        HF_HOME=str(ROOT / ".cache" / "hf"),
        HF_HUB_DISABLE_TELEMETRY="1",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
        OMP_NUM_THREADS="4",
        MKL_NUM_THREADS="4",
        OPENBLAS_NUM_THREADS="1",
        PYTHONUNBUFFERED="1",
        MPLBACKEND="Agg",
        MPLCONFIGDIR=str(ROOT / ".cache" / "mpl"),
        FIN_TEXT_REPLAY="0" if args.mode == "full" else "1",
    )
    env.pop("PYTHONPATH", None)
    python = Path(sys.executable) if args.current_env else DEFAULT_ENV / PY
    if not args.current_env:
        if not python.exists():
            venv.EnvBuilder(with_pip=True).create(DEFAULT_ENV)
        pip = [str(python), "-m", "pip", "install", "--disable-pip-version-check", "--timeout", "180"]
        command(pip + ["-r", "requirements-lock.txt"], env)
        if args.mode == "full":
            command(pip + ["transformers==4.57.6"], env)
            command(
                pip + ["--index-url", "https://download.pytorch.org/whl/cu128", "torch==2.8.0+cu128"],
                env,
            )
        command([str(python), "-m", "pip", "check"], env)

    def run(module, *args):
        command([str(python), "-m", module, *args], env)

    mode = args.mode
    if mode == "full":
        run("src.download")
        run("src.fed_fetch")
        run("src.fed")
        run("src.vintages")
        run("src.pairs")
        run("src.prepare")
        run("src.novelty")
        run("src.markets")
        run("src.train", "--kind", "ce")
        run("src.language", "l2")
        run("src.train", "--kind", "kd")
        run("src.frozen")
        run("src.language", "l1")
        run("src.latency")
        run("src.replay")
    if mode in ("replay", "study"):
        run("src.download", "--only", "cboe")
        run("src.vintages")
    if mode in ("full", "replay", "benchmark"):
        run("src.benchmark")
        run("src.alignment")
    if mode in ("full", "replay", "study"):
        run("src.study")
    if mode in ("full", "replay", "figures"):
        run("src.figures")
        run("src.explorer")
    if mode in ("verify", "full", "replay", "package"):
        run("pytest", "-q", "-p", "no:cacheprovider")
    if mode == "package":
        run("src.release")


if __name__ == "__main__":
    main()
