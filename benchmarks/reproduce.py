"""Regenerate training trajectories, fit the correction and repeat the held-out case."""
import argparse
import subprocess
import sys
from pathlib import Path


def call(module, *args):
    subprocess.run([sys.executable, "-m", f"physicalai_engine.{module}", *map(str, args)], check=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--work", type=Path, default=Path("runs/reproduction"))
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--archive", type=Path)
    a = p.parse_args()
    if a.repeats < 1 or a.work.exists():
        p.error("Use at least one repeat and a new output directory")
    a.work.mkdir(parents=True)
    model = a.work / "model.json"
    pairs = []
    for height in ("0.44", "0.66"):
        pairs.append("--pair")
        for spacing in ("0.055", "0.03667"):
            out = a.work / f"train-{height}-{spacing}.npz"
            call("run", "--backend", a.backend, "--training", "--height", height,
                 "--spacing", spacing, "--out", out)
            pairs.append(out)
    call("train", *pairs, "--out", model)
    for i in range(1, a.repeats + 1):
        folder = a.work if i == 1 else a.work / f"rep{i}"
        for spacing in ("0.055", "0.053", "0.03667"):
            call("run", "--backend", a.backend, "--spacing", spacing,
                 "--out", folder / f"test-{spacing}.npz")
        call("run", "--backend", a.backend, "--model", model, "--out", folder / "test-model.npz")
    optional = ["--archive", a.archive] if a.archive else []
    call("report", "--runs", a.work, "--model", model, "--out", a.work / "report", *optional)


if __name__ == "__main__":
    main()
