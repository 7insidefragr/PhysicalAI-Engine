"""Rebuild the three-way Test 02 replay, optionally refitting on two other depths."""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(module, *args):
    subprocess.run([sys.executable, "-m", "physicalai_engine." + module, *map(str, args)], check=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, default=Path("runs/splash"))
    p.add_argument("--backend", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--train", action="store_true", help="Fit a fresh model on 0.44/0.66 m trajectories")
    args = p.parse_args()
    args.work.mkdir(parents=True, exist_ok=False)

    def simulate_pair(height):
        paths = []
        for spacing in (".055", ".03667"):
            tag = f"{height}-{spacing}"
            xyz = args.work / f"particles-{tag}.npz"
            run("run", "--backend", args.backend, "--spacing", spacing, "--height", height,
                "--out", args.work / f"probes-{tag}.npz", "--trajectory", xyz)
            paths.append(xyz)
        return paths

    model = ROOT / "models" / "test02-volume.json"
    if args.train:
        model = args.work / "volume-model.json"
        pairs = []
        for height in (".44", ".66"):
            pairs.extend(["--pair", *simulate_pair(height)])
        run("detail", *pairs, "--out", model)
    coarse, fine = simulate_pair(".55")
    run("replay", coarse, "--fine", fine, "--model", model, "--out", args.work / "three-way.mp4",
        "--poster", args.work / "impact.png", "--scores", args.work / "frames.csv")
    run("replay", fine, "--spray", "--out", args.work / "fine-surface.mp4")
    run("replay", coarse, "--fine", fine, "--particles", "--out", args.work / "raw-particles.mp4")


if __name__ == "__main__":
    main()
