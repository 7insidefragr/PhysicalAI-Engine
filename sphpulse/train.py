import argparse
import json
from pathlib import Path
import numpy as np
from .surface import fit


def main():
    p = argparse.ArgumentParser(description="Fit a local residual on paired WCSPH runs.")
    p.add_argument("--pair", nargs=2, action="append", required=True, metavar=("COARSE", "FINE"))
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    pairs = [(dict(np.load(c)), dict(np.load(f))) for c, f in a.pair]
    if any(c["spacing"] != pairs[0][0]["spacing"] for c, _ in pairs):
        raise ValueError("All coarse spacings must agree")
    model = fit(pairs)
    a.out.parent.mkdir(exist_ok=True, parents=True)
    a.out.write_text(json.dumps(model, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
