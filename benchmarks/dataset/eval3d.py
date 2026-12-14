"""Score saved 3-D FNO models on any split of a dataset folder (e.g. the geometry test set).

    python eval3d.py --data DIR --split geometry --models m1,m2 --out result.json
"""
import argparse
import json
from pathlib import Path

import numpy as np

from active_loop import load_model
from train_fno3d import evaluate
from vol3d import load


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--models", required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    cases = load(a.data).get(a.split, [])
    result = dict(split=a.split, cases=len(cases), models={})
    for m in a.models.split(","):
        mean, per_case, _ = evaluate(load_model(Path(m), "cuda"), cases, "cuda")
        result["models"][m] = dict(mean=mean, cases=[dict(id=c[2]["id"], shape=c[2].get("shape", "box"), **s)
                                                    for c, s in zip(cases, per_case)])
        print(Path(m).name, json.dumps({k: round(v, 4) for k, v in mean.items()}), flush=True)
    a.out.write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
