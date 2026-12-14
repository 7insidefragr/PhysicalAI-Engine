"""One round of the engine's self-improvement loop on dambreak-v2.

1. ``pool``   - draw candidate scenarios from a box wider than the training box and write them as a
                generate.py case list. ``generate.py run --duration 0.1`` then gives each candidate
                the 100 ms of DFSPH that every model needs as context.
2. ``score``  - roll every candidate out with an ensemble of trained 3-D FNOs. The spread between
                members (no ground truth needed) is the trust score. The same is done on the held-out
                interp/extrap cases, where the true error is known, to check that spread tracks error.
3. ``select`` - pick the K least trusted candidates (spread, then spaced apart in parameter space) and,
                as a control, K random candidates; write each set as a full-length case list for
                generate.py. Retraining on train + each set and scoring on the held-out cases tells
                whether choosing by trust beats choosing at random.

    python active_loop.py pool --out POOL --n 200
    python generate.py run --out POOL --duration 0.1
    python active_loop.py score --pool POOL --data dambreak-v2 --models fno3d-v2,fno3d-seed1,... --out score.json
    python active_loop.py select --score score.json --k 32 --active ACTIVE --random RANDOM
    python generate.py run --out ACTIVE ; python generate.py run --out RANDOM
    python train_fno3d.py --data dambreak-v2 --extra ACTIVE --out ...
"""
import argparse
import json
from pathlib import Path

import numpy as np

from vol3d import CONTEXT, DZ, load, obstacle_mask

# pool runs where Taichi is installed (generate.py), score where PyTorch is (train_fno3d.py), so
# each imports its own dependencies.
# The training box, widened along the axes the extrapolation split also leaves it on.
POOL_BOX = dict(depth=(0.30, 0.85), length=(0.80, 1.60), obs_x=(0.40, 1.30), obs_y=(0.25, 0.75),
                obs_lx=(0.10, 0.30), obs_ly=(0.15, 0.75), obs_h=(0.08, 0.45))
STEPS = 95  # 2 s at 20 ms after the 100 ms context


def make_pool(out, n, seed, first_id):
    from generate import legal, lhs
    rng = np.random.default_rng(seed)
    cases = [dict(split="pool", **legal(p)) for p in lhs(rng, n, POOL_BOX)]
    for i, c in enumerate(cases):
        c["id"] = first_id + i
    out.mkdir(parents=True, exist_ok=True)
    (out / "cases.json").write_text(json.dumps(dict(pool_box=POOL_BOX, seed=seed, cases=cases), indent=1))
    print(f"{len(cases)} candidates -> {out / 'cases.json'}")


def load_model(folder, device):
    import torch
    from train_fno3d import FNO3d
    flags = json.loads((folder / "result.json").read_text())["result"]
    model = FNO3d(mass=flags.get("mass", False), params=flags.get("params", False),
                  unet=flags.get("unet", False)).to(device)
    model.load_state_dict(torch.load(folder / "fno3d.pt", map_location=device))
    return model.eval()


def ensemble_depths(models, context, p, device):
    """context: (CONTEXT, 4, X, Y, Z) fraction + flux -> (members, STEPS, X, Y) predicted depths."""
    import torch
    from train_fno3d import condition, rollout, to_model
    v = torch.from_numpy(to_model(context)).to(device)
    m = torch.from_numpy(obstacle_mask(p)).to(device)[None, None]
    start = v[CONTEXT - 2:CONTEXT]
    cond = condition(start, p, device)
    with torch.no_grad():
        return np.stack([rollout(model, start, m, STEPS, cond)[:, 0].sum(-1).cpu().numpy() * DZ
                         for model in models])


def spread(depths):
    """Mean relative distance of each member's depth history from the ensemble mean."""
    mean = depths.mean(0)
    return float(np.mean([np.linalg.norm(d - mean) / np.linalg.norm(mean) for d in depths]))


def score_cmd(pool, data, model_dirs, out):
    device = "cuda"
    models = [load_model(d, device) for d in model_dirs]
    result = dict(models=[str(d) for d in model_dirs], heldout=[], pool=[])
    # Held-out cases: trust score next to the ensemble-mean's true error.
    for split, cases in load(data).items():
        if split == "train":
            continue
        for vol, depth, p in cases:
            d = ensemble_depths(models, vol[:CONTEXT], p, device)
            true = float(np.linalg.norm(d.mean(0) - depth[CONTEXT:]) / np.linalg.norm(depth[CONTEXT:]))
            member = [float(np.linalg.norm(x - depth[CONTEXT:]) / np.linalg.norm(depth[CONTEXT:])) for x in d]
            result["heldout"].append(dict(id=p["id"], split=split, spread=spread(d), ensemble_error=true,
                                          member_errors=member))
    for f in sorted(Path(pool).glob("case-*.npz")):
        z = np.load(f)
        p = json.loads(str(z["params"]))
        if json.loads(str(z["meta"]))["status"] != "ok":
            continue
        vol = z["volume"].astype(np.float32)
        vol[:, 1:] *= vol[:, :1]
        d = ensemble_depths(models, vol[:CONTEXT], p, device)
        result["pool"].append(dict(params=p, spread=spread(d)))
    h = result["heldout"]
    rank = lambda x: np.argsort(np.argsort(x))
    s, e = np.array([c["spread"] for c in h]), np.array([np.mean(c["member_errors"]) for c in h])
    result["spearman_spread_vs_error"] = float(np.corrcoef(rank(s), rank(e))[0, 1])
    Path(out).write_text(json.dumps(result, indent=1))
    print(json.dumps(dict(heldout=len(h), pool=len(result["pool"]),
                          spearman_spread_vs_error=result["spearman_spread_vs_error"]), indent=1))


def select_cmd(score_path, k, active_dir, random_dir, seed):
    pool = json.loads(Path(score_path).read_text())["pool"]
    keys = list(POOL_BOX)
    lo, hi = np.array([POOL_BOX[x][0] for x in keys]), np.array([POOL_BOX[x][1] for x in keys])
    unit = np.array([[c["params"][x] for x in keys] for c in pool])
    unit = (unit - lo) / (hi - lo)
    order = np.argsort([-c["spread"] for c in pool])
    # Least trusted first, but skip a candidate that sits within 0.15 (in unit-box distance) of one
    # already chosen, so the set does not spend all its simulations on one corner.
    chosen = []
    for gap in (0.15, 0.0):
        for i in order:
            if len(chosen) == k:
                break
            if i not in chosen and all(np.linalg.norm(unit[i] - unit[j]) > gap for j in chosen):
                chosen.append(int(i))
    rng = np.random.default_rng(seed)
    control = [int(i) for i in rng.choice(len(pool), k, replace=False)]
    for folder, idx, how in ((active_dir, chosen, "active"), (random_dir, control, "random")):
        cases = []
        for i in idx:
            c = dict(pool[i]["params"], split="train", selected_by=how, pool_spread=pool[i]["spread"])
            cases.append(c)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "cases.json").write_text(json.dumps(dict(selected_by=how, source=str(score_path),
                                                           cases=cases), indent=1))
        sp = [pool[i]["spread"] for i in idx]
        print(how, len(cases), "mean spread", round(float(np.mean(sp)), 4), "->", folder)


def kmeans(x, k, seed, iters=100):
    rng = np.random.default_rng(seed)
    centres = x[rng.choice(len(x), k, replace=False)]
    for _ in range(iters):
        label = np.argmin(((x[:, None] - centres[None]) ** 2).sum(-1), 1)
        new = np.array([x[label == j].mean(0) if (label == j).any() else centres[j] for j in range(k)])
        if np.allclose(new, centres):
            break
        centres = new
    return label


def strata_cmd(score_path, k, active_dir, random_dir, seed):
    """Split the pool into k clusters in the unit parameter box and take one candidate per cluster:
    the least trusted one (active) or a random one (stratified random). Both sets cover the box the
    same way, so any difference between them comes from the trust score alone."""
    pool = json.loads(Path(score_path).read_text())["pool"]
    keys = list(POOL_BOX)
    lo, hi = np.array([POOL_BOX[x][0] for x in keys]), np.array([POOL_BOX[x][1] for x in keys])
    unit = (np.array([[c["params"][x] for x in keys] for c in pool]) - lo) / (hi - lo)
    label = kmeans(unit, k, seed)
    rng = np.random.default_rng(seed + 1)
    spread_ = np.array([c["spread"] for c in pool])
    picks = {"active": [], "random": []}
    for j in range(k):
        members = np.flatnonzero(label == j)
        if len(members) == 0:
            continue
        picks["active"].append(int(members[np.argmax(spread_[members])]))
        picks["random"].append(int(rng.choice(members)))
    for folder, how in ((active_dir, "active"), (random_dir, "random")):
        idx = picks[how]
        cases = [dict(pool[i]["params"], split="train", selected_by=f"strata-{how}", pool_spread=pool[i]["spread"],
                      stratum=int(label[i])) for i in idx]
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "cases.json").write_text(json.dumps(dict(selected_by=f"strata-{how}", source=str(score_path),
                                                           cases=cases), indent=1))
        print(how, len(cases), "mean spread", round(float(spread_[idx].mean()), 4), "->", folder)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("pool")
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--n", type=int, default=200)
    a.add_argument("--seed", type=int, default=7)
    a.add_argument("--first-id", type=int, default=1000)
    b = sub.add_parser("score")
    b.add_argument("--pool", type=Path, required=True)
    b.add_argument("--data", type=Path, required=True)
    b.add_argument("--models", required=True, help="Comma-separated model folders (fno3d.pt + result.json)")
    b.add_argument("--out", type=Path, required=True)
    c = sub.add_parser("select")
    c.add_argument("--score", type=Path, required=True)
    c.add_argument("--k", type=int, default=32)
    c.add_argument("--active", type=Path, required=True)
    c.add_argument("--random", type=Path, required=True)
    c.add_argument("--seed", type=int, default=0)
    d = sub.add_parser("strata")
    d.add_argument("--score", type=Path, required=True)
    d.add_argument("--k", type=int, default=32)
    d.add_argument("--active", type=Path, required=True)
    d.add_argument("--random", type=Path, required=True)
    d.add_argument("--seed", type=int, default=0)
    x = ap.parse_args()
    if x.cmd == "pool":
        make_pool(x.out, x.n, x.seed, x.first_id)
    elif x.cmd == "score":
        score_cmd(x.pool, x.data, [Path(m) for m in x.models.split(",")], x.out)
    elif x.cmd == "select":
        select_cmd(x.score, x.k, x.active, x.random, x.seed)
    else:
        strata_cmd(x.score, x.k, x.active, x.random, x.seed)


if __name__ == "__main__":
    main()
