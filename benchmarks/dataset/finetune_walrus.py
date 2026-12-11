"""Fine-tune the pretrained Walrus foundation model (1.3B, polymathic-ai/walrus) on dambreak-v2.

Walrus is a space-time transformer pretrained on The Well; it predicts the change of every field
over one step from a short history of frames (20 ms apart here) and is rolled out
autoregressively. It sees the last HIST = 4 frames: pretraining used up to 6, but 6 does not
fit a 32 GB card together with the optimizer state. Its 3-D patching needs every axis to be a
multiple of 64 cells, so the
64 x 20 x 24 volume is mapped to 64^3 by copying cells (nearest neighbour) and mapped back by
averaging the copies, which recovers the original exactly (``resample_floor`` checks this);
the rollout itself stays on the 64^3 grid.

Fields are passed with the pretrained embeddings: volume fraction as ``concentration``, the
liquid flux as ``momentum_x/y/z`` and the obstacle as the constant field ``mask``. The loss is
the MSE of the per-sample normalized one-step change, on every position of the causal history.
(Pretraining used MAE; on these fields, where most cells do not change in a step, MAE drives the
predicted change towards zero and the rollout freezes.)

    python benchmarks/dataset/finetune_walrus.py --data .temp/datasets/dambreak-v2 \
        --ckpt .temp/walrus-ckpt --out .temp/models/walrus-v2
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from einops import rearrange
from hydra.utils import instantiate
from omegaconf import OmegaConf
from the_well.data.datasets import WellMetadata

from vol3d import CONTEXT, NX, NY, NZ, load, obstacle_mask, score

G = 64
HIST = 4  # frames of history the model sees (the last HIST of the CONTEXT frames at the start)


class _ChunkedSDPA:
    """torch.nn.functional with scaled_dot_product_attention split along the batch axis.

    Walrus's axial time attention runs one short sequence per spatial token (17^3 tokens x 16
    heads at 64^3), which exceeds the 65535-block CUDA grid of the fused attention kernels.
    """

    def __getattr__(self, name):
        return getattr(F, name)

    @staticmethod
    def scaled_dot_product_attention(q, k, v, **kw):
        step = max(1, 32768 // q.shape[1])
        if q.shape[0] <= step:
            return F.scaled_dot_product_attention(q, k, v, **kw)
        return torch.cat([F.scaled_dot_product_attention(q[i:i + step], k[i:i + step], v[i:i + step], **kw)
                          for i in range(0, q.shape[0], step)])


import walrus.models.temporal_blocks.axial_time_attention as _axial  # noqa: E402

_axial.F = _ChunkedSDPA()
FIELDS = ["concentration", "momentum_x", "momentum_y", "momentum_z"]
BCS = [[0, 0], [0, 0], [0, 1]]  # walls on x and y, floor below, open above (WALL=0, OPEN=1)


_SRC = [torch.arange(G) * n // G for n in (NX, NY, NZ)]  # coarse cell copied into each fine cell
_DOWN = [(F.one_hot(src, n).float() / F.one_hot(src, n).float().sum(0)).T for src, n in zip(_SRC, (NX, NY, NZ))]


def up(x):
    """(..., NX, NY, NZ) -> (..., G, G, G) by copying each cell; down(up(x)) == x."""
    ix, iy, iz = [i.to(x.device) for i in _SRC]
    return x[..., ix, :, :][..., iy, :][..., iz].contiguous()


def down(x):
    """(..., G, G, G) -> (..., NX, NY, NZ): mean over the fine cells copied from each coarse cell."""
    dx, dy, dz = [d.to(x.device) for d in _DOWN]
    return torch.einsum("...ijk,ai,bj,ck->...abc", x, dx, dy, dz)


class Walrus:
    def __init__(self, ckpt, device, load_weights=True):
        config = OmegaConf.load(Path(ckpt) / "extended_config.yaml")
        index = dict(config.data.field_index_map_override)
        # Checkpoint every block (pretraining checkpointed every other one on larger GPUs).
        self.model = instantiate(config.model, n_states=max(index.values()) + 1, gradient_checkpointing_freq=1)
        if load_weights:
            state = torch.load(Path(ckpt) / "walrus.pt", map_location="cpu", weights_only=True)["app"]["model"]
            self.model.load_state_dict(state)
        self.model.to(device)
        self.revin = instantiate(config.trainer.revin)()
        self.eps = float(config.trainer.get("model_epsilon", 1e-5)) if "trainer" in config else 1e-5
        self.idx = torch.tensor([index[f] for f in FIELDS] + [index["mask"]], device=device)
        self.meta = WellMetadata(dataset_name="dambreak_v2", n_spatial_dims=3, spatial_resolution=(G, G, G),
                                 scalar_names=[], constant_scalar_names=[],
                                 field_names={0: ["concentration"], 1: FIELDS[1:], 2: []},
                                 constant_field_names={0: ["mask"], 1: [], 2: []},
                                 boundary_condition_types=["WALL", "OPEN"], n_files=0,
                                 n_trajectories_per_file=[], n_steps_per_trajectory=[])

    def forward(self, hist, mask):
        """hist: (B, T, 4, G, G, G) on the model grid; mask: (B, 1, G, G, G).

        Returns the normalized predicted changes (T, B, 4, ...) and the normalization stats.
        """
        x = torch.cat([hist, mask[:, None].expand(-1, hist.shape[1], -1, -1, -1, -1)], 2)
        x = rearrange(x, "b t c h w d -> t b c h w d")
        with torch.no_grad():
            stats = self.revin.compute_stats(x, self.meta, epsilon=self.eps)
        xn = self.revin.normalize_stdmean(x, stats)
        bcs = [BCS] * hist.shape[0]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y = self.model(xn, self.idx, bcs, metadata=self.meta)
        return y[:, :, :4].float(), stats, x

    def step(self, hist, mask):
        """Next frame (B, 4, G, G, G) from the history."""
        y, stats, x = self.forward(hist, mask)
        delta = self.revin.denormalize_delta(y[-1:], stats)[:, :, :4]
        nxt = x[-1:, :, :4] + delta
        nxt = torch.cat([nxt[:, :, :1].clamp(0, 1), nxt[:, :, 1:]], 2)[0]
        return nxt * (1 - mask)


def rollout(w, vol, mask, steps):
    """vol: (HIST, 4, NX, NY, NZ) history frames -> (steps, 4, NX, NY, NZ)."""
    hist = up(vol[None])
    out = []
    for _ in range(steps):
        nxt = w.step(hist, mask)
        out.append(down(nxt)[0])
        hist = torch.cat([hist[:, 1:], nxt[:, None]], 1)
    return torch.stack(out)


def evaluate(w, cases, device, limit=None):
    w.model.eval()
    scores, preds = [], []
    with torch.no_grad():
        for vol, depth, p in cases[:limit]:
            v = torch.from_numpy(vol).to(device)
            m = torch.from_numpy(obstacle_mask(p, (G, G, G))).to(device)[None, None]
            out = rollout(w, v[CONTEXT - HIST:CONTEXT], m, len(vol) - CONTEXT).cpu().numpy()
            pred = np.concatenate([vol[:CONTEXT], out], 0)
            scores.append(score(pred, vol, depth))
            preds.append(pred.astype("f2"))
    w.model.train()
    return {k: float(np.mean([s[k] for s in scores])) for k in scores[0]}, scores, preds


def resample_floor(cases, device):
    s = []
    for vol, depth, _ in cases:
        v = torch.from_numpy(vol).to(device)
        s.append(score(down(up(v)).cpu().numpy(), vol, depth))
    return {k: float(np.mean([x[k] for x in s])) for k in s[0]}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=700, help="Optimizer steps; 0 only evaluates")
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--load", type=Path, help="Fine-tuned weights to start from (walrus-ft.pt)")
    ap.add_argument("--splits", default="interp,extrap,train", help="Splits to roll out afterwards")
    ap.add_argument("--limit", type=int, help="Roll out only the first N cases of each split")
    ap.add_argument("--probe", action="store_true", help="Time one training step and one rollout step")
    ap.add_argument("--random-init", action="store_true", help="Skip the checkpoint (for --probe)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    device = torch.device("cuda")
    a.out.mkdir(parents=True, exist_ok=True)
    data = load(a.data)
    w = Walrus(a.ckpt, device, load_weights=not a.random_init)
    n_params = sum(p.numel() for p in w.model.parameters())
    print(f"walrus parameters: {n_params / 1e9:.2f}B", flush=True)
    vol = torch.from_numpy(np.stack([c[0] for c in data["train"]])).half()  # CPU, (N, T, 4, X, Y, Z)
    masks = torch.from_numpy(np.stack([obstacle_mask(c[2], (G, G, G)) for c in data["train"]]))[:, None]
    n, T = vol.shape[:2]

    def batch():
        ci, t0 = np.random.randint(n), np.random.randint(0, T - HIST)
        seq = up(vol[ci, t0:t0 + HIST + 1].to(device).float()[None])  # (1, HIST + 1, 4, G, G, G)
        return seq, masks[ci:ci + 1].to(device)

    def loss_of(seq, m):
        y, stats, x = w.forward(seq[:, :HIST], m)
        d = rearrange(seq[:, 1:] - seq[:, :-1], "b t c h w d -> t b c h w d")
        target = (d - stats.delta_mean[:, :, :4]) / stats.delta_std[:, :, :4]
        return (y - target).square().mean()

    opt = torch.optim.AdamW(w.model.parameters(), lr=a.lr, weight_decay=0.0, betas=(0.9, 0.95), foreach=False)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / a.warmup) * 0.5 * (1 + math.cos(math.pi * min(s, a.steps) / max(a.steps, 1))))

    if a.probe:
        w.model.train()
        torch.cuda.reset_peak_memory_stats()
        for i in range(3):
            torch.cuda.synchronize(); t = time.perf_counter()
            loss = loss_of(*batch()); loss.backward(); opt.step(); opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            print(f"train sample {i}: {time.perf_counter() - t:.2f}s loss {loss.item():.4f} "
                  f"peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
        w.model.eval()
        with torch.no_grad():
            seq, m = batch()
            for i in range(3):
                torch.cuda.synchronize(); t = time.perf_counter()
                w.step(seq[:, :HIST], m)
                torch.cuda.synchronize()
                print(f"rollout step {i}: {time.perf_counter() - t:.2f}s", flush=True)
        return

    tag = "zero_shot" if a.steps == 0 and a.load is None else "finetuned"
    result = dict(model=tag, parameters=n_params, history_frames=HIST,
                  resample_floor=resample_floor(data["interp"], device))
    print(json.dumps(result), flush=True)
    history = []
    if a.load is not None:
        w.model.load_state_dict(torch.load(a.load, map_location="cpu", weights_only=True))
    if a.steps > 0:
        started = time.perf_counter()
        w.model.train()
        total = 0.0
        for step in range(a.steps):
            for _ in range(a.accum):
                loss = loss_of(*batch()) / a.accum
                loss.backward()
                total += loss.item()
            torch.nn.utils.clip_grad_norm_(w.model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            if (step + 1) % 25 == 0:
                line = dict(step=step + 1, loss=total / 25, lr=sched.get_last_lr()[0],
                            elapsed_s=round(time.perf_counter() - started))
                total = 0.0
                history.append(line)
                print(json.dumps(line), flush=True)
            if (step + 1) % 100 == 0 or step + 1 == a.steps:
                torch.save(w.model.state_dict(), a.out / "walrus-ft.pt")
        result.update(train_s=time.perf_counter() - started, steps=a.steps, accum=a.accum, lr=a.lr)
        del opt
        torch.cuda.empty_cache()
    for split in a.splits.split(","):
        cases = data[split][:a.limit] if split != "train" else data["train"][:min(a.limit or 8, 8)]
        mean, per_case, preds = evaluate(w, cases, device)
        result[split] = mean
        result[f"{split}_cases"] = [dict(id=c[2]["id"], **s) for c, s in zip(cases, per_case)]
        if split != "train":
            np.savez_compressed(a.out / f"pred-{tag}-{split}.npz", pred=np.array(preds),
                                ids=[c[2]["id"] for c in cases])
        print(json.dumps({split: mean}), flush=True)
        (a.out / f"result-{tag}-{a.splits.replace(',', '-')}.json").write_text(
            json.dumps(dict(result=result, history=history), indent=1))

if __name__ == "__main__":
    main()
