"""Autoregressive 3-D FNO on the dambreak-v2 volume fields (baseline for the Walrus fine-tune).

Input: the last two frames (20 ms apart) of volume fraction and liquid flux, the obstacle mask and
x/y/z coordinates. Output: the next frame as a residual. A test case is given its first
CONTEXT frames (100 ms) and rolled out to 2 s.

Options: --mass rescales the predicted liquid fraction to the total volume of the last context
frame after every step; --params adds the seven case parameters as constant input channels;
--unet adds a small 3-D U-Net that corrects the FNO output locally.

    python benchmarks/dataset/train_fno3d.py --data .temp/datasets/dambreak-v2 --out .temp/models/fno3d-v2
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from vol3d import CONTEXT, NX, NY, NZ, load, obstacle_mask, score

PARAMS = ["depth", "length", "obs_x", "obs_y", "obs_lx", "obs_ly", "obs_h"]
TRAIN_BOX = dict(depth=(0.30, 0.70), length=(0.80, 1.60), obs_x=(0.40, 1.30), obs_y=(0.25, 0.75),
                 obs_lx=(0.10, 0.30), obs_ly=(0.15, 0.50), obs_h=(0.08, 0.30))


def param_vector(p):
    """Case parameters scaled to [0, 1] over the training box (extrapolation cases go past 1)."""
    return np.array([(p[k] - TRAIN_BOX[k][0]) / (TRAIN_BOX[k][1] - TRAIN_BOX[k][0]) for k in PARAMS], "f4")


class LocalUNet(nn.Module):
    """Small 3-D U-Net that adds a local correction to the FNO output (fronts and free surface)."""

    def __init__(self, cin, width=16):
        super().__init__()
        conv = lambda i, o: nn.Sequential(nn.Conv3d(i, o, 3, padding=1), nn.GELU(), nn.Conv3d(o, o, 3, padding=1), nn.GELU())
        self.e1, self.e2, self.e3 = conv(cin, width), conv(width, 2 * width), conv(2 * width, 4 * width)
        self.d2, self.d1 = conv(6 * width, 2 * width), conv(3 * width, width)
        self.out = nn.Conv3d(width, 4, 1)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

    def forward(self, x):
        a = self.e1(x)
        b = self.e2(F.max_pool3d(a, 2))
        c = self.e3(F.max_pool3d(b, 2))
        b = self.d2(torch.cat([b, F.interpolate(c, size=b.shape[2:], mode="trilinear")], 1))
        a = self.d1(torch.cat([a, F.interpolate(b, size=a.shape[2:], mode="trilinear")], 1))
        return self.out(a)

FLUX_SCALE = 1.0  # m/s; flux is fraction x velocity, typically below 3 m/s


class SpectralConv3d(nn.Module):
    def __init__(self, cin, cout, modes):
        super().__init__()
        self.m = modes
        scale = 1 / (cin * cout)
        self.w = nn.ParameterList(nn.Parameter(scale * torch.randn(cin, cout, *modes, dtype=torch.cfloat))
                                  for _ in range(4))

    def forward(self, x):
        b, c, h, w, d = x.shape
        m1, m2, m3 = self.m
        xf = torch.fft.rfftn(x, dim=(-3, -2, -1))
        out = torch.zeros(b, self.w[0].shape[1], h, w, d // 2 + 1, dtype=torch.cfloat, device=x.device)
        mix = lambda a, k: torch.einsum("bixyz,ioxyz->boxyz", a, self.w[k])
        out[:, :, :m1, :m2, :m3] = mix(xf[:, :, :m1, :m2, :m3], 0)
        out[:, :, -m1:, :m2, :m3] = mix(xf[:, :, -m1:, :m2, :m3], 1)
        out[:, :, :m1, -m2:, :m3] = mix(xf[:, :, :m1, -m2:, :m3], 2)
        out[:, :, -m1:, -m2:, :m3] = mix(xf[:, :, -m1:, -m2:, :m3], 3)
        return torch.fft.irfftn(out, s=(h, w, d), dim=(-3, -2, -1))


class FNO3d(nn.Module):
    def __init__(self, width=32, modes=(16, 8, 8), layers=4, pad=4, mass=False, params=False, unet=False):
        super().__init__()
        self.pad = pad
        self.mass, self.params = mass, params
        cin = 4 + 4 + 1 + 3 + (len(PARAMS) if params else 0)
        self.lift = nn.Conv3d(cin, width, 1)
        self.unet = LocalUNet(cin) if unet else None
        self.spec = nn.ModuleList(SpectralConv3d(width, width, modes) for _ in range(layers))
        self.skip = nn.ModuleList(nn.Conv3d(width, width, 1) for _ in range(layers))
        self.proj = nn.Sequential(nn.Conv3d(width, 128, 1), nn.GELU(), nn.Conv3d(128, 4, 1))
        g = torch.meshgrid(*(torch.linspace(0, 1, n) for n in (NX, NY, NZ)), indexing="ij")
        self.register_buffer("grid", torch.stack(g)[None])

    def forward(self, prev, cur, mask, cond):
        """prev, cur: (B, 4, X, Y, Z); mask: (B, 1, X, Y, Z); cond: dict with ``volume`` (B,), the
        case's total liquid volume fraction sum, and ``params`` (B, 7)."""
        b = cur.shape[0]
        feats = [prev, cur, mask, self.grid.expand(b, -1, -1, -1, -1)]
        if self.params:
            feats.append(cond["params"][:, :, None, None, None].expand(-1, -1, NX, NY, NZ))
        inp = torch.cat(feats, 1)
        x = F.pad(self.lift(inp), (0, self.pad, 0, self.pad, 0, self.pad))
        for i, (s, k) in enumerate(zip(self.spec, self.skip)):
            x = s(x) + k(x)
            if i < len(self.spec) - 1:
                x = F.gelu(x)
        delta = self.proj(x[..., :NX, :NY, :NZ])
        if self.unet is not None:
            delta = delta + self.unet(inp)
        x = cur + delta
        frac = torch.clamp(x[:, :1], 0, 1) * (1 - mask)
        if self.mass:
            # Hard mass conservation: rescale the liquid fraction to the case's total volume,
            # then clamp again (cells pushed past 1 lose a little, which is rare).
            total = frac.sum((1, 2, 3, 4), keepdim=True).clamp_min(1e-6)
            frac = torch.clamp(frac * cond["volume"][:, None, None, None, None] / total, 0, 1)
        return torch.cat([frac, x[:, 1:] * (1 - mask)], 1)


def to_model(vol):
    v = vol.copy()
    v[:, 1:] /= FLUX_SCALE
    return v


def condition(start, p, device):
    """Conditioning known before the rollout: total liquid volume (from the last context frame)
    and the case parameters."""
    return dict(volume=start[-1:, 0].sum((1, 2, 3)).to(device),
                params=torch.from_numpy(param_vector(p)).to(device)[None])


def rollout(model, start, mask, steps, cond):
    """start: (2, 4, X, Y, Z) last two context frames -> (steps, 4, X, Y, Z)."""
    prev, cur = start[0][None], start[1][None]
    frames = []
    for _ in range(steps):
        nxt = model(prev, cur, mask, cond)
        frames.append(nxt[0])
        prev, cur = cur, nxt
    return torch.stack(frames)


def evaluate(model, cases, device):
    model.eval()
    scores, preds = [], []
    with torch.no_grad():
        for vol, depth, p in cases:
            v = torch.from_numpy(to_model(vol)).to(device)
            m = torch.from_numpy(obstacle_mask(p)).to(device)[None, None]
            start = v[CONTEXT - 2:CONTEXT]
            out = rollout(model, start, m, len(vol) - CONTEXT, condition(start, p, device)).cpu().numpy()
            pred = np.concatenate([vol[:CONTEXT], out * np.array([1, FLUX_SCALE, FLUX_SCALE, FLUX_SCALE],
                                                                "f4")[:, None, None, None]], 0)
            scores.append(score(pred, vol, depth))
            preds.append(pred.astype("f2"))
    model.train()
    return {k: float(np.mean([s[k] for s in scores])) for k in scores[0]}, scores, preds


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--extra", type=Path, action="append", default=[],
                    help="More training cases (e.g. a set chosen by active_loop.py); repeatable")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--unroll", type=int, default=4, help="Push-forward steps per training sample")
    ap.add_argument("--unroll-start", type=int, default=1, help="Unroll length at the first epoch; it grows "
                    "linearly to --unroll by the middle of training")
    ap.add_argument("--iters", type=int, help="Iterations per epoch (default: one pass over all frames)")
    ap.add_argument("--init", type=Path, help="Start from these weights (same options as this run)")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--mass", action="store_true", help="Conserve the total liquid volume exactly")
    ap.add_argument("--params", action="store_true", help="Feed the case parameters as input channels")
    ap.add_argument("--unet", action="store_true", help="Add a local U-Net correction to the FNO")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    device = "cuda"
    data = load(a.data)
    for folder in a.extra:
        data["train"] += load(folder)["train"]
    vol = torch.from_numpy(np.stack([to_model(c[0]) for c in data["train"]])).half().to(device)  # (N,T,4,X,Y,Z)
    mask = torch.from_numpy(np.stack([obstacle_mask(c[2]) for c in data["train"]])).to(device)[:, None]
    totals = vol[:, :, 0].float().sum((2, 3, 4)).mean(1)  # (N,) total liquid volume per case
    pvec = torch.from_numpy(np.stack([param_vector(c[2]) for c in data["train"]])).to(device)
    n, T = vol.shape[:2]
    model = FNO3d(mass=a.mass, params=a.params, unet=a.unet).to(device)
    if a.init:
        model.load_state_dict(torch.load(a.init, map_location=device))
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    iters_per_epoch = a.iters or n * (T - 1) // a.batch
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * iters_per_epoch)
    history = []
    started = time.perf_counter()
    for epoch in range(a.epochs):
        k = min(a.unroll, a.unroll_start + int(2 * epoch / a.epochs * (a.unroll - a.unroll_start + 1)))
        total = 0.0
        for _ in range(iters_per_epoch):
            ci = torch.randint(0, n, (a.batch,), device=device)
            t0 = torch.randint(1, T - k, (a.batch,), device=device)
            prev, cur = vol[ci, t0 - 1].float(), vol[ci, t0].float()
            m = mask[ci]
            cond = dict(volume=totals[ci], params=pvec[ci])
            loss = 0.0
            for j in range(k):
                pred = model(prev, cur, m, cond)
                loss = loss + F.mse_loss(pred, vol[ci, t0 + j + 1].float())
                prev, cur = cur, pred
            loss = loss / k
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            total += loss.item()
        line = dict(epoch=epoch, unroll=k, loss=total / iters_per_epoch, elapsed_s=round(time.perf_counter() - started))
        if epoch % 5 == 4 or epoch == a.epochs - 1:
            line["interp"] = evaluate(model, data["interp"], device)[0]
        history.append(line)
        print(json.dumps(line), flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), a.out / "fno3d.pt")
    result = dict(train_s=time.perf_counter() - started, epochs=a.epochs, unroll=a.unroll,
                  unroll_start=a.unroll_start, extra=[str(f) for f in a.extra], train_cases=n, init=str(a.init) if a.init else None,
                  mass=a.mass, params=a.params, unet=a.unet,
                  parameters=sum(p.numel() for p in model.parameters()))
    for split in ("train", "interp", "extrap"):
        cases = data[split] if split != "train" else data["train"][:16]
        mean, per_case, preds = evaluate(model, cases, device)
        result[split] = mean
        result[f"{split}_cases"] = [dict(id=c[2]["id"], **s) for c, s in zip(cases, per_case)]
        if split != "train":
            np.savez_compressed(a.out / f"pred-{split}.npz", pred=np.array(preds), ids=[c[2]["id"] for c in cases])
    vol0, _, p0 = data["interp"][0]
    v = torch.from_numpy(to_model(vol0)).to(device)
    m = torch.from_numpy(obstacle_mask(p0)).to(device)[None, None]
    cond = condition(v[CONTEXT - 2:CONTEXT], p0, device)
    with torch.no_grad():
        rollout(model, v[CONTEXT - 2:CONTEXT], m, len(vol0) - CONTEXT, cond)
        torch.cuda.synchronize()
        tick = time.perf_counter()
        rollout(model, v[CONTEXT - 2:CONTEXT], m, len(vol0) - CONTEXT, cond)
        torch.cuda.synchronize()
    result["rollout_s"] = time.perf_counter() - tick
    (a.out / "result.json").write_text(json.dumps(dict(result=result, history=history), indent=1))
    print(json.dumps({k: v for k, v in result.items() if not k.endswith("_cases")}, indent=1))


if __name__ == "__main__":
    main()
