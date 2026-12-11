"""Autoregressive FNO on the dambreak-v1 water-depth maps.

Input: the last two depth maps (20 ms apart), the obstacle height map and x/y coordinates.
Output: the next depth map (20 ms later), as a residual. A test case is rolled out from
t = 0 for 2 s using only its initial depth map and obstacle, and compared with DFSPH.

    python benchmarks/dataset/train_fno.py --data .temp/datasets/dambreak-v1 --out .temp/models/fno-v1
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

NX, NY, L, W = 64, 20, 3.22, 1.0
STRIDE = 2  # depth maps are stored every 10 ms; the model steps 20 ms
SCALE = 0.8  # metres


def obstacle_map(p):
    xc = (np.arange(NX) + 0.5) * L / NX
    yc = (np.arange(NY) + 0.5) * W / NY
    inx = np.abs(xc - p["obs_x"]) <= p["obs_lx"] / 2 + L / NX / 2
    iny = np.abs(yc - p["obs_y"]) <= p["obs_ly"] / 2 + W / NY / 2
    return (inx[:, None] & iny[None, :]) * p["obs_h"]


def load(folder):
    out = {"train": [], "interp": [], "extrap": []}
    for f in sorted(Path(folder).glob("case-*.npz")):
        d = np.load(f)
        p = json.loads(str(d["params"]))
        if json.loads(str(d["meta"]))["status"] != "ok":
            continue
        hm = d["heightmap"].astype(np.float32)[::STRIDE] / SCALE  # (101, 64, 20)
        out[p["split"]].append((hm, (obstacle_map(p) / SCALE).astype(np.float32), p))
    return out


class SpectralConv(nn.Module):
    def __init__(self, cin, cout, m1, m2):
        super().__init__()
        self.m1, self.m2 = m1, m2
        scale = 1 / (cin * cout)
        self.w1 = nn.Parameter(scale * torch.randn(cin, cout, m1, m2, dtype=torch.cfloat))
        self.w2 = nn.Parameter(scale * torch.randn(cin, cout, m1, m2, dtype=torch.cfloat))

    def forward(self, x):
        b, c, h, w = x.shape
        xf = torch.fft.rfft2(x)
        out = torch.zeros(b, self.w1.shape[1], h, w // 2 + 1, dtype=torch.cfloat, device=x.device)
        out[:, :, :self.m1, :self.m2] = torch.einsum("bixy,ioxy->boxy", xf[:, :, :self.m1, :self.m2], self.w1)
        out[:, :, -self.m1:, :self.m2] = torch.einsum("bixy,ioxy->boxy", xf[:, :, -self.m1:, :self.m2], self.w2)
        return torch.fft.irfft2(out, s=(h, w))


class FNO(nn.Module):
    def __init__(self, cin=5, width=64, modes=(20, 10), layers=4, pad=8):
        super().__init__()
        self.pad = pad
        self.lift = nn.Conv2d(cin, width, 1)
        self.spec = nn.ModuleList(SpectralConv(width, width, *modes) for _ in range(layers))
        self.skip = nn.ModuleList(nn.Conv2d(width, width, 1) for _ in range(layers))
        self.proj = nn.Sequential(nn.Conv2d(width, 128, 1), nn.GELU(), nn.Conv2d(128, 1, 1))

    def forward(self, prev, cur, obs):
        b = cur.shape[0]
        gx = torch.linspace(0, 1, NX, device=cur.device)[None, None, :, None].expand(b, 1, NX, NY)
        gy = torch.linspace(0, 1, NY, device=cur.device)[None, None, None, :].expand(b, 1, NX, NY)
        x = torch.cat([prev[:, None], cur[:, None], obs[:, None], gx, gy], 1)
        x = F.pad(self.lift(x), (0, self.pad, 0, self.pad))
        for i, (s, k) in enumerate(zip(self.spec, self.skip)):
            x = s(x) + k(x)
            if i < len(self.spec) - 1:
                x = F.gelu(x)
        x = self.proj(x[..., :NX, :NY])[:, 0]
        return torch.relu(cur + x)  # water depth is non-negative


def rollout(model, hm0, obs, steps):
    prev = cur = hm0
    frames = [hm0]
    for _ in range(steps):
        nxt = model(prev, cur, obs)
        frames.append(nxt)
        prev, cur = cur, nxt
    return torch.stack(frames, 1)


def evaluate(model, cases, device):
    model.eval()
    errs, peak_errs = [], []
    preds = []
    with torch.no_grad():
        for hm, obs, p in cases:
            h = torch.from_numpy(hm).to(device)
            o = torch.from_numpy(obs).to(device)[None]
            pred = rollout(model, h[0][None], o, len(hm) - 1)[0].cpu().numpy()
            preds.append(pred)
            errs.append(np.linalg.norm(pred - hm) / np.linalg.norm(hm))
    model.train()
    return float(np.mean(errs)), preds


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--unroll", type=int, default=6, help="Push-forward steps per training sample")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    device = "cuda"
    data = load(a.data)
    hm = torch.from_numpy(np.stack([c[0] for c in data["train"]])).to(device)   # (N, T, X, Y)
    obs = torch.from_numpy(np.stack([c[1] for c in data["train"]])).to(device)  # (N, X, Y)
    n, T = hm.shape[:2]
    model = FNO().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    iters_per_epoch = n * (T - 1) // a.batch
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * iters_per_epoch)
    history = []
    started = time.perf_counter()
    for epoch in range(a.epochs):
        # Curriculum: unroll length grows from 1 to a.unroll over the first half of training.
        k = 1 + min(a.unroll - 1, int(2 * epoch / a.epochs * a.unroll))
        total = 0.0
        for _ in range(iters_per_epoch):
            ci = torch.randint(0, n, (a.batch,), device=device)
            t0 = torch.randint(0, T - k, (a.batch,), device=device)
            prev = hm[ci, torch.clamp(t0 - 1, min=0)]
            cur = hm[ci, t0]
            o = obs[ci]
            loss = 0.0
            for j in range(k):
                pred = model(prev, cur, o)
                target = hm[ci, t0 + j + 1]
                loss = loss + F.mse_loss(pred, target)
                prev, cur = cur, pred
            loss = loss / k
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            total += loss.item()
        line = dict(epoch=epoch, unroll=k, loss=total / iters_per_epoch, elapsed_s=round(time.perf_counter() - started))
        if epoch % 10 == 9 or epoch == a.epochs - 1:
            line["interp_rollout_rel_l2"], _ = evaluate(model, data["interp"], device)
        history.append(line)
        print(json.dumps(line), flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), a.out / "fno.pt")
    result = dict(train_s=time.perf_counter() - started, epochs=a.epochs, unroll=a.unroll,
                  parameters=sum(p.numel() for p in model.parameters()))
    for split in ("train", "interp", "extrap"):
        cases = data[split] if split != "train" else data["train"][:16]
        err, preds = evaluate(model, cases, device)
        result[f"{split}_rollout_rel_l2"] = err
        if split != "train":
            np.savez_compressed(a.out / f"pred-{split}.npz", pred=np.array(preds) * SCALE,
                                ids=[c[2]["id"] for c in cases])
    # Inference speed: one full 2 s rollout.
    hm0 = torch.from_numpy(data["interp"][0][0][0]).to(device)[None]
    o = torch.from_numpy(data["interp"][0][1]).to(device)[None]
    with torch.no_grad():
        rollout(model, hm0, o, 100)
        torch.cuda.synchronize()
        tick = time.perf_counter()
        for _ in range(10):
            rollout(model, hm0, o, 100)
        torch.cuda.synchronize()
    result["rollout_2s_ms"] = (time.perf_counter() - tick) / 10 * 1000
    (a.out / "result.json").write_text(json.dumps(dict(result=result, history=history), indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
