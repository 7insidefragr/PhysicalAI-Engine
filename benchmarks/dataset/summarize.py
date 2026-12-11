"""Dataset statistics and a parametric baseline (kernel ridge on PCA coefficients).

The baseline maps the 7 scene parameters straight to the whole water-depth movie and to
the obstacle force history. It is the floor any learned simulator has to beat.
"""
import argparse
import json
from pathlib import Path

import numpy as np

KEYS = ["depth", "length", "obs_x", "obs_y", "obs_lx", "obs_ly", "obs_h"]


def smooth(y, n=10):
    k = np.ones(n) / n
    return np.apply_along_axis(lambda c: np.convolve(np.pad(c, (n // 2, n - 1 - n // 2), mode="edge"), k, "valid"), 0, y)


def load(folder):
    cases = []
    for f in sorted(folder.glob("case-*.npz")):
        d = np.load(f)
        meta, params = json.loads(str(d["meta"])), json.loads(str(d["params"]))
        if meta["status"] != "ok":
            cases.append(dict(params=params, meta=meta))
            continue
        force = smooth(d["force"].astype(float))
        cases.append(dict(params=params, meta=meta, hm=d["heightmap"].astype(np.float32),
                          fx=force[:, 0], fmag=np.linalg.norm(force, axis=1)))
    return cases


class KernelRidgePCA:
    def __init__(self, components=24, gamma=1.0, ridge=1e-3):
        self.k, self.gamma, self.ridge = components, gamma, ridge

    def fit(self, p, y):
        self.lo, self.hi = p.min(0), p.max(0)
        x = self._x(p)
        self.mean = y.mean(0)
        u, s, vt = np.linalg.svd(y - self.mean, full_matrices=False)
        self.basis = vt[:self.k]
        coef = (y - self.mean) @ self.basis.T
        self.x = x
        kxx = self._kernel(x, x)
        self.alpha = np.linalg.solve(kxx + self.ridge * np.eye(len(x)), coef)
        return self

    def _x(self, p):
        return (p - self.lo) / np.maximum(self.hi - self.lo, 1e-9)

    def _kernel(self, a, b):
        d2 = ((a[:, None] - b[None]) ** 2).sum(-1)
        return np.exp(-self.gamma * d2)

    def predict(self, p):
        return self.mean + self._kernel(self._x(p), self.x) @ self.alpha @ self.basis


def nearest(p_train, y_train, p):
    lo, hi = p_train.min(0), p_train.max(0)
    z = lambda q: (q - lo) / (hi - lo)
    d = ((z(p)[:, None] - z(p_train)[None]) ** 2).sum(-1)
    return y_train[d.argmin(1)]


def rel_l2(pred, true):
    return float(np.mean(np.linalg.norm(pred - true, axis=1) / np.linalg.norm(true, axis=1)))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    a = ap.parse_args()
    cases = load(a.folder)
    ok = [c for c in cases if "hm" in c]
    bad = [c for c in cases if "hm" not in c]
    report = dict(cases=len(cases), ok=len(ok), failed=[(c["params"]["id"], c["meta"]["status"]) for c in bad])
    for split in ("train", "interp", "extrap"):
        s = [c for c in ok if c["params"]["split"] == split]
        if s:
            n = np.array([c["meta"]["fluid_particles"] for c in s])
            t = np.array([c["meta"]["wall_s"] for c in s])
            peak = np.array([np.abs(c["fx"]).max() for c in s])
            report[split] = dict(count=len(s), particles_min=int(n.min()), particles_max=int(n.max()),
                                 wall_s_mean=float(t.mean()), wall_s_total=float(t.sum()),
                                 peak_force_N_min=float(peak.min()), peak_force_N_max=float(peak.max()))
    # Volume conservation from the depth map.
    cell = 3.22 / 64 * 1.0 / 20
    drift = [abs(c["hm"][-1].sum() - c["hm"][0].sum()) / c["hm"][0].sum() for c in ok]
    report["volume_drift_max"] = float(max(drift)) if drift else None
    train = [c for c in ok if c["params"]["split"] == "train"]
    if len(train) >= 10:
        P = lambda cs: np.array([[c["params"][k] for k in KEYS] for c in cs])
        H = lambda cs: np.array([c["hm"].reshape(-1) for c in cs])
        F = lambda cs: np.array([c["fx"] for c in cs])
        hm_model = KernelRidgePCA(components=min(24, len(train) - 1), gamma=2.0).fit(P(train), H(train))
        f_model = KernelRidgePCA(components=min(16, len(train) - 1), gamma=2.0).fit(P(train), F(train))
        for split in ("interp", "extrap"):
            s = [c for c in ok if c["params"]["split"] == split]
            if not s:
                continue
            ph, pf = hm_model.predict(P(s)), f_model.predict(P(s))
            nh, nf = nearest(P(train), H(train), P(s)), nearest(P(train), F(train), P(s))
            true_peak = np.abs(F(s)).max(1)
            report[f"baseline_{split}"] = dict(
                depth_movie_rel_l2_kernel_ridge=rel_l2(ph, H(s)),
                depth_movie_rel_l2_nearest_case=rel_l2(nh, H(s)),
                force_rel_l2_kernel_ridge=rel_l2(pf, F(s)),
                force_rel_l2_nearest_case=rel_l2(nf, F(s)),
                peak_force_rel_err_kernel_ridge=float(np.mean(np.abs(np.abs(pf).max(1) - true_peak) / true_peak)),
                peak_force_rel_err_nearest_case=float(np.mean(np.abs(np.abs(nf).max(1) - true_peak) / true_peak)))
    (a.folder / "summary.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
