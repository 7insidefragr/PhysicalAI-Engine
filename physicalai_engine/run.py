"""Run a trajectory and record probe features, predictions and wall time."""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import taichi as ti

from .solver import Tank
from .surface import PROBES, predict, read_model, sample_surface


def simulate(backend, spacing, height, duration, interval, output, model_path=None, training=False):
    if not all(math.isfinite(v) and v > 0 for v in (spacing, height, duration, interval)):
        raise ValueError("All lengths and times must be finite and positive")
    if not 0.01 <= spacing <= 0.10 or not 0.1 <= height <= 0.9:
        raise ValueError("Supported spacings are 0.01–0.10 m and fill heights 0.1–0.9 m")
    frames = round(duration / interval)
    if frames < 1 or not math.isclose(frames * interval, duration):
        raise ValueError("Duration must be a positive multiple of the frame interval")
    started = time.perf_counter()
    model = read_model(model_path) if model_path else None
    if model and not np.isclose(model["spacing"], spacing):
        raise ValueError("Model trained for a different particle spacing")
    ti.init(arch=getattr(ti, backend), default_fp=ti.f32, enable_fallback=False)
    per_frame = math.ceil(interval / (0.24 * spacing / (28 + math.sqrt(2 * 9.81 * height))))
    dt = interval / per_frame
    tank = Tank(spacing, height, dt)
    probes = PROBES if training else PROBES[:2]
    records, output_height = [], []
    model_seconds = 0.
    for frame in range(frames + 1):
        if frame:
            for _ in range(per_frame):
                tank.step()
        points = tank.x.to_numpy()[:tank.nwater]
        features = sample_surface(points, spacing, tank.volume, probes)
        records.append(features)
        tick = time.perf_counter()
        output_height.append(predict(features, model) if model else features[:, 0])
        model_seconds += time.perf_counter() - tick
    ti.sync()
    seconds = time.perf_counter() - started
    output = Path(output)
    output.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(output, features=records, water_level=output_height, time=np.arange(frames+1)*interval,
                        probes=probes, spacing=spacing, height=height, dt=dt, steps=frames*per_frame,
                        seconds=seconds, model_seconds=model_seconds, backend=backend,
                        nwater=tank.nwater, model=Path(model_path).name if model else "off")
    print(json.dumps(dict(seconds=seconds, fluid_particles=tank.nwater, steps=frames*per_frame)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--spacing", type=float, default=.055)
    p.add_argument("--height", type=float, default=.55)
    p.add_argument("--duration", type=float, default=2.)
    p.add_argument("--interval", type=float, default=.025)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--model", help="JSON checkpoint. Omit for the plain kernel baseline.")
    p.add_argument("--training", action="store_true", help="Sample the additional training probes")
    a = p.parse_args()
    simulate(a.backend, a.spacing, a.height, a.duration, a.interval, a.out, a.model, a.training)


if __name__ == "__main__":
    main()
