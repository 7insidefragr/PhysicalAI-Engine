"""Validate, plan and run a scene spec; write machine-readable results."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from . import spec as specmod
from .spec import SceneError, issue
from .trajectory_io import ParticleWriter

RESULTS_VERSION = "1.0"


def validate(source, plan=True, base_dir=None):
    """Full validation report. Never raises for a bad scene: errors are returned as issues.

    Returns ``{"valid": bool, "errors": [...], "warnings": [...], "plan": {...} | None, "normalized": {...}}``.
    ``plan=True`` also loads geometry and generates particles, which catches geometry problems.
    """
    spec, issues, base = specmod.check(source, base_dir)
    report = dict(valid=False, errors=[], warnings=[], plan=None, normalized=spec)
    if spec is not None and not specmod.has_errors(issues) and plan:
        try:
            from .particles import build
            built = build(spec, base)
            issues += built.warnings
            report["plan"] = built.plan()
        except SceneError as error:
            issues += error.issues
        except ImportError as error:
            issues.append(issue("", "dependency_missing", str(error),
                                "Install the scene extra: pip install 'physicalai-engine[scene]'."))
    report["errors"] = [i for i in issues if i["severity"] == "error"]
    report["warnings"] = [i for i in issues if i["severity"] != "error"]
    report["valid"] = not report["errors"]
    return report


def _init_taichi(backend):
    import taichi as ti
    if backend == "cpu":
        ti.init(arch=ti.cpu, default_fp=ti.f32)
    elif backend == "cuda":
        ti.init(arch=ti.cuda, default_fp=ti.f32, enable_fallback=False)
    else:
        try:
            ti.init(arch=ti.cuda, default_fp=ti.f32, enable_fallback=False)
        except Exception:
            ti.init(arch=ti.cpu, default_fp=ti.f32)
    arch = ti.lang.impl.current_cfg().arch
    return "cuda" if arch == ti.cuda else "cpu"


def _pressure_at(tree, points, pressure, probes, spacing):
    """Shepard-normalized cubic-kernel interpolation of particle pressure at probe points."""
    h = 2 * spacing
    out = np.zeros(len(probes))
    if tree is None:
        return out
    for k, neighbours in enumerate(tree.query_ball_point(probes, h)):
        if not neighbours:
            continue
        q = np.linalg.norm(points[neighbours] - probes[k], axis=1) / h
        w = np.where(q <= 0.5, 6 * q ** 3 - 6 * q ** 2 + 1, 2 * np.maximum(1 - q, 0) ** 3)
        if w.sum() > 0:
            out[k] = float((w * pressure[neighbours]).sum() / w.sum())
    return out


def run(source, out_dir, backend=None, progress=None, base_dir=None):
    """Run a scene and write ``results.json`` (+ optional NPZ files) into ``out_dir``.

    Raises SceneError if the scene is invalid. Returns the results dictionary.
    """
    from scipy.spatial import cKDTree
    from ..surface import sample_surface
    from .particles import build

    spec, issues, base = specmod.check(source, base_dir)
    if spec is None or specmod.has_errors(issues):
        raise SceneError(issues)
    built = build(spec, base)
    warnings = [i for i in issues if i["severity"] != "error"] + built.warnings
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    sim, outputs = spec["simulation"], spec["outputs"]
    arch = _init_taichi(backend or sim["backend"])
    import taichi as ti
    from .solver import SceneTank

    started = time.perf_counter()
    tank = SceneTank(built)
    tank.track_forces = bool(outputs.get("forces"))
    frames = specmod.frame_count(spec)
    times = np.arange(frames + 1) * sim["output_interval"]
    s = built.spacing
    zmin = float(spec["domain"]["min"][2])
    gauges = outputs.get("wave_gauges", [])
    gauge_xy = np.array([[g["x"], g["y"]] for g in gauges]).reshape(-1, 2)
    probes = outputs.get("pressure_probes", [])
    probe_xyz = np.array([p["position"] for p in probes], float).reshape(-1, 3)
    forces = outputs.get("forces", [])
    body_index = {ident: k for k, ident in enumerate(built.body_ids)}
    fs = outputs.get("free_surface", {})
    hm = fs.get("height_map")
    if hm:
        lo2 = np.asarray(hm.get("min", spec["domain"]["min"][:2]), float)
        hi2 = np.asarray(hm.get("max", spec["domain"]["max"][:2]), float)
        gx = np.arange(lo2[0] + hm["resolution"] / 2, hi2[0], hm["resolution"])
        gy = np.arange(lo2[1] + hm["resolution"] / 2, hi2[1], hm["resolution"])
        grid = np.stack(np.meshgrid(gx, gy, indexing="xy"), -1).reshape(-1, 2)
        height_maps = []

    elev, press, force_series, volume = [], [], [], []
    writer = ParticleWriter(out / "free_surface.npz", times, s) if fs.get("particles") else None
    completed = False
    try:
        for frame in range(frames + 1):
            if frame:
                tank.force.fill(0)
                for _ in range(built.steps_per_frame):
                    tank.step()
            points, pressure, volumes = tank.fluid_state()
            if not np.isfinite(points).all():
                raise SceneError([issue("/simulation", "simulation_unstable",
                                        f"Particle positions became non-finite at t = {times[frame]:.4g} s",
                                        "Lower simulation.cfl (e.g. 0.15), raise fluid.material.speed_of_sound, or "
                                        "refine particle_spacing near fast flow.")])
            shifted = points - [0, 0, zmin]
            if len(gauges):
                h = sample_surface(shifted, s, tank.volume, gauge_xy)[:, 0] if len(points) else np.zeros(len(gauges))
                elev.append(h)
            if len(probes):
                tree = cKDTree(points) if len(points) else None
                press.append(_pressure_at(tree, points, pressure, probe_xyz, s))
            if forces:
                f = tank.force.to_numpy() / (built.steps_per_frame if frame else 1)
                force_series.append(f if frame else np.zeros_like(f))
            volume.append(float(volumes.sum()))
            if hm:
                height_maps.append(sample_surface(shifted, s, tank.volume, grid)[:, 0].reshape(len(gy), len(gx))
                                   if len(points) else np.zeros((len(gy), len(gx))))
            if writer:
                writer.write(frame, points)
            if progress:
                progress(frame, frames)
        ti.sync()
        completed = True
    finally:
        if writer:
            writer.close(keep=completed)
    wall = time.perf_counter() - started

    def summary(values):
        values = np.asarray(values)
        k = int(np.argmax(values))
        return dict(max=round(float(values[k]), 6), time_of_max_s=round(float(times[k]), 6),
                    min=round(float(values.min()), 6), final=round(float(values[-1]), 6))

    results = dict(results_version=RESULTS_VERSION, spec_version=spec["spec_version"], name=spec["name"],
                   status="completed", backend=arch, wall_time_s=round(wall, 3), plan=built.plan(),
                   time_s=np.round(times, 9).tolist(), warnings=warnings, files={})
    if gauges:
        elev = np.asarray(elev)
        results["wave_gauges"] = {
            g["id"]: dict(x=g["x"], y=g["y"], elevation_m=np.round(elev[:, k] + zmin, 6).tolist(),
                          depth_m=np.round(elev[:, k], 6).tolist(), summary_depth_m=summary(elev[:, k]))
            for k, g in enumerate(gauges)}
    if probes:
        press = np.asarray(press)
        results["pressure_probes"] = {
            p["id"]: dict(position=p["position"], pressure_pa=np.round(press[:, k], 3).tolist(),
                          summary_pa=summary(press[:, k])) for k, p in enumerate(probes)}
    if forces:
        series = np.asarray(force_series)
        results["forces"] = {}
        for f in forces:
            vec = series[:, body_index[f["geometry"]]]
            mag = np.linalg.norm(vec, axis=1)
            results["forces"][f["id"]] = dict(geometry=f["geometry"], force_n=np.round(vec, 4).tolist(),
                                              magnitude_n=np.round(mag, 4).tolist(), summary_magnitude_n=summary(mag),
                                              note="Mean over each output interval of the pressure force from the "
                                                   "liquid on the body; hydrostatic load included.")
    if outputs.get("fluid_volume", True):
        results["fluid_volume_m3"] = np.round(volume, 9).tolist()
    if writer:
        results["files"]["free_surface_particles"] = "free_surface.npz"
    if hm:
        np.savez_compressed(out / "height_map.npz", time=times, x=gx, y=gy,
                            elevation=np.asarray(height_maps) + zmin, depth=np.asarray(height_maps))
        results["files"]["height_map"] = "height_map.npz"
    (out / "scene.resolved.json").write_text(json.dumps(spec, indent=2), encoding="utf-8")
    results["files"]["resolved_scene"] = "scene.resolved.json"
    results["files"]["results"] = "results.json"
    (out / "results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    return results

