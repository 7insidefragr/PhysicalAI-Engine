"""Run a frozen splash case or calibrate its global isosurface threshold offline."""

import argparse
import csv
import hashlib
import json
import sqlite3
from contextlib import ExitStack, closing
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy import ndimage

from .detail import AXES, IMPACT, PITCH, SHAPE, load_model, occupancy, reconstruct
from .impact import Frame, arrival_history, diagnose_phase, particle_support
from .splash_evidence import Camera, score_image
from .trajectory import Trajectory


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def table(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=list(dict.fromkeys(k for r in rows for k in r)), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)


def policy_at(state):
    db = state / "policies.sqlite3"
    if db.is_file():
        with closing(sqlite3.connect(db)) as conn:
            if conn.execute("SELECT 1 FROM sqlite_master WHERE name='versions'").fetchone():
                row = conn.execute(
                    "SELECT policy FROM versions ORDER BY rowid DESC LIMIT 1"
                ).fetchone()
                if row:
                    return json.loads(row[0])
    return read(Path(__file__).with_name("splash_policy.json"))


def promote(state, before, level, audit):
    """Append the policy and its evidence atomically while holding the write transaction."""
    state.mkdir(parents=True, exist_ok=True)
    version = hashlib.sha256(
        json.dumps([before["version"], level, audit], sort_keys=True).encode()
    ).hexdigest()[:16]
    updated = dict(before, version=version, level=level, parent=before["version"])
    with closing(sqlite3.connect(state / "policies.sqlite3", timeout=30)) as conn, conn:
        conn.execute("BEGIN IMMEDIATE")
        conn.execute(
            "CREATE TABLE IF NOT EXISTS versions (version TEXT UNIQUE, policy TEXT, audit TEXT)"
        )
        row = conn.execute("SELECT policy FROM versions ORDER BY rowid DESC LIMIT 1").fetchone()
        current = (
            json.loads(row[0]) if row else read(Path(__file__).with_name("splash_policy.json"))
        )
        if current != before:
            raise RuntimeError("Policy changed during calibration; rerun against the new baseline")
        conn.execute(
            "INSERT INTO versions VALUES (?, ?, ?)",
            (version, json.dumps(updated), json.dumps(audit)),
        )
    return updated


def prepare(case, folder, out, kind, times):
    if kind in case:
        path = folder / case[kind]
        return path, {"source": "reused", "solve_s": 0.0, "frame_compression_s": 0.0}
    from .run import simulate

    path, probes = out / (kind + ".npz"), out / (kind + "-probes.npz")
    simulate(
        case["backend"],
        case[kind + "_spacing"],
        case["height"],
        float(times[-1]),
        case["interval"],
        probes,
        trajectory=path,
    )
    with np.load(probes) as stats:
        return path, {
            "source": "generated",
            "solve_s": float(stats["step_and_readback_s"]),
            "frame_compression_s": float(stats["frame_compression_s"]),
            "simulation_total_s": float(stats["seconds"]),
        }


def indices(tr, times):
    result = []
    for t in times:
        hits = np.flatnonzero(np.isclose(tr.time, t, rtol=0, atol=1e-8))
        if len(hits) != 1:
            raise ValueError(f"Missing replay sample at {t:.6f} s")
        result.append(int(hits[0]))
    return result


def overlap(row, wet, reference):
    for key, region in (("tank", np.s_[:]), ("impact", IMPACT)):
        a, b = wet[region], reference[region]
        row[key + "_intersection"] = int((a & b).sum())
        row[key + "_union"] = int((a | b).sum())


def summarize(rows):
    summary = {}
    for key in ("tank", "impact"):
        union = sum(r.get(key + "_union", 0) for r in rows)
        summary[key + "_iou"] = (
            sum(r.get(key + "_intersection", 0) for r in rows) / union if union else None
        )
    for key in ("tongue_recall", "bridge", "droplet_recall", "gap_fill", "visible_tongue_support"):
        values = [r[key] for r in rows if r.get(key) is not None]
        summary[key] = float(np.mean(values)) if values else None
        summary[key + "_frames"] = len(values)
    return summary


def evaluate(path, policy, levels, out, *, search=False):
    case = read(path)
    out.mkdir(parents=True, exist_ok=False)
    if (
        case["geometry"] != policy["geometry"]
        or not policy["depth_range"][0] <= case["height"] <= policy["depth_range"][1]
        or case["coarse_spacing"] != policy["coarse_spacing"]
        or case.get("fine_spacing", policy["fine_spacing"]) != policy["fine_spacing"]
    ):
        result = dict(
            case=case["id"],
            height=case["height"],
            backend=case["backend"],
            status="out_of_scope",
            policy=policy["version"],
            reason="geometry, depth or spacing outside configured scope",
        )
        write(out / "report.json", result)
        return result, []
    model_path = path.parent / case["model"]
    if digest(model_path) != policy["model_sha256"]:
        raise ValueError("Frozen model checksum mismatch")
    model = load_model(model_path, case["coarse_spacing"])
    lo, hi = case["window"]
    dt = case["interval"]
    if dt <= 0 or not 0 <= lo <= hi or not all(np.isclose(t / dt, round(t / dt)) for t in (lo, hi)):
        raise ValueError("Window must lie on the output grid")
    times = np.arange(round(lo / dt), round(hi / dt) + 1) * dt
    reference = read(path.parent / case["observations"]) if case.get("observations") else None
    camera = None
    if reference:
        if (
            reference["height"] != case["height"]
            or reference["geometry"] != case["geometry"]
            or reference["source_kind"] != "laboratory_video"
            or reference["registration"] not in {"provisional", "verified"}
            or not 0 <= reference["time_tolerance"] < dt / 2
        ):
            raise ValueError("Observation does not match the case or registration protocol")
        camera = Camera(reference, times)
    timing = dict(reconstruction_s=0.0, diagnosis_s=0.0, video_render_s=0.0)
    hashes, rows, export = {}, [], []
    impact_frames, coarse_counts = [], []
    phase = None
    with ExitStack() as stack:

        def load(kind):
            infile, timing[kind] = prepare(case, path.parent, out, kind, times)
            tr = stack.enter_context(Trajectory(infile))
            if (
                not np.isclose(tr.height, case["height"])
                or not np.isclose(tr.spacing, case[kind + "_spacing"])
                or str(tr.data["backend"]) != case["backend"]
            ):
                raise ValueError(f"{kind} trajectory metadata disagrees with {path.name}")
            hashes[kind] = digest(infile)
            return tr, indices(tr, times)

        coarse, ci = load("coarse")
        fine = None
        if case.get("fine_spacing"):
            fine, fi = load("fine")
        if search and fine is None:
            raise ValueError("Offline calibration needs an independent fine reference")
        for i, t in enumerate(times):
            tick = perf_counter()
            points = coarse.frame(ci[i])
            base = occupancy(points, coarse.spacing, coarse.volume)
            predicted = reconstruct(base, model)
            fine_points = fine.frame(fi[i]) if fine else None
            target = occupancy(fine_points, fine.spacing, fine.volume) if fine else None
            truth = target >= policy["reference_level"] if fine else None
            timing["reconstruction_s"] += perf_counter() - tick
            tick = perf_counter()
            if not search:
                export.append(np.packbits(predicted >= policy["level"]))
                if fine:
                    counts = {}
                    overlap(counts, base >= policy["level"], truth)
                    coarse_counts.append(counts)
                    impact_frames.append(
                        Frame.from_fields(
                            base,
                            predicted,
                            truth,
                            policy["level"],
                            particle_support(points, coarse.volume),
                            particle_support(fine_points, fine.volume),
                        )
                    )
            for level in levels:
                fields = {"corrected": predicted}
                if search:
                    fields["fine"] = target
                for source, field in fields.items():
                    wet = field >= level
                    row = dict(time_s=round(float(t), 8), level=level, source=source)
                    components, n = ndimage.label(wet)
                    main = (
                        components == np.bincount(components.ravel())[1:].argmax() + 1 if n else wet
                    )
                    tip = np.where(main & IMPACT)[2]
                    row["connected_tip_m"] = float(AXES[2][tip.max()]) if tip.size else None
                    row["high_attached_voxels"] = int(
                        np.sum((main & IMPACT)[:, :, AXES[2] >= 0.30])
                    )
                    if truth is not None:
                        overlap(row, wet, truth)
                    if camera and i in camera.labels:
                        ann, labels, unknown = camera.labels[i]
                        projected = camera.project(wet)
                        row.update(score_image(projected, labels, unknown))
                        row.update(movie_frame=ann["movie_frame"], observed_time_s=ann["time_s"])
                    rows.append(row)
            timing["diagnosis_s"] += perf_counter() - tick
        if impact_frames:
            tick = perf_counter()
            histories = [arrival_history(tr, dt, times[-1]) for tr in (coarse, fine)]
            phase, phase_rows = diagnose_phase(
                times, impact_frames, *histories, dt, policy["case_gates"]
            )
            table(out / "impact-frames.csv", phase_rows)
            if all(h is not None for h in histories):
                table(
                    out / "arrival.csv",
                    [
                        dict(time_s=round(j * dt, 8), coarse_litres=c, fine_litres=f)
                        for j, (c, f) in enumerate(zip(*histories))
                    ],
                )
            timing["impact_diagnosis_s"] = perf_counter() - tick
    if export:
        np.savez_compressed(
            out / "prediction.npz",
            time=times,
            wet_bits=export,
            shape=SHAPE,
            pitch=PITCH,
            level=policy["level"],
            policy=policy["version"],
        )
    summaries = {
        str(level): {
            source: summarize([r for r in rows if r["level"] == level and r["source"] == source])
            for source in (("fine", "corrected") if search else ("corrected",))
        }
        for level in levels
    }
    current = summaries[str(policy["level"])]["corrected"]
    physical = "insufficient_evidence"
    if (
        camera
        and reference["registration"] == "verified"
        and current["bridge_frames"]
        and current["tongue_recall_frames"]
    ):
        physical = "observations_available"
    result = dict(
        case=case["id"],
        height=case["height"],
        backend=case["backend"],
        geometry=case["geometry"],
        status="evaluated",
        policy=policy["version"],
        physical=physical,
        frames=len(times),
        observed_frames=len(camera.labels) if camera else 0,
        summaries=summaries,
        registration=reference["registration"] if camera else "absent",
        reference=reference["id"] if camera else None,
        registration_landmark_fit_rms_px=camera.fit_rms if camera else None,
        registration_check_rms_px=camera.check_rms if camera else None,
        input_sha256=hashes,
        model_sha256=policy["model_sha256"],
        timing=timing,
        numerical="fine_reference_available" if fine else "no_fine_reference",
    )
    if not search:
        result["impact_diagnosis"] = phase or {"finding": "no_fine_reference"}
        if coarse_counts:
            baseline = summarize(coarse_counts)
            result["paired_iou"] = {
                key: {"coarse": baseline[key], "corrected": current[key]}
                for key in ("tank_iou", "impact_iou")
            }
    result["observations_sha256"] = digest(path.parent / case["observations"]) if camera else None
    table(out / "frames.csv", rows)
    if search:
        table(
            out / "thresholds.csv",
            [
                dict(level=level, source=source, **values)
                for level, fields in summaries.items()
                for source, values in fields.items()
            ],
        )
    write(out / "report.json", result)
    return result, rows


def numerical_guard(summary, baseline, tolerance):
    failures = []
    for key in ("tank_iou", "impact_iou"):
        a, b = summary[key], baseline[key]
        if a is None or b is None or a < b - tolerance:
            failures.append(key)
    return failures


def check_candidate(role, case, rows, level, old, gates):
    """Return explicit reasons. A missing negative label cannot count as a zero error."""
    inadequate, violations = [], []
    if case["status"] != "evaluated":
        return ["out_of_scope"], []
    now, prior = case["summaries"][str(level)], case["summaries"][str(old)]
    violations.extend(numerical_guard(now["corrected"], prior["corrected"], gates["max_iou_loss"]))
    if role == "holdout":
        impact = now["corrected"]["impact_iou"]
        if impact is None or impact < gates["min_holdout_impact_iou"]:
            violations.append("holdout_impact_iou_below_floor")
    if role != "development" and not case["reference"]:
        return inadequate, violations
    if case["registration"] != "verified":
        inadequate.append("camera_unverified")
    for source in now:
        metrics = now[source]
        for key in ("tongue_recall", "bridge", "gap_fill", "droplet_recall"):
            if metrics[key + "_frames"] < gates["min_frames"]:
                inadequate.append(source + "." + key + ".insufficient_frames")
        wet = {r["time_s"]: r for r in rows if r["source"] == source and r["level"] == level}
        original = {r["time_s"]: r for r in rows if r["source"] == source and r["level"] == old}
        wins = 0
        for t, row in wet.items():
            for key, direction in (
                ("tongue_recall", 1),
                ("bridge", -1),
                ("gap_fill", -1),
                ("droplet_recall", 1),
            ):
                val, base = row.get(key), original[t].get(key)
                if base is not None and val is None:
                    inadequate.append(source + "." + key + ".lost_label")
                if val is None or base is None:
                    continue
                change = direction * (val - base)
                if change < -gates["max_frame_loss"]:
                    violations.append(f"{source}.{key}.regression@{t}")
                if key == "tongue_recall" and change >= gates["min_gain"]:
                    wins += 1
            for key, limit, below in (
                ("tongue_recall", gates["min_tongue_recall"], True),
                ("droplet_recall", gates["min_droplet_recall"], True),
                ("bridge", gates["max_bridge"], False),
                ("gap_fill", gates["max_bridge"], False),
            ):
                value = row.get(key)
                if value is not None and (value < limit if below else value > limit):
                    violations.append(f"{source}.{key}.limit@{t}")
        if role == "development" and source == "fine" and wins < gates["min_frames"]:
            violations.append("too_few_improved_development_frames")
    return sorted(set(inadequate)), sorted(set(violations))


def backend_checks(cases, old, gates):
    checks = []
    for i, (_, a, ra) in enumerate(cases):
        for _, b, rb in cases[i + 1 :]:
            if (
                a["status"] != "evaluated"
                or b["status"] != "evaluated"
                or a["height"] != b["height"]
                or a["backend"] == b["backend"]
            ):
                continue

            def series(rows):
                return {
                    r["time_s"]: r["connected_tip_m"]
                    for r in rows
                    if r["source"] == "corrected" and r["level"] == old
                }

            sa, sb = series(ra), series(rb)
            common = sorted(sa.keys() & sb.keys())
            paired = [abs(sa[t] - sb[t]) for t in common if sa[t] is not None and sb[t] is not None]
            ma, mb = [c["summaries"][str(old)]["corrected"]["impact_iou"] for c in (a, b)]
            diou = abs(ma - mb) if ma is not None and mb is not None else None
            dtip = float(np.median(paired)) if paired else None
            missing = (
                sum((sa[t] is None) != (sb[t] is None) for t in common) / len(common)
                if common
                else 1.0
            )
            passed = (
                sa.keys() == sb.keys()
                and diou is not None
                and dtip is not None
                and diou <= gates["backend_iou_tolerance"]
                and dtip <= gates["backend_tip_tolerance_m"]
                and missing <= gates["backend_missing_fraction"]
            )
            checks.append(
                dict(
                    level=old,
                    cases=[a["case"], b["case"]],
                    impact_iou_difference=diou,
                    median_tip_difference_m=dtip,
                    missing_tip_disagreement=missing,
                    passed=passed,
                )
            )
    return checks


def ladder(cases, levels, old, gates):
    trials = []
    for level in levels:
        evidence, failures, gains = [], [], []
        if level == old:
            continue
        for role, case, rows in cases:
            missing, bad = check_candidate(role, case, rows, level, old, gates)
            evidence.extend(case["case"] + "." + s for s in missing)
            failures.extend(case["case"] + "." + s for s in bad)
            if role == "development" and case["status"] == "evaluated":
                summaries = case["summaries"]
                a, b = [summaries[str(v)]["fine"]["tongue_recall"] for v in (level, old)]
                if a is not None and b is not None:
                    gains.append(a - b)
        trials.append(
            dict(
                level=level,
                missing=evidence,
                failures=failures,
                mean_development_gain=float(np.mean(gains)) if gains else None,
            )
        )
    eligible = [
        r
        for r in trials
        if not r["missing"] and not r["failures"] and r["mean_development_gain"] is not None
    ]
    eligible.sort(key=lambda r: (-r["mean_development_gain"], abs(r["level"] - old), r["level"]))
    return (eligible[0]["level"] if eligible else None), trials


def calibrate(suite_path, out, state):
    suite = read(suite_path)
    before = policy_at(state)
    old = before["level"]
    levels = sorted(set([old] + suite["levels"]))
    if len(levels) < 2 or not all(isinstance(v, (int, float)) and 0 < v <= 1 for v in levels):
        raise ValueError("Supply at least one alternative threshold in (0,1]")
    gates = suite["gates"]
    if (
        not isinstance(gates["min_frames"], int)
        or gates["min_frames"] < 2
        or not all(
            isinstance(v, (int, float)) and np.isfinite(v) and 0 <= v <= 1
            for k, v in gates.items()
            if k != "min_frames"
        )
        or gates["min_gain"] <= 0
    ):
        raise ValueError("Invalid acceptance gates")
    by_role = {
        r: [suite_path.parent / p for p in suite[r]]
        for r in ("development", "regression", "holdout")
    }
    if not all(by_role.values()):
        raise ValueError("Declare development, historical regression and independent holdout cases")
    ids = [read(p)["id"] for group in by_role.values() for p in group]
    if len(set(ids)) != len(ids):
        raise ValueError("Case IDs must be unique across roles")
    depths = {read(p)["height"] for role in ("development", "regression") for p in by_role[role]}
    for p in by_role["holdout"]:
        case = read(p)
        model = read(p.parent / case["model"])
        if case["height"] in depths or case["height"] in model["training_depths"]:
            raise ValueError("Holdout depth already used in fitting or calibration")
    out.mkdir(parents=True, exist_ok=False)
    cases = []
    for role in ("development", "regression"):
        for i, path in enumerate(by_role[role]):
            report, rows = evaluate(path, before, levels, out / f"{role}-{i}", search=True)
            cases.append((role, report, rows))
    sources = [
        c["input_sha256"][k]
        for _, c, _ in cases
        if c["status"] == "evaluated"
        for k in ("coarse", "fine")
    ]
    if len(sources) != len(set(sources)):
        raise ValueError("Development and regression require distinct trajectories")
    checks = backend_checks(cases, old, gates)
    selected, trials = ladder(cases, levels, old, gates)
    if selected is not None:
        checks.extend(backend_checks(cases, selected, gates))
    action = "retain"
    reasons = []
    holdouts = []
    if any(not c["passed"] for c in checks):
        action = "retain_backend_review"
        reasons.append(
            "Same-depth backend comparison exceeded tolerance or lacked paired measurements."
        )
    elif selected is None:
        action = "insufficient_evidence" if any(t["missing"] for t in trials) else "retain"
        reasons.append(
            "Required independent observations are incomplete."
            if action == "insufficient_evidence"
            else "No shared candidate passed the configured frame and regression gates."
        )
    else:
        # Freeze the single development winner before looking at any holdout outcome.
        action = "adopt"
        for i, p in enumerate(by_role["holdout"]):
            report, rows = evaluate(p, before, [old, selected], out / f"holdout-{i}", search=True)
            missing, bad = check_candidate("holdout", report, rows, selected, old, gates)
            holdouts.append(
                dict(
                    case=report["case"],
                    missing=missing,
                    failures=bad,
                    inputs=report.get("input_sha256"),
                    observations=report.get("observations_sha256"),
                    validation=(
                        "experimental_projection"
                        if report.get("reference")
                        else "numerical_transfer_only"
                    ),
                )
            )
            if missing or bad:
                action = "retain_after_holdout"
                reasons.extend(missing + bad)
    decision = dict(
        action=action,
        baseline=before,
        selected_for_holdout=selected if holdouts else None,
        active_level=selected if action == "adopt" else old,
        reasons=reasons,
        next_action={
            "insufficient_evidence": "Resolve missing observations or registration before rescoring frozen trajectories.",
            "retain_backend_review": "Compare paired numerical trajectories on the same time grid.",
            "retain": "Review the failed gates before expanding the reconstruction method.",
            "retain_after_holdout": "Record the rejected winner and close this search.",
            "adopt": "Use the shared policy on the next in-scope case.",
        }[action],
        backend_checks=checks,
        evidence_gaps=sorted({item for trial in trials for item in trial["missing"]}),
        candidates=trials,
        holdouts=holdouts,
        gates=gates,
        suite_sha256=digest(suite_path),
        cases=[
            {
                "role": r,
                "id": c["case"],
                "inputs": c.get("input_sha256"),
                "observations": c.get("observations_sha256"),
            }
            for r, c, _ in cases
        ],
    )
    if action == "adopt":
        decision["active_policy"] = promote(state, before, selected, decision)["version"]
    write(out / "decision.json", decision)
    return decision


def diagnose(case_path, out, state):
    policy = policy_at(state)
    report, rows = evaluate(case_path, policy, [policy["level"]], out)
    if rows:
        m = report["summaries"][str(policy["level"])]["corrected"]
        # A case reports each rule separately; provisional scores stay descriptive.
        checks = {
            "physical_projection": report["physical"],
            "numerical_overlap": report["numerical"],
            "visible_tongue": "unknown",
            "separated_droplets": "unknown",
        }
        criteria = policy["case_gates"]
        if report["registration"] == "verified":
            if m["tongue_recall_frames"] >= criteria["min_frames"]:
                checks["visible_tongue"] = (
                    "pass" if m["tongue_recall"] >= criteria["min_tongue_recall"] else "suspect"
                )
            if (
                min(m[k + "_frames"] for k in ("bridge", "gap_fill", "droplet_recall"))
                >= criteria["min_frames"]
            ):
                good = (
                    m["bridge"] <= criteria["max_bridge"]
                    and m["gap_fill"] <= criteria["max_bridge"]
                    and m["droplet_recall"] >= criteria["min_droplet_recall"]
                )
                checks["separated_droplets"] = "pass" if good else "suspect"
        if m["impact_iou"] is not None:
            checks["numerical_overlap"] = (
                "pass" if m["impact_iou"] >= criteria["min_impact_iou"] else "suspect"
            )
        report["checks"] = checks
        write(out / "report.json", report)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["case", "calibrate"])
    p.add_argument("config", type=Path)
    p.add_argument("--out", type=Path, required=True, help="New report directory")
    p.add_argument(
        "--state",
        type=Path,
        default=Path("runs/splash-policy"),
        help="Local active policy registry",
    )
    a = p.parse_args()
    if a.mode == "case":
        r = diagnose(a.config, a.out, a.state)
        summary = {k: r[k] for k in ("case", "status", "checks", "reason") if k in r}
        if "impact_diagnosis" in r:
            summary["impact_finding"] = r["impact_diagnosis"]["finding"]
        print(json.dumps(summary))
    else:
        r = calibrate(a.config, a.out, a.state)
        print(
            json.dumps(
                {k: r[k] for k in ("action", "selected_for_holdout", "active_level", "reasons")}
            )
        )


if __name__ == "__main__":
    main()
