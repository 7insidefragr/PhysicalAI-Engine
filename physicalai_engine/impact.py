"""Numerical evidence for impact-region mismatches in SPHERIC Test 02."""

from dataclasses import dataclass

import numpy as np

from .detail import IMPACT, PITCH, SHAPE

# Upstream face at x=.8245 m. Use the same physical sampling volume at both resolutions.
SLAB = ((0.8245, 0.8995), (0.295, 0.698), (0.0, 0.161))
VOLUME_LEVELS_L = (0.25, 0.5, 1.0)
PRIMARY_L = 0.5


def particle_support(points, volume):
    x, y, z = points.T
    part = points[
        (abs(x - 0.744) < 0.4) & (abs(y - 0.5) < 0.35) & (z >= 0.161) & (z < SHAPE[2] * PITCH)
    ]
    centre = part.mean(axis=0, dtype=np.float64).tolist() if len(part) else [None] * 3
    p10, p90 = (
        np.percentile(part, [10, 90], axis=0).tolist() if len(part) else ([None] * 3, [None] * 3)
    )
    return dict(
        count=len(part), litres=float(len(part) * volume * 1000), centre=centre, p10=p10, p90=p90
    )


@dataclass
class Frame:
    masks: dict
    particles: dict

    @classmethod
    def from_fields(cls, coarse, corrected, fine, level, coarse_support, fine_support):
        return cls(
            {
                "coarse": coarse[IMPACT] >= level,
                "corrected": corrected[IMPACT] >= level,
                "fine": fine[IMPACT],
            },
            {"coarse": coarse_support, "fine": fine_support},
        )


def arrival_history(tr, interval, end):
    """Require a continuous output grid from the initial state to certify a first arrival."""
    ticks = np.arange(round(end / interval) + 1)
    idx = np.searchsorted(tr.time, ticks * interval - 1e-8)
    if np.any(idx >= len(tr.time)) or not np.allclose(
        tr.time[idx], ticks * interval, atol=1e-8, rtol=0
    ):
        return None
    volumes = []
    for i in idx:
        x, y, z = tr.frame(int(i)).T
        wet = (
            (x >= SLAB[0][0])
            & (x < SLAB[0][1])
            & (y >= SLAB[1][0])
            & (y <= SLAB[1][1])
            & (z >= SLAB[2][0])
            & (z <= SLAB[2][1])
        )
        volumes.append(float(tr.volume * 1000 * wet.sum()))
    return np.asarray(volumes)


def first_arrival(history, level):
    if history is None or not len(history) or history[0] >= level:
        return None
    above = history >= level
    hits = np.flatnonzero(above[1:] & above[:-1])
    return int(hits[0]) if hits.size else None


def pair_metrics(a, b):
    na, nb = int(a.sum()), int(b.sum())
    common = int(np.count_nonzero(a & b))
    union = na + nb - common
    return dict(
        predicted_wet=na,
        fine_wet=nb,
        intersection=common,
        union=union,
        iou=common / union if union else None,
        count_ceiling=min(na, nb) / max(na, nb) if union else None,
    )


def compare(times, frames, lag, floor):
    """Score both clocks on precisely the same coarse frame indices."""
    paired = [i for i in range(len(times)) if 0 <= i + lag < len(times)]
    rows = []
    modes = {}
    for mode, offset in (("fixed", 0), ("event", lag)) if lag else (("fixed", 0),):
        scores = {}
        distances = []
        for i in paired:
            a, b = frames[i], frames[i + offset]
            cp, fp = a.particles["coarse"], b.particles["fine"]
            dist = None
            if cp["count"] and fp["count"]:
                dist = float(np.linalg.norm(np.subtract(cp["centre"], fp["centre"])))
                distances.append(dist)
            for source in ("coarse", "corrected"):
                record = pair_metrics(a.masks[source], b.masks["fine"])
                row = dict(
                    lag_frames=lag,
                    clock=mode,
                    source=source,
                    coarse_s=round(float(times[i]), 8),
                    fine_s=round(float(times[i + offset]), 8),
                    **record,
                    raw_centroid_distance_m=dist,
                )
                for key, part in (("coarse", cp), ("fine", fp)):
                    row[key + "_particles"] = part["count"]
                    row[key + "_litres"] = part["litres"]
                    for stat, values in (
                        ("centroid", part["centre"]),
                        ("p10", part["p10"]),
                        ("p90", part["p90"]),
                    ):
                        row.update({f"{key}_{stat}_{axis}_m": v for axis, v in zip("xyz", values)})
                rows.append(row)
                scores.setdefault(source, []).append(record)
        summary = {}
        for source, items in scores.items():
            union = sum(r["union"] for r in items)
            summary[source + "_iou"] = (
                sum(r["intersection"] for r in items) / union if union else None
            )
            summary[source + "_count_ceiling_below_floor_frames"] = sum(
                r["count_ceiling"] is not None and r["count_ceiling"] < floor for r in items
            )
        summary["median_raw_centroid_distance_m"] = (
            float(np.median(distances)) if distances else None
        )
        summary["raw_centroid_pairs"] = len(distances)
        modes[mode] = summary
    return (
        dict(
            paired_frames=len(paired),
            fixed=modes["fixed"],
            event=modes.get("event", modes["fixed"]),
        ),
        rows,
    )


def diagnose_phase(times, frames, coarse_history, fine_history, interval, gates):
    floor = gates["min_impact_iou"]
    events = {}
    for litres in VOLUME_LEVELS_L:
        c, f = [first_arrival(h, litres) for h in (coarse_history, fine_history)]
        events[str(litres)] = dict(
            coarse_s=None if c is None else round(c * interval, 8),
            fine_s=None if f is None else round(f * interval, 8),
            fine_minus_coarse_frames=None if c is None or f is None else f - c,
        )
    shifts = [e["fine_minus_coarse_frames"] for e in events.values()]
    comparisons, rows = {}, []
    for lag in sorted({0}.union(s for s in shifts if s is not None)):
        comparisons[str(lag)], records = compare(times, frames, lag, floor)
        rows.extend(records)
    primary = events[str(PRIMARY_L)]["fine_minus_coarse_frames"]
    usable = []
    for lag in shifts:
        if lag is None:
            continue
        comparison = comparisons[str(lag)]
        fixed = comparison["fixed"].get("corrected_iou")
        event = comparison["event"].get("corrected_iou")
        if (
            comparison["paired_frames"] >= gates["min_frames"]
            and event is not None
            and fixed is not None
        ):
            usable.append((fixed, event))
    baseline = comparisons["0"]["fixed"].get("corrected_iou")
    finding = "insufficient_event_evidence"
    if baseline is not None and baseline >= floor:
        finding = "fixed_window_pass"
    elif baseline is not None and len(usable) == len(shifts):
        if all(b < floor for _, b in usable):
            finding = "local_mismatch_persists_after_alignment"
        elif all(a < floor <= b for a, b in usable):
            finding = "local_overlap_recovers_after_alignment"
        else:
            finding = "alignment_result_depends_on_event_or_window"
    return (
        dict(
            finding=finding,
            events_by_litre=events,
            primary_litres=PRIMARY_L,
            primary_lag_frames=primary,
            event_definition_changes_lag=len(set(s for s in shifts if s is not None)) > 1,
            history_from_initial_state=dict(
                coarse=coarse_history is not None, fine=fine_history is not None
            ),
            interval_s=interval,
            impact_iou_floor=floor,
            comparisons=comparisons,
        ),
        rows,
    )
