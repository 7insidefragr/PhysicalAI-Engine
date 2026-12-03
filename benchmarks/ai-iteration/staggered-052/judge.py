"""Re-score held-back restarts using only raw particles and the frozen objective."""
import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from protocol import CASE, digest, load, save_new, verify_lock
from physicalai_engine.detail import AXES, PITCH, SHAPE, occupancy
from physicalai_engine.trajectory import Trajectory


def measure(folder, name, expected):
    source = folder / (name + ".npz")
    meta = load(source.with_suffix(".json"))
    if expected != meta["settings"] or meta["sha256"] != digest(source):
        raise ValueError(f"Unexpected configuration or trajectory for {name}")
    if meta["card"]["uuid"] != CASE["target_gpu"]:
        raise ValueError("Wrong GPU")
    if len(meta["segments_s"]) != 32 or sum(meta["segments_s"]) != meta["solve_s"]:
        raise ValueError("Invalid timing record")
    xyz_grid = np.broadcast_arrays(*np.ix_(*AXES))
    region = np.array(CASE["objective_region_m"])
    def cell_mask(bounds):
        return np.logical_and.reduce([(q >= lo) & (q < hi) for q,lo,hi in zip(xyz_grid,*bounds)])
    solid = np.zeros(SHAPE, bool)
    for bounds in CASE["boxes_m"]:
        solid |= cell_mask(bounds)
    roi = cell_mask(region)
    readout = CASE["readout"]
    assert readout["pitch_m"] == PITCH and not readout["ridge"]
    masks, amounts = [], []
    with Trajectory(source) as tr:
        if tr.height != CASE["height_m"] or tr.spacing != expected["fluid_mm"] / 1000 or str(tr.data["backend"]) != "cuda":
            raise ValueError("Wrong trajectory metadata")
        times = np.arange(33) * CASE["output_interval_s"]
        np.testing.assert_array_equal(tr.time,times)
        if np.min(tr.frame(0)[:,0]) < 1.992 or abs(tr.volume * tr.count - 1.228 * tr.height) > 1e-7:
            raise ValueError("Invalid initial water column")
        indices = np.flatnonzero((times >= CASE["t_window_s"][0]) & (times <= CASE["t_window_s"][1]))
        for i in indices:
            points = tr.frame(i)
            field = occupancy(points,readout["gaussian_sigma_m"] / .58,tr.volume,obstacle=solid)
            masks.append(field[roi] >= readout["wet_level"])
            selected = np.all((points >= region[0]) & (points < region[1]), axis=1)
            amounts.append(np.count_nonzero(selected) * tr.volume * 1000)
    return np.stack(masks), np.array(amounts), meta


def compare(test, reference):
    test_masks, test_L, _ = test
    ref_masks, ref_L, _ = reference
    inter = (test_masks & ref_masks).sum(axis=1)
    union = (test_masks | ref_masks).sum(axis=1)
    if not union.sum():
        raise ValueError("Undefined window IoU")
    return dict(iou=float(inter.sum()/union.sum()), volume_mae_L=float(np.abs(test_L-ref_L).mean()),
                frames=[dict(t_s=round(.5+.025*i,3), intersection=int(hit),union=int(total),
                             test_L=float(left),reference_L=float(right))
                        for i,(hit,total,left,right) in enumerate(zip(inter,union,test_L,ref_L))])


def adjudicate(folder, output):
    seal = load(folder / "proposal-seal.json")
    if seal["lock_sha256"] != verify_lock() or seal["proposal_sha256"] != digest(folder/"proposal.json"):
        raise ValueError("Changed decision inputs")
    proposal = load(folder/"proposal.json")
    action = proposal["action"]
    trial = action["action"] == "trial" and proposal["status"] == "valid"
    settings = {"baseline":CASE["baseline"],"reference":CASE["reference"]}
    if trial:
        param, value = action["parameter"], action["value"]
        if value not in CASE["allowed_changes"][param]:
            raise ValueError("Invalid proposed change")
        settings["trial"] = {**CASE["baseline"],param:value}
    data = {label+str(i):measure(folder/"validation",label+str(i),cfg)
            for label,cfg in settings.items() for i in [1,2]}
    budget = CASE["budget"]
    pairs = []
    for i in [1,2]:
        for j in [1,2]:
            ref = data[f"reference{j}"]
            baseline = compare(data[f"baseline{i}"],ref)
            row = dict(restart=i,reference=j,baseline=baseline)
            if trial:
                candidate = compare(data[f"trial{i}"],ref)
                gain = candidate["iou"]-baseline["iou"]
                cost = candidate["volume_mae_L"]-baseline["volume_mae_L"]
                row.update(trial=candidate,iou_gain=gain,mae_change_L=cost,
                           iou_pass=gain>=budget["min_iou_gain"],water_pass=cost<=budget["max_mae_increase_L"])
            pairs.append(row)
    timing = {k:v[2]["solve_s"] for k,v in data.items()}
    forecast = None
    time_pass = None
    if trial:
        time_pass = all(timing["trial"+str(i)] <= budget["solve_s_max"] for i in [1,2])
        adopt = time_pass and all(p["iou_pass"] and p["water_pass"] for p in pairs)
        status = "adopt" if adopt else "rollback"
        pred = action["prediction"]
        values = [row[pred["metric"]] for row in pairs]
        forecast = dict(predicted=pred,actual=values,
                        direction_matches=[v*pred["expected_delta"]>0 for v in values])
    else:
        status = "retain_without_trial" if proposal["status"]=="valid" else "protocol_failure"
    report = dict(status=status,case=CASE["case"],scope=CASE["scope"],lock_sha256=seal["lock_sha256"],
                  proposal_sha256=seal["proposal_sha256"],input_sha256={k:v[2]["sha256"] for k,v in data.items()},
                  time_pass=time_pass,solve_s=timing,forecast=forecast,pairs=pairs,
                  active=settings["trial"] if status=="adopt" else settings["baseline"])
    save_new(output/"decision.json",report)
    save_new(output/"active-config.json",dict(case=CASE["case"],settings=report["active"],decision_sha256=digest(output/"decision.json")))
    print(status,flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("run",type=Path)
    p.add_argument("--output",type=Path)
    opt=p.parse_args()
    adjudicate(opt.run,opt.output or opt.run)
