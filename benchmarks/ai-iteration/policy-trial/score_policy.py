"""Score configuration, error forecast and physical forecast independently."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parent))
from advisor import validate
from forecast import physical_verdict
from judge import measure, compare
from policies import configurations, schedule, decide
from protocol import CASE, digest, load, save_new, verify_lock


def score(run):
    seal = load(run/"proposal-seal.json")
    if digest(run/"proposal.json") != seal["proposal_sha256"] or verify_lock()!=seal["lock_sha256"]:
        raise ValueError("Sealed proposal or experiment inputs changed")
    proposal = load(run/"proposal.json")
    valid = proposal["status"] == "valid"
    action = proposal["action"]
    if valid:
        evidence = {p.stem:load(p)["result"] for p in (run/"model").glob("Q*.json")}
        validate(action,evidence)
    settings, labels = configurations(CASE,proposal)
    order = schedule(settings)
    plan = load(run/"validation-plan.json")
    if plan != dict(labels=labels,settings=settings,order=order,proposal_sha256=seal["proposal_sha256"]):
        raise ValueError("Validation plan mismatch")
    events = [json.loads(s) for s in (run/"events.jsonl").read_text().splitlines()]
    seals = [i for i,e in enumerate(events) if e["event"]=="proposal_sealed" and e["sha256"]==seal["proposal_sha256"]]
    launches = [(i,e["label"][11:]) for i,e in enumerate(events) if e["event"]=="launch" and e["label"].startswith("validation-")]
    if len(seals)!=1 or [n for _,n in launches]!=order or launches[0][0]<=seals[0]:
        raise ValueError("Unexpected launch order")
    data = {n:measure(run/"validation",n,settings[n[:-1]]) for n in order}
    hashes = {n:x[2]["sha256"] for n,x in data.items()}
    metrics = {}
    rule, budget = CASE["policy_comparison"],CASE["budget"]
    for k in settings:
        if k=="reference":
            continue
        policy = []
        for i in (1,2):
            for j in (1,2):
                base = compare(data["baseline"+str(i)],data["reference"+str(j)])
                actual = compare(data[k+str(i)],data["reference"+str(j)])
                policy.append(dict(restart=i,reference=j,**actual,iou_gain=actual["iou"]-base["iou"],
                                   mae_change_L=actual["volume_mae_L"]-base["volume_mae_L"]))
        timings = [data[k+str(i)][2]["solve_s"] for i in (1,2)]
        on_time = max(timings)<=budget["solve_s_max"]
        quality = all(p["iou"]>=rule["min_iou"] and p["volume_mae_L"]<=rule["max_volume_mae_L"] for p in policy)
        upgrade = on_time and all(p["iou_gain"]>=budget["min_iou_gain"] and p["mae_change_L"]<=budget["max_mae_increase_L"] for p in policy)
        metrics[k] = dict(settings=settings[k],pairs=policy,solve_s=timings,within_budget=on_time,
                          meets_absolute_quality=quality,qualifies=quality and on_time,passes_relative_upgrade=upgrade)
    ai = metrics[labels["ai"]]
    outcome = decide(ai,metrics["fixed"],labels,rule,valid)
    physical = metric = None
    if valid and action["action"]=="trial":
        physical = physical_verdict(action["physical_prediction"],CASE,run/"validation",
                                   ("baseline",labels["ai"]),hashes,rule["volume_sign_tolerance_L"])
        pred = action["prediction"]
        deltas = [p[pred["metric"]] for p in ai["pairs"]]
        metric = dict(claim=pred,observed_deltas=deltas,direction_matches=[v*pred["expected_delta"]>0 for v in deltas])
    return dict(case=CASE["case"],scope=CASE["scope"],comparison=outcome,policy_labels=labels,settings=metrics,
                proposal_sha256=seal["proposal_sha256"],lock_sha256=seal["lock_sha256"],input_sha256=hashes,
                metric_prediction=metric,physical_prediction=physical,
                policy_recommendation_valid=valid, shared_validation=labels["ai"]==labels["fixed"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    p.add_argument("--output",type=Path)
    args=p.parse_args()
    result=score(args.run)
    save_new(args.output or args.run/"policy-decision.json",result)
    print(result["comparison"],flush=True)
