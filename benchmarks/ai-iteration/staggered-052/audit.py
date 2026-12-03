"""Replay numerical queries and independently check each decision from archived trajectories."""
import argparse
import sys
import tempfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from protocol import CASE, digest, load, save_new, verify_lock
from advisor import compact, validate
from evidence import Run, query
from judge import adjudicate
import json
import math


def equivalent(a,b,path=""):
    if isinstance(a,dict) and isinstance(b,dict) and a.keys()==b.keys():
        for k in a: equivalent(a[k],b[k],path+"/"+k)
    elif isinstance(a,list) and isinstance(b,list) and len(a)==len(b):
        for n,(x,y) in enumerate(zip(a,b)): equivalent(x,y,path+f"/{n}")
    elif isinstance(a,float) and isinstance(b,(float,int)):
        if not math.isclose(a,b,rel_tol=1e-10, abs_tol=1e-10): raise ValueError(path)
    elif a!=b:
        raise ValueError(path)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    parser.add_argument("--receipt",type=Path)
    args=parser.parse_args()
    run=args.run
    events=[json.loads(s) for s in (run/"events.jsonl").read_text().splitlines()]
    boundary=next(i for i,e in enumerate(events) if e["event"]=="proposal_sealed")
    verdict=load(run/"decision.json")
    launches=[(i,e) for i,e in enumerate(events) if e["event"]=="launch" and e["label"].startswith("validation-")]
    expected={"validation-"+k for k in verdict["input_sha256"]}
    assert {e["label"] for i,e in launches}==expected and all(i>boundary for i,e in launches)
    assert len(launches)==len(expected) and events[-1]["event"]=="complete"
    assert all(e["code"]==0 for e in events if e["event"]=="exit")
    assert load(run/"active-config.json")["decision_sha256"] == digest(run/"decision.json")
    assert events[boundary]["sha256"]==digest(run/"proposal.json")
    assert events[0]["lock_sha256"]==verify_lock()
    test,ref=[Run(run/"discovery",s) for s in ["baseline","reference"]]
    receipts={}
    for path in sorted((run/"model").glob("Q*.json")):
        obj=load(path)
        replayed=compact(query(obj["request"],test,ref))
        equivalent(replayed,obj["result"],path.stem)
        receipts[path.stem]=replayed
    proposal=load(run/"proposal.json")
    if proposal["status"]=="valid":
        validate(proposal["action"],receipts)
    with tempfile.TemporaryDirectory() as temp:
        adjudicate(run,Path(temp))
        equivalent(load(Path(temp)/"decision.json"),verdict)
    outcome=dict(queries_replayed=list(receipts),fresh_restarts=len(launches),decision=verdict["status"],
                 all_pairwise_metrics_and_frame_counts_reproduced=True,expected_roundoff_tolerance=1e-10,
                 parameters_sealed_before_all_validation_launches=True)
    if args.receipt: save_new(args.receipt,outcome)
    print(json.dumps(outcome,indent=2))
if __name__=="__main__": main()
