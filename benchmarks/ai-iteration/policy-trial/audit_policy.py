"""Replay the discovery queries and full validation decision from an exported run."""
import argparse
import json
import math
import sys
from pathlib import Path


def equivalent(a,b):
    if isinstance(a,dict) and isinstance(b,dict):
        return a.keys()==b.keys() and all(equivalent(a[k],b[k]) for k in a)
    if isinstance(a,list) and isinstance(b,list):
        return len(a)==len(b) and all(equivalent(x,y) for x,y in zip(a,b))
    if isinstance(a,float) and isinstance(b,(int,float)):
        return math.isclose(a,b,abs_tol=1e-10,rel_tol=1e-10)
    return a==b


def audit(path):
    sys.path.insert(0,str(path.parent.resolve()))
    from protocol import load, digest
    from advisor import compact, parse
    if (path.parent/"compact_advisor.py").is_file():
        from policy_advisor import decode as parse
    from evidence import Run, query
    from score_policy import score
    base, ref = [Run(path/"discovery",s) for s in ("baseline","reference")]
    receipts=sorted((path/"model").glob("Q*.json"))
    for p in receipts:
        r=load(p)
        if not equivalent(r["result"],compact(query(r["request"],base,ref))):
            raise ValueError("Query mismatch: "+p.stem)
    proposal=load(path/"proposal.json")
    if proposal["status"]=="valid":
        turns=sorted((path/"model").glob("turn-*.json"))
        if parse(load(turns[-1])["answer"])!=proposal["action"]:
            raise ValueError("Proposal differs from final model answer")
    actual=score(path)
    original=load(path/"policy-decision.json")
    if not equivalent(actual,original):
        raise ValueError("Decision mismatch")
    return dict(case=actual["case"],comparison=actual["comparison"],validation_restarts=len(actual["input_sha256"]),
                queries_replayed=[p.stem for p in receipts],reproduced_full_decision=True,
                proposal_sha256=digest(path/"proposal.json"))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    print(json.dumps(audit(p.parse_args().run),indent=2))
