"""Run the approved 0.52 m case directly using its case-scoped activation receipt."""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

BENCHMARK = Path(__file__).resolve().parent / "staggered-052"


def approved(case_name):
    config = json.loads((BENCHMARK/"case.json").read_bytes())
    run = BENCHMARK/"run-001"
    record = json.loads((run/"active-config.json").read_bytes())
    raw = (run/"decision.json").read_bytes()
    decision = json.loads(raw)
    lock = (BENCHMARK/"lock.json").read_bytes()
    if hashlib.sha256(lock).hexdigest() != decision["lock_sha256"]:
        raise ValueError("Frozen benchmark manifest changed")
    for name, expected in json.loads(lock).items():
        if hashlib.sha256((BENCHMARK/name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Frozen benchmark input changed: {name}")
    if not case_name == record["case"] == decision["case"] == config["case"]:
        raise ValueError(f"No approved settings for {case_name}")
    if (record["decision_sha256"]!=hashlib.sha256(raw).hexdigest() or decision["status"]!="adopt"
            or decision["active"]!=record["settings"]):
        raise ValueError("Invalid activation receipt")
    return record["settings"]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("case")
    p.add_argument("out",type=Path)
    args=p.parse_args()
    settings=approved(args.case)
    out=args.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    cfg=out/"settings.json"
    cfg.write_text(json.dumps(settings,indent=2)+"\n",encoding="utf-8")
    subprocess.run([sys.executable,str(BENCHMARK/"solve.py"),str(out),"prediction",str(cfg)],check=True)


if __name__=="__main__":
    main()
