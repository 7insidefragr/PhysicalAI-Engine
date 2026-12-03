"""Assemble a new run directory using the published first benchmark's frozen solver."""
import argparse
import hashlib
import json
from pathlib import Path
from shutil import copy2,copytree

HERE = Path(__file__).resolve().parent
FROZEN = HERE.parent/"staggered-052"


def prepare(dest, case, compact=False, normalize=False):
    dest.mkdir(parents=True,exist_ok=False)
    for name in ("advisor.py","answer_text.py","card.py","evidence.py","judge.py","protocol.py","run_round.py","solve.py","weight-manifest.json","LICENSE"):
        copy2(FROZEN/name,dest/name)
    copytree(FROZEN/"physicalai_engine",dest/"physicalai_engine",ignore=lambda _,names:[n for n in names if n=="__pycache__"])
    for name in ("forecast.py","policy_advisor.py","policies.py","run_policy.py","score_policy.py"):
        copy2(HERE/name,dest/name)
    if compact or normalize:
        (dest/"policy_advisor.py").rename(dest/"policy_dialogue.py")
        if normalize:
            copy2(HERE/"compact_advisor.py",dest/"compact_advisor.py")
            copy2(HERE/"normalized_advisor.py",dest/"policy_advisor.py")
        else:
            copy2(HERE/"compact_advisor.py",dest/"policy_advisor.py")
    copy2(case,dest/"case.json")
    lock={p.relative_to(dest).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
          for p in sorted(dest.rglob("*")) if p.suffix in (".py",".json")}
    (dest/"lock.json").write_bytes((json.dumps(lock,indent=2)+"\n").encode())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest",type=Path)
    p.add_argument("--case",type=Path,default=HERE/"central-gap-054.json")
    p.add_argument("--compact",action="store_true",help="Use the second, complete-template prompt")
    p.add_argument("--normalize",action="store_true",help="Use the compact prompt and normalize equivalent API spellings")
    a=p.parse_args()
    prepare(a.dest,a.case,a.compact,a.normalize)
