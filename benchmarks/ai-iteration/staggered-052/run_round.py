"""Run one preregistered round on Windows, including fresh restarts after a sealed proposal."""
import argparse
import hashlib
import json
import os
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from protocol import CASE, ROOT, digest, load, save_new, verify_lock


def utc():
    return datetime.now(timezone.utc).isoformat()


def verify_weights(weights):
    manifest = load(ROOT/"weight-manifest.json")
    assert (manifest["model"],manifest["revision"]) == (CASE["weights"],CASE["revision"])
    records = []
    for item in manifest["files"]:
        name = item["path"]
        if not name.endswith((".json",".txt",".safetensors")):
            continue
        fp = weights/name
        if fp.stat().st_size != item["size"]:
            raise ValueError(f"Wrong model file size: {name}")
        if item["sha256"]:
            h = hashlib.sha256()
            expected = item["sha256"]
        else:
            h = hashlib.sha1(b"blob "+str(item["size"]).encode()+b"\x00")
            expected = item["git_blob"]
        with fp.open("rb") as f:
            for chunk in iter(lambda:f.read(4*1024**2),b""):
                h.update(chunk)
        if h.hexdigest()!=expected:
            raise ValueError(f"Model checksum mismatch: {name}")
        records.append(dict(file=name,algorithm=h.name,digest=expected))
    return records


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    p.add_argument("--solver-python", default=sys.executable)
    p.add_argument("--model-python", default=r"E:\Projects\ComfyVideo\ComfyUI_windows_portable\python_embeded\python.exe")
    p.add_argument("--weights",type=Path,default=Path(r"G:\3wsl\models\huggingface\Cosmos-Reason2-8B"))
    p.add_argument("--dependencies",type=Path,default=Path(r"G:\3wsl\shared\physicalai-052-python-deps"))
    a=p.parse_args()
    lock = verify_lock()
    run=a.run.resolve()
    run.mkdir(parents=True,exist_ok=False)
    started=time.perf_counter()
    events=run/"events.jsonl"
    def log(event,**details):
        with events.open("a",encoding="utf-8") as f:
            f.write(json.dumps(dict(utc=utc(),event=event,**details))+"\n")
        print(event,details.get("label",""),flush=True)
    log("start",hostname=socket.gethostname(),lock_sha256=lock)
    os.environ.update(CUDA_VISIBLE_DEVICES=CASE["target_gpu"],PYTHONUTF8="1",HF_HUB_OFFLINE="1",
                      PHYSICALAI_DEPENDENCIES=str(a.dependencies))
    save_new(run/"weights-verified.json",verify_weights(a.weights))
    save_new(run/"initial-config.json",CASE["baseline"])
    def launch(label,interpreter,script,*args):
        argv=list(map(str,[interpreter,"-u",ROOT/script,*args]))
        log("launch",label=label,argv=argv)
        t=time.perf_counter()
        with (run/(label+".log")).open("xb") as out:
            rc=subprocess.run(argv,cwd=ROOT,stdout=out,stderr=subprocess.STDOUT).returncode
        log("exit",label=label,code=rc,wall_s=time.perf_counter()-t)
        if rc:
            raise RuntimeError(f"{label} failed; see {label}.log")
    def solve(phase,name,settings):
        cfg=run/phase/(name+"-settings.json")
        save_new(cfg,settings)
        launch(phase+"-"+name,a.solver_python,"solve.py",run/phase,name,cfg)
    solve("discovery","baseline",CASE["baseline"])
    solve("discovery","reference",CASE["reference"])
    launch("advisor",a.model_python,"advisor.py",run,a.weights)
    proposal=load(run/"proposal.json")
    seal=digest(run/"proposal.json")
    save_new(run/"proposal-seal.json",dict(utc=utc(),lock_sha256=lock,proposal_sha256=seal))
    log("proposal_sealed",sha256=seal)
    settings={"baseline":CASE["baseline"],"reference":CASE["reference"]}
    action=proposal["action"]
    if proposal["status"]=="valid" and action["action"]=="trial":
        key,value=action["parameter"],action["value"]
        if key not in CASE["allowed_changes"] or value not in CASE["allowed_changes"][key]:
            raise ValueError("Invalid trial")
        settings["trial"]={**CASE["baseline"],key:value}
        schedule=["baseline1","trial1","reference1","reference2","trial2","baseline2"]
    else:
        schedule=["baseline1","reference1","reference2","baseline2"]
    for name in schedule:
        solve("validation",name,settings[name[:-1]])
    launch("judge",a.model_python,"judge.py",run)
    log("complete",status=load(run/"decision.json")["status"],wall_s=time.perf_counter()-started)
if __name__=="__main__":
    main()
