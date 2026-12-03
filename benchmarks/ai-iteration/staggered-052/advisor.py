"""A bounded dialogue in which a frozen Cosmos chooses read-only queries and one action."""
import argparse
import json
import math
import os
import re
import sys
from datetime import datetime,timezone
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from protocol import CASE, digest, save_new
from answer_text import final_assessment

GUIDE="""You are the experiment investigator for a numerical simulation engine. Your goal is to improve the test configuration's spatial agreement with the numerical reference within the stated warm GPU solve budget. Regional water-volume error is a guardrail. The reference is an independent numerical calculation. Only the development goal, settings and geometry are given. Choose your own evidence and location. After observing data propose at most one admissible scalar change with a falsifiable prediction, or retain the baseline if evidence does not justify a change. Other launches and code edits are unavailable. Validation uses independent restarts whose results are unavailable to you.
Reply with ONE final JSON object per turn. Valid actions:
1. {"action":"query","tool":TOOL,"args":{...}}. All tools accept optional region [[x0,y0,z0],[x1,y1,z1]] and window [start,end] in SI units. Defaults are the objective region and time window. metrics returns pooled wet 3D IoU, regional volume MAE in L, mean volumes, counts, solve seconds. timeseries gives the same per saved frame. partition divides the requested region along axis x/y/z into bins (integer 2..6) and returns an array of regional results. exchange compares water entering and leaving the box by tracked particle IDs. velocity provides mean XYZ velocity inferred from consecutive particle positions. You have at most 3 successful queries. Use additional evidence if the first observation does not locate a discrepancy or justify the change.
2. {"action":"trial","parameter":NAME,"value":NUMBER,"evidence_id":"Q1","path":["value",...],"observed":NUMBER,"observation":"case-specific numerical finding","hypothesis":"how the one change could affect this case","prediction":{"metric":"iou_gain" or "mae_change_L","direction":"increase" or "decrease","expected_delta":SIGNED_NUMBER}}. Path is a sequence of exact JSON keys and integer array indices, starting at value within your selected evidence record. Observed is the number at the selected path. For iou_gain, expected_delta = proposed IoU minus baseline IoU. For mae_change_L it is proposed MAE minus baseline MAE. Write an honest prediction before validation.
3. {"action":"keep","evidence_id":"Q1","path":["value",...],"observed":NUMBER,"observation":"case-specific finding","reason":"why current evidence does not justify an experiment"}. You may stop after any valid evidence call. Provide no commentary outside the JSON.
The physical tank is initially at rest; release occurs at t=0. Fluid originates in x>=1.992 m. No experimental observations exist for this geometry. Use the transcript below."""

def utc():
    return datetime.now(timezone.utc).isoformat()

def compact(obj):
    if isinstance(obj,float):return round(obj,5)
    if isinstance(obj,list):return [compact(v) for v in obj]
    if isinstance(obj,dict):return {k:compact(v) for k,v in obj.items()}
    return obj

def parse(answer):
    raw=answer.strip()
    if raw.startswith('```'):
        raw=re.sub(r'^\x60{3}(?:json)?\s*|\s*\x60{3}$','',raw,flags=re.IGNORECASE)
    obj=json.loads(raw)
    if not isinstance(obj,dict):raise ValueError('A JSON object is required')
    return obj

def validate(obj,evidence):
    if obj.get('action') not in ('keep','trial'):raise ValueError('Choose query, trial or keep')
    if obj.get('evidence_id') not in evidence:raise ValueError('Cite a returned evidence ID')
    val=evidence[obj['evidence_id']]
    path=obj.get('path')
    if not isinstance(path,list) or len(path)<2 or path[0]!='value':raise ValueError('Use a path beginning at value')
    try:
        for part in path:
            if isinstance(val,list) and (type(part)!=int or part<0):raise ValueError('Array index must be a nonnegative integer')
            val=val[part]
    except (TypeError,KeyError,IndexError) as exc:raise ValueError('Evidence path does not exist') from exc
    obs=obj.get('observed')
    if type(val) not in (float,int) or type(obs) not in (float,int) or not math.isclose(val,obs,rel_tol=.005,abs_tol=.0006):
        raise ValueError('Observed number must match the cited field')
    if not isinstance(obj.get('observation'),str) or not obj['observation'].strip():raise ValueError('Write the observation')
    if obj['action']=='keep':
        if not isinstance(obj.get('reason'),str) or not obj['reason'].strip():raise ValueError('Reason required')
        return
    param=obj.get('parameter');value=obj.get('value')
    if param not in CASE['allowed_changes'] or type(value) not in (float,int) or value not in CASE['allowed_changes'][param]:
        raise ValueError('Choose exactly one listed parameter and admissible value')
    if not isinstance(obj.get('hypothesis'),str) or not obj['hypothesis'].strip():raise ValueError('Hypothesis required')
    pred=obj.get('prediction',{})
    if not isinstance(pred,dict):raise ValueError('Prediction object required')
    delta=pred.get('expected_delta')
    if pred.get('metric') not in ('iou_gain','mae_change_L') or type(delta) not in (int,float) or not math.isfinite(delta) or delta==0 or pred.get('direction')!=('increase' if delta>0 else 'decrease'):
        raise ValueError('Provide a signed nonzero delta and its direction for an admissible metric')

def main():
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    p.add_argument('weights',type=Path)
    a=p.parse_args()
    a.folder=a.folder.resolve()
    os.environ.update(CUDA_VISIBLE_DEVICES=CASE['target_gpu'],HF_HUB_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',TOKENIZERS_PARALLELISM='false',HF_HUB_DISABLE_PROGRESS_BARS='1')
    vendor = os.environ.get("PHYSICALAI_DEPENDENCIES")
    if vendor:
        sys.path.insert(0,vendor)
    import torch
    import transformers
    from transformers import AutoProcessor,Qwen3VLForConditionalGeneration
    from card import verify_card
    card=verify_card()
    free_mib = int(next(row[2] for row in card['inventory'] if row[1] == CASE['target_gpu']))
    if free_mib < 22000:
        raise RuntimeError('Not enough free memory on selected GPU')
    if torch.cuda.device_count()!=1 or str(torch.cuda.get_device_properties(0).uuid).lower().removeprefix('gpu-')!=CASE['target_gpu'].lower().removeprefix('gpu-'):
        raise RuntimeError('Incorrect inference GPU')
    from evidence import Run,query
    baseline=Run(a.folder/'discovery','baseline')
    ref=Run(a.folder/'discovery','reference')
    model=Qwen3VLForConditionalGeneration.from_pretrained(a.weights,dtype=torch.bfloat16,device_map={'':'cuda:0'},local_files_only=True).eval()
    processor=AutoProcessor.from_pretrained(a.weights,local_files_only=True)
    tokenizer=processor.tokenizer
    header={k:CASE[k] for k in ['case','height_m','domain_m','boxes_m','baseline','reference','allowed_changes','t_window_s','objective_region_m','primary','water_error','budget','adjudication']}
    source=dict(model=CASE['weights'],revision=CASE['revision'],gpu=card,dtype=str(model.dtype),torch=torch.__version__,transformers=transformers.__version__,generation={'do_sample':False,'max_new_tokens':2048},input_type='text and numerical query results',solver_data={k:v.meta['sha256'] for k,v in [('baseline',baseline),('reference',ref)]})
    folder=a.folder/'model'
    save_new(folder/'invocation.json',source)
    evidence={};history=[];repairs=0
    while True:
        prompt=GUIDE+'\nCASE\n'+json.dumps(header)+'\nTRANSCRIPT\n'+json.dumps(history,ensure_ascii=False)+'\nReturn your next action.'
        packed=tokenizer.apply_chat_template([{'role':'user','content':prompt}],tokenize=True,add_generation_prompt=True,return_tensors='pt',return_dict=True).to('cuda:0')
        with torch.inference_mode():
            out=model.generate(**packed,do_sample=False,max_new_tokens=2048)
        try:
            answer=final_assessment(tokenizer.decode(out[0,packed.input_ids.shape[1]:],skip_special_tokens=False))
        except ValueError:
            answer=""
        idx=len(history)+1
        save_new(folder/f'turn-{idx:02}.json',dict(utc=utc(),prompt=prompt,answer=answer,generated_tokens=int(out.shape[1]-packed.input_ids.shape[1])))
        try:
            cmd=parse(answer)
            if cmd.get('action')=='query':
                if len(evidence)>=CASE['budget']['evidence_calls_max']:raise ValueError('Query budget exhausted; trial or keep required')
                reply=compact(query(cmd,baseline,ref))
                key=f'Q{len(evidence)+1}'
                evidence[key]=reply
                save_new(folder/(key+'.json'),dict(utc=utc(),request=cmd,result=reply))
                history.append(dict(request=cmd,evidence_id=key,result=reply))
                print('MODEL',key,cmd.get('tool'),flush=True)
                continue
            validate(cmd,evidence)
            save_new(a.folder/'proposal.json',dict(status='valid',utc=utc(),action=cmd,
                evidence_calls=len(evidence),automatic_repairs=repairs,model_invocation_sha256=digest(folder/'invocation.json')))
            print('MODEL decision:',cmd['action'],flush=True)
            break
        except (ValueError,TypeError,KeyError,IndexError) as exc:
            history.append(dict(answer=answer,protocol_error=str(exc)))
            if repairs>=CASE['budget']['format_repairs_max']:
                save_new(a.folder/'proposal.json',dict(status='protocol_failure',utc=utc(),action={'action':'keep'},error=str(exc),evidence_calls=len(evidence),automatic_repairs=repairs))
                break
            repairs+=1
            print('Bounded protocol retry:',exc,flush=True)

if __name__=='__main__':main()
