"""Cosmos dialogue with a separately scored physical prediction for each trial."""
import argparse
import json
import os
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from advisor import GUIDE as ORIGINAL_GUIDE, compact, parse, utc, validate
from answer_text import final_assessment
from protocol import CASE, digest, save_new
from forecast import validate_claim

GUIDE = ORIGINAL_GUIDE + """
A trial must also include a physical_prediction object alongside the error prediction:
{"quantity":"mean_water_volume_L","region_m":[[x0,y0,z0],[x1,y1,z1]],"window_s":[start,end],"comparison":"candidate_minus_baseline","direction":"increase" or "decrease" or "unchanged"}.
Choose and state the physical region and sampling window before validation. The quantity is the arithmetic mean of raw regional water volume over all saved times in the inclusive window. Make the physical hypothesis in your text agree with this claim. An absolute change of at most 0.01 L counts as unchanged. This claim is evaluated independently of the numerical quality gates and error prediction. Retaining the baseline requires no intervention prediction.
The absolute development target across both restarts and both references is pooled IoU >= 0.40, volume MAE <= 5 L, warm solve <= 8 s. A qualifying lower-cost setting is useful. You do not see validation or alternative-policy results.
"""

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
            if cmd["action"] == "trial":
                validate_claim(cmd.get("physical_prediction"),CASE)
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
