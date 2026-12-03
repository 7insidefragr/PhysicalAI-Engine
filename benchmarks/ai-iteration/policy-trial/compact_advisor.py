"""Second prospective run with one complete response template per action."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import policy_dialogue

policy_dialogue.GUIDE = """Investigate this development case using numeric evidence. Choose the location and evidence yourself. Improve spatial agreement with an independent numerical reference under the given warm solve budget. The development target is IoU >= 0.40, regional volume MAE <= 5 L, solve <= 8 s on every validation pairing. A cheaper setting meeting those goals is useful. The independent validation data are unavailable. Fluid starts at rest in x >= 1.992 m.
Return exactly one JSON object. Copy the full matching template. Replace placeholders with your choice. Keep each prose field to one sentence. Do not put a required top-level field inside another field.
QUERY {"action":"query","tool":"TOOL","args":{}}
TRIAL {"action":"trial","parameter":"PARAMETER","value":NUMBER,"evidence_id":"Q_ID","path":["value","FIELD"],"observed":NUMBER,"observation":"one measured discrepancy","hypothesis":"one causal conjecture","prediction":{"metric":"METRIC","direction":"SIGN","expected_delta":NUMBER},"physical_prediction":{"quantity":"mean_water_volume_L","region_m":[[X0,Y0,Z0],[X1,Y1,Z1]],"window_s":[START,END],"comparison":"candidate_minus_baseline","direction":"PHYSICAL_SIGN"}}
KEEP {"action":"keep","evidence_id":"Q_ID","path":["value","FIELD"],"observed":NUMBER,"observation":"one measured fact","reason":"one reason to keep the baseline"}
Begin with a query. You have at most three successful queries, one admissible scalar intervention, two automatic format repairs. The allowed solver values are in CASE. Cite a numeric value using its exact path (including integer array indices if needed). For a trial, metric is iou_gain or mae_change_L, sign is increase/decrease, expected_delta is signed candidate minus baseline. Predict the physical quantity separately: raw regional water volume in litres averaged over the saved samples in your inclusive time window. Physical sign is increase/decrease/unchanged relative to baseline, with a 0.01 L dead band. For keep, give a reason that supports retaining the existing setting.
Tools: metrics returns pooled 3D IoU, water MAE in litres, mean test/reference volume, counts and warm solve time. timeseries returns those numbers per frame. partition splits the requested region on axis x/y/z into 2..6 bins. exchange returns water entering/leaving the box by particle ID. velocity returns mean interval XYZ velocity. All accept optional region (two XYZ corners) and window (seconds); defaults are the objective region and time window. Only partition takes axis and bins. No independent experimental truth is available for this case."""

if __name__=="__main__":
    policy_dialogue.main()
