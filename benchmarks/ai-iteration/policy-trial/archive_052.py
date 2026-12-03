"""Apply one explicitly retrospective annotation to the unmodified 0.52 m proposal."""
import argparse
import json
from pathlib import Path

from forecast import physical_verdict, read, sha

EXPECTED_PROPOSAL = "77c74aec4db87244e592bd4e8c043da6bbb47a5ee0d446059385711784b31060"
CLAIM_TEXT = "will decrease the test volume, bringing it closer to the reference volume of 35.86 L"


def replay(root):
    run = root/"run-001"
    decision = read(run/"decision.json")
    proposal = read(run/"proposal.json")
    seal = read(run/"proposal-seal.json")
    if not (sha(run/"proposal.json") == seal["proposal_sha256"] == decision["proposal_sha256"] == EXPECTED_PROPOSAL):
        raise ValueError("Expected the original sealed 0.52 m proposal")
    if CLAIM_TEXT not in proposal["action"]["hypothesis"]:
        raise ValueError("Expected the quoted physical hypothesis")
    case = read(root/"case.json")
    evidence = read(run/"model/Q1.json")["result"]
    claim = dict(quantity="mean_water_volume_L", comparison="candidate_minus_baseline", direction="decrease",
                 region_m=evidence["region_m"], window_s=evidence["time_s"])
    physical = physical_verdict(claim, case, run/"validation", ("baseline","trial"), decision["input_sha256"], .01)
    pred = proposal["action"]["prediction"]
    deltas = [p["trial"]["volume_mae_L"] - p["baseline"]["volume_mae_L"] for p in decision["pairs"]]
    assert pred["metric"] == "mae_change_L" and pred["direction"] == "decrease"
    return dict(case=case["case"], configuration=decision["status"], metric_prediction=pred,
                metric_deltas_L=deltas, metric_direction_matches=[d<0 for d in deltas],
                physical_prediction=physical, source_quote=CLAIM_TEXT, proposal_sha256=EXPECTED_PROPOSAL,
                provenance="Human transcription of the sealed prose after the run. Region/window come from Q1. New trials require a structured claim before validation.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    args = p.parse_args()
    print(json.dumps(replay(args.archive),indent=2))
