"""Regressions for shared strategy trials, signed physical forecasts and scoped activation."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]/"benchmarks"/"ai-iteration"
sys.path.insert(0,str(ROOT/"policy-trial"))
sys.path.insert(0,str(ROOT))
from forecast import physical_verdict, sha
from policies import configurations, decide, schedule
from predict_verified import approved


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.case = json.loads((ROOT/"policy-trial"/"central-gap-054.json").read_bytes())

    def test_same_settings_share_both_restarts(self):
        for value, label, count in [(30,"fixed",6),(32,"ai",8)]:
            proposal = dict(status="valid",action=dict(action="trial",parameter="fluid_mm",value=value))
            settings, labels = configurations(self.case, proposal)
            self.assertEqual(labels["ai"],label)
            self.assertEqual(len(set(schedule(settings))),count)

    def test_protocol_failure_and_paired_cost(self):
        a = dict(qualifies=True,solve_s=[4,5])
        f = dict(qualifies=True,solve_s=[5,6])
        labels = dict(ai="ai",fixed="fixed")
        rule = self.case["policy_comparison"]
        self.assertEqual(decide(a,f,labels,rule,False),"ai_protocol_failure")
        self.assertEqual(decide(a,f,labels,rule,True),"ai_cheaper_at_target")
        a["solve_s"][1] = 6
        self.assertEqual(decide(a,f,labels,rule,True),"both_qualify_no_clear_cost_advantage")

    def test_signed_volume_counts_only_selected_frames_and_box(self):
        case = dict(duration_s=.05,output_interval_s=.025,domain_m=[[0,0,0],[3,1,1]])
        claim = dict(region_m=[[0,0,0],[1,1,1]],window_s=[.025,.05],quantity="mean_water_volume_L",
                     comparison="candidate_minus_baseline",direction="decrease")
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            inputs = {}
            for i in (1,2):
                for name, x in [("baseline",[2.,2.,0.]), ("trial",[2.,0.,0.])]:
                    key = name+str(i)
                    path = folder/(key+".npz")
                    frames = {f"position_{j:05d}":np.array([[v,0,0]]) for j,v in enumerate(x)}
                    np.savez(path,time=[0,.025,.05],volume=.001,**frames)
                    inputs[key] = sha(path)
            result = physical_verdict(claim,case,folder,("baseline","trial"),inputs,.01)
            self.assertEqual(result["status"],"failed")
            self.assertEqual([r["delta_L"] for r in result["repeats"]],[.5,.5])

    def test_activation_is_case_scoped(self):
        self.assertEqual(approved("staggered-baffles-052")["fluid_mm"],30)
        with self.assertRaises(ValueError):
            approved("central-gap-054")
