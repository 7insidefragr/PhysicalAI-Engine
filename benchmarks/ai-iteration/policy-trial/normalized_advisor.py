"""Accept equivalent wire spellings without filling in missing scientific decisions."""
import re
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import compact_advisor
from advisor import parse as parse_json
from compact_advisor import policy_dialogue


def decode(answer):
    text = answer.strip()
    label = re.match(r"^(QUERY|TRIAL|KEEP)\s+(?=\{)",text)
    obj = parse_json(text[label.end():] if label else text)
    if label and label[1].lower()!=obj.get("action"):
        raise ValueError("Action label and JSON disagree")
    if obj.get("action")=="query" and isinstance(obj.get("args"),dict):
        args = obj["args"]
        for alias,key in [("region_m","region"),("window_s","window")]:
            if alias in args:
                if key in args and args[key]!=args[alias]:
                    raise ValueError("Conflicting query scope")
                args[key] = args.pop(alias)
        corners=args.get("region")
        if isinstance(corners,list) and len(corners)==6 and all(type(x) in (int,float) for x in corners):
            args["region"] = [corners[:3],corners[3:]]
    return obj


if __name__=="__main__":
    policy_dialogue.parse = decode
    policy_dialogue.main()
