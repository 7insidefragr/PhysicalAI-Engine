"""Assign each configuration one validation label; compare both policies on matched runs."""


def configurations(case, proposal):
    settings = {k:case[k] for k in ("baseline","reference")}
    settings["fixed"] = case["policy_comparison"]["fixed"]
    action = proposal["action"]
    choice = "baseline"
    if proposal["status"] == "valid" and action["action"] == "trial":
        key, value = action["parameter"], action["value"]
        if value not in case["allowed_changes"][key]:
            raise ValueError("Unlisted parameter value")
        candidate = dict(case["baseline"], **{key:value})
        choice = next((k for k,v in settings.items() if v==candidate), "ai")
        settings[choice] = candidate
    return settings, {"ai":choice, "fixed":"fixed"}


def schedule(settings):
    first = ["baseline", "fixed"]
    if "ai" in settings:
        first.append("ai")
    first.append("reference")
    return [s+"1" for s in first]+[s+"2" for s in reversed(first)]


def decide(ai, fixed, labels, rule, valid):
    if not valid:
        return "ai_protocol_failure"
    if labels["ai"] == labels["fixed"]:
        return "same_configuration"
    if ai["qualifies"] != fixed["qualifies"]:
        return "ai_only_qualifies" if ai["qualifies"] else "fixed_only_qualifies"
    if not ai["qualifies"]:
        return "neither_qualifies"
    ratio = 1 - rule["min_paired_saving_fraction"]
    for name, first, second in [("ai", ai, fixed), ("fixed", fixed, ai)]:
        if all(a <= b*ratio for a,b in zip(first["solve_s"], second["solve_s"])):
            return name+"_cheaper_at_target"
    return "both_qualify_no_clear_cost_advantage"
