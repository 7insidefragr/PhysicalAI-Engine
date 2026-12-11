"""Load, validate and normalize scene specs. Every problem becomes a structured, fixable issue.

Issues look like::

    {"severity": "error", "path": "/fluid/regions/0/level", "code": "outside_domain",
     "message": "...what is wrong...", "hint": "...how to fix it..."}

``path`` is a JSON Pointer into the submitted document so an agent can patch exactly that field.
"""
from __future__ import annotations

import copy
import difflib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

SCHEMA_PATH = Path(__file__).with_name("scene-v1.schema.json")
SPEC_VERSION = "1.0"
DEFAULT_WALLS = dict(x_min="slip", x_max="slip", y_min="slip", y_max="slip", z_min="slip", z_max="open")


class SceneError(ValueError):
    """Raised with the full issue list when a scene cannot be built or run."""

    def __init__(self, issues):
        self.issues = [i for i in issues if i["severity"] == "error"]
        lines = [f"{i['path'] or '/'}: {i['message']}" for i in self.issues]
        super().__init__("Invalid scene spec:\n  " + "\n  ".join(lines))


def issue(path, code, message, hint="", severity="error"):
    return dict(severity=severity, path=path, code=code, message=message, hint=hint)


@lru_cache(maxsize=1)
def schema():
    return json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))


def load_document(source, base_dir=None):
    """Accept a dict, a JSON/YAML string, or a path. Returns (document, base_dir).

    Relative geometry paths resolve against the scene file's folder, else ``base_dir``, else the cwd.
    """
    default = Path(base_dir).resolve() if base_dir else Path.cwd()
    if isinstance(source, dict):
        return copy.deepcopy(source), default
    text, base = None, default
    if isinstance(source, Path) or (isinstance(source, str) and "\n" not in source and len(source) < 4096
                                    and Path(source).suffix.lower() in (".json", ".yaml", ".yml")):
        path = Path(source)
        if not path.is_file():
            raise SceneError([issue("", "file_not_found", f"Scene file not found: {path}")])
        text, base = path.read_text(encoding="utf-8"), path.resolve().parent
        yaml_file = path.suffix.lower() in (".yaml", ".yml")
    else:
        text, yaml_file = str(source), not str(source).lstrip().startswith("{")
    if yaml_file:
        try:
            import yaml
        except ImportError:
            raise SceneError([issue("", "yaml_unavailable", "YAML scene given but PyYAML is not installed",
                                    "Send the scene as JSON, or `pip install pyyaml`.")]) from None
        try:
            doc = yaml.safe_load(text)
        except yaml.YAMLError as error:
            raise SceneError([issue("", "parse_error", f"YAML parse error: {error}")]) from None
    else:
        try:
            doc = json.loads(text)
        except json.JSONDecodeError as error:
            raise SceneError([issue("", "parse_error", f"JSON parse error at line {error.lineno} column "
                                    f"{error.colno}: {error.msg}", "Send strict JSON: double quotes, no comments, "
                                    "no trailing commas.")]) from None
    if not isinstance(doc, dict):
        raise SceneError([issue("", "not_an_object", "The scene must be a JSON object")])
    return doc, base


def _pointer(parts):
    return "".join("/" + str(p).replace("~", "~0").replace("/", "~1") for p in parts)


def _resolve(ref):
    node = schema()
    for part in ref.lstrip("#/").split("/"):
        node = node[part]
    return node


def _describe_error(error):
    """Turn one jsonschema error into an agent-actionable issue (recursing into oneOf branches)."""
    if error.validator == "oneOf" and isinstance(error.instance, dict) and error.context:
        branches = error.validator_value
        types = []
        for k, branch in enumerate(branches):
            branch = _resolve(branch["$ref"]) if "$ref" in branch else branch
            types.append(branch.get("properties", {}).get("type", {}).get("const"))
        given = error.instance.get("type")
        if given in types:
            index = types.index(given)
            picked = [e for e in error.context if e.relative_schema_path and e.relative_schema_path[0] == index]
            out = []
            for sub in picked:
                out.extend(_describe_error(sub))
            if out:
                return out
        valid = [t for t in types if t]
        if valid:
            return [issue(_pointer(error.absolute_path) + "/type", "unknown_type",
                          f"\"type\" is {json.dumps(given)}; it must be one of {valid}",
                          "Set \"type\" to one of the listed values and supply that variant's required fields.")]
    path = _pointer(error.absolute_path)
    v = error.validator
    if v == "required":
        name = error.message.split("'")[1] if "'" in error.message else error.message
        return [issue(path, "missing_field", f"Missing required field \"{name}\"",
                      _field_hint(error, name))]
    if v == "additionalProperties":
        allowed = sorted(error.schema.get("properties", {}))
        extras = [k for k in error.instance if k not in allowed]
        out = []
        for extra in extras:
            close = difflib.get_close_matches(extra, allowed, n=1)
            hint = f"Did you mean \"{close[0]}\"? " if close else ""
            out.append(issue(f"{path}/{extra}", "unknown_field", f"Unknown field \"{extra}\"",
                             hint + f"Allowed fields here: {allowed}."))
        return out
    if v in ("enum", "const"):
        options = error.validator_value if v == "enum" else [error.validator_value]
        return [issue(path, "invalid_value", f"{json.dumps(error.instance)} is not allowed; use one of {options}")]
    if v in ("minItems", "maxItems") and isinstance(error.instance, list):
        return [issue(path, "wrong_length", error.message,
                      "Vectors are [x, y, z] (3 numbers) or [x, y] (2 numbers), metres.")]
    if v == "type":
        shown = json.dumps(error.instance)[:60]
        return [issue(path, "wrong_type", f"{shown} should be of type {error.validator_value}",
                      "Numbers must be JSON numbers (no units, no quotes), e.g. 0.55 not \"0.55 m\".")]
    if v == "pattern":
        return [issue(path, "invalid_format", error.message, error.schema.get("description", ""))]
    return [issue(path, "schema_" + str(v), error.message, error.schema.get("description", ""))]


def _field_hint(error, name):
    props = error.schema.get("properties", {})
    if name in props:
        node = props[name]
        if "$ref" in node:
            node = {**_resolve(node["$ref"]), **{k: v for k, v in node.items() if k != "$ref"}}
        return node.get("description", "")
    return ""


def schema_issues(doc):
    from jsonschema import Draft202012Validator
    validator = Draft202012Validator(schema())
    issues = []
    for error in sorted(validator.iter_errors(doc), key=lambda e: list(map(str, e.absolute_path))):
        issues.extend(_describe_error(error))
    unique = {(i["path"], i["message"]): i for i in issues}
    return list(unique.values())


def normalize(doc):
    """Return a copy with every default filled in explicitly."""
    s = copy.deepcopy(doc)
    s.setdefault("name", "scene")
    s.setdefault("gravity", [0.0, 0.0, -9.81])
    s["domain"]["walls"] = {**DEFAULT_WALLS, **s["domain"].get("walls", {})}
    s["domain"].setdefault("wall_particles", True)
    s.setdefault("geometry", [])
    for body in s["geometry"]:
        body.setdefault("role", "obstacle")
        body.setdefault("sampling", "auto")
        body.setdefault("wall_layers", 3)
        if body["shape"]["type"] == "mesh":
            body["shape"].setdefault("unit", "m")
    fluid = s["fluid"]
    material = {"density": 1000.0, "kinematic_viscosity": 1e-6, "surface_tension": 0.0}
    material.update(fluid.get("material", {}))
    fluid["material"] = material
    fluid.setdefault("initial_velocity", [0.0, 0.0, 0.0])
    sim = s["simulation"]
    for key, value in dict(output_interval=0.025, backend="auto", max_particles=2_000_000, cfl=0.24,
                           artificial_viscosity=0.02, seed=0).items():
        sim.setdefault(key, value)
    s.setdefault("inflows", [])
    for inflow in s["inflows"]:
        inflow.setdefault("start", 0.0)
        inflow.setdefault("end", sim["duration"])
    out = s["outputs"]
    out.setdefault("fluid_volume", True)
    if "free_surface" in out:
        out["free_surface"].setdefault("particles", False)
    return s


def semantic_issues(s):
    """Cross-field checks that JSON Schema cannot express. ``s`` must be normalized."""
    issues = []
    lo, hi = np.asarray(s["domain"]["min"], float), np.asarray(s["domain"]["max"], float)
    sim = s["simulation"]
    spacing = sim["particle_spacing"]
    if np.any(hi <= lo):
        issues.append(issue("/domain", "empty_domain", f"domain.max {hi.tolist()} must exceed domain.min "
                            f"{lo.tolist()} on every axis"))
        return issues
    size = hi - lo
    if spacing > size.min() / 4:
        issues.append(issue("/simulation/particle_spacing", "spacing_too_coarse",
                            f"particle_spacing {spacing} m leaves fewer than 4 particles across the smallest "
                            f"domain dimension ({size.min():.4g} m)",
                            f"Use particle_spacing <= {size.min() / 10:.4g} m."))
    cells = np.prod(np.ceil(size / (2 * spacing)))
    if cells > 5e7:
        issues.append(issue("/simulation/particle_spacing", "grid_too_large",
                            f"The neighbour grid would need {cells:.3g} cells", "Shrink the domain or increase "
                            "particle_spacing."))
    frames = sim["duration"] / sim["output_interval"]
    if abs(frames - round(frames)) > 1e-6 * max(1, frames) or round(frames) < 1:
        n = max(1, round(frames))
        issues.append(issue("/simulation/duration", "duration_not_multiple",
                            f"duration {sim['duration']} s is not a whole multiple of output_interval "
                            f"{sim['output_interval']} s", f"Use duration {n * sim['output_interval']:.6g} s "
                            f"({n} frames) or change output_interval."))
    g = np.linalg.norm(s["gravity"])
    if not 0 < g < 100:
        issues.append(issue("/gravity", "gravity_unusual", f"|gravity| = {g:.3g} m/s^2",
                            "Earth gravity is [0, 0, -9.81] with z up.", "warning" if g < 100 else "error"))
    mat = s["fluid"]["material"]
    if not 500 <= mat["density"] <= 20000:
        issues.append(issue("/fluid/material/density", "density_unusual",
                            f"density {mat['density']} kg/m^3 is outside 500-20000", "Water is 1000 kg/m^3.",
                            "warning"))
    if mat["kinematic_viscosity"] > 1e-2:
        issues.append(issue("/fluid/material/kinematic_viscosity", "viscosity_high",
                            "Very viscous liquids need a much smaller time step than the solver estimates "
                            "and may be slow or unstable.", "Water is 1e-6 m^2/s.", "warning"))
    # identifiers
    seen = {}
    groups = [("/geometry", s["geometry"]), ("/inflows", s["inflows"])]
    groups += [(f"/outputs/{k}", s["outputs"].get(k, [])) for k in ("wave_gauges", "pressure_probes", "forces")]
    for base, items in groups:
        for k, item in enumerate(items):
            ident = item["id"]
            if ident in seen:
                issues.append(issue(f"{base}/{k}/id", "duplicate_id", f"id \"{ident}\" is already used at "
                                    f"{seen[ident]}", "Give every geometry body, inflow and output a unique id."))
            seen.setdefault(ident, f"{base}/{k}/id")
    bodies = {b["id"] for b in s["geometry"]}
    if s["domain"].get("wall_particles", True):
        bodies |= {f"domain.{face}" for face, kind in s["domain"]["walls"].items() if kind == "slip"}
    for k, force in enumerate(s["outputs"].get("forces", [])):
        if force["geometry"] not in bodies:
            close = difflib.get_close_matches(force["geometry"], sorted(bodies), n=1)
            issues.append(issue(f"/outputs/forces/{k}/geometry", "unknown_geometry",
                                f"No geometry body with id \"{force['geometry']}\"",
                                (f"Did you mean \"{close[0]}\"? " if close else "") + f"Known ids: {sorted(bodies)}."))
    for k, body in enumerate(s["geometry"]):
        shp = body["shape"]
        if shp["type"] == "box" and np.any(np.asarray(shp["max"]) <= np.asarray(shp["min"])):
            issues.append(issue(f"/geometry/{k}/shape", "empty_box", "box max must exceed min on every axis"))
    for k, region in enumerate(s["fluid"]["regions"]):
        path = f"/fluid/regions/{k}"
        if region["type"] == "box" and np.any(np.asarray(region["max"]) <= np.asarray(region["min"])):
            issues.append(issue(path, "empty_box", "box max must exceed min on every axis"))
        if region["type"] == "fill_level" and not lo[2] < region["level"] <= hi[2]:
            issues.append(issue(f"{path}/level", "outside_domain",
                                f"level {region['level']} m is outside the domain z range [{lo[2]}, {hi[2]}]",
                                "level is the absolute z of the still-water surface, not a depth."))
    for k, gauge in enumerate(s["outputs"].get("wave_gauges", [])):
        if not (lo[0] <= gauge["x"] <= hi[0] and lo[1] <= gauge["y"] <= hi[1]):
            issues.append(issue(f"/outputs/wave_gauges/{k}", "outside_domain",
                                f"gauge ({gauge['x']}, {gauge['y']}) is outside the domain footprint"))
    for k, probe in enumerate(s["outputs"].get("pressure_probes", [])):
        p = np.asarray(probe["position"])
        if np.any(p < lo) or np.any(p > hi):
            issues.append(issue(f"/outputs/pressure_probes/{k}/position", "outside_domain",
                                f"probe {p.tolist()} is outside the domain"))
    hm = s["outputs"].get("free_surface", {}).get("height_map")
    if hm:
        if hm["resolution"] < spacing:
            issues.append(issue("/outputs/free_surface/height_map/resolution", "height_map_too_fine",
                                f"resolution {hm['resolution']} m is finer than particle_spacing {spacing} m",
                                "It adds cost without detail. Use resolution >= particle_spacing.", "warning"))
        nx = (hm.get("max", hi[:2])[0] - hm.get("min", lo[:2])[0]) / hm["resolution"]
        ny = (hm.get("max", hi[:2])[1] - hm.get("min", lo[:2])[1]) / hm["resolution"]
        if nx < 1 or ny < 1:
            issues.append(issue("/outputs/free_surface/height_map", "height_map_empty",
                                f"The height map has no sample along {'x' if nx < 1 else 'y'}: max must exceed min "
                                "by at least one resolution step", "Check min/max or use a smaller resolution."))
        elif nx * ny > 250_000:
            issues.append(issue("/outputs/free_surface/height_map/resolution", "height_map_too_large",
                                f"the height map would have {nx * ny:.3g} points", "Use a coarser resolution."))
    for k, inflow in enumerate(s["inflows"]):
        path = f"/inflows/{k}"
        a, b = np.asarray(inflow["min"], float), np.asarray(inflow["max"], float)
        if np.any(b <= a):
            issues.append(issue(path, "empty_box", "inflow max must exceed min on every axis"))
            continue
        if np.any(a < lo - 1e-9) or np.any(b > hi + 1e-9):
            issues.append(issue(path, "outside_domain", "inflow box must lie inside the domain"))
        axis = "xyz".index(inflow["direction"][1])
        if b[axis] - a[axis] < 3 * spacing * (1 - 1e-9):
            issues.append(issue(path, "inflow_too_short",
                                f"inflow box is {b[axis] - a[axis]:.4g} m long in the flow direction, under 3 "
                                f"particle spacings ({3 * spacing:.4g} m)", "Lengthen the box along the flow."))
        if not inflow["start"] < inflow["end"]:
            issues.append(issue(path, "inflow_window", "inflow start must be before end"))
        if inflow["end"] > sim["duration"] + 1e-9:
            issues.append(issue(f"{path}/end", "inflow_window", "inflow end is after the simulation ends",
                                severity="warning"))
        outlet = any(v == "open" for k2, v in s["domain"]["walls"].items() if k2 != "z_max")
        if not outlet and k == 0:
            issues.append(issue("/domain/walls", "no_outlet",
                                "Liquid flows in but every side wall is closed; the domain will fill up",
                                "Set the downstream face to \"open\" if the flow should leave.", "warning"))
    return issues


def check(source, base_dir=None):
    """Parse + schema + semantic validation. Returns (normalized spec or None, issues, base_dir)."""
    try:
        doc, base = load_document(source, base_dir)
    except SceneError as error:
        return None, error.issues, Path.cwd()
    issues = schema_issues(doc)
    if issues:
        return None, issues, base
    spec = normalize(doc)
    issues = semantic_issues(spec)
    return spec, issues, base


def has_errors(issues):
    return any(i["severity"] == "error" for i in issues)


def frame_count(spec):
    sim = spec["simulation"]
    return int(round(sim["duration"] / sim["output_interval"]))

