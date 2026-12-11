"""Agent-facing tools: definitions (Anthropic / OpenAI function-calling / MCP) and their handlers.

Typical agent loop::

    inspect_geometry(path)          # read bounds/units of each CAD file the user gave
    validate_scene(scene)           # repeat until "valid": true, fixing each error at its JSON path
    run_scene(scene, output_dir)    # returns summaries; full series are in output_dir/results.json
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

from . import geometry, runner, spec as specmod

GUIDE = Path(__file__).with_name("AGENT_GUIDE.md")

_SCENE_DOC = ("The scene spec object (schema physicalai-engine scene v1). Provide either `scene` or `scene_path`. "
              "Relative geometry paths in an inline `scene` resolve against `base_dir` (default: the server's working "
              "directory).")


def _scene_input(extra_props=None, required=None):
    root = specmod.schema()
    scene_schema = {k: v for k, v in root.items() if k not in ("$schema", "$id", "$defs")}
    scene_schema["description"] = _SCENE_DOC + " " + root["description"]
    props = {
        "scene": scene_schema,
        "scene_path": {"type": "string", "description": "Path to a scene .json/.yaml file instead of `scene`."},
        "base_dir": {"type": "string", "description": "Folder that relative geometry paths in `scene` refer to."},
    }
    props.update(extra_props or {})
    out = {"type": "object", "properties": props, "$defs": copy.deepcopy(root["$defs"])}
    if required:
        out["required"] = required
    return out


def definitions():
    """Tool list in neutral form: name, description, input_schema (JSON Schema 2020-12)."""
    return [
        dict(name="get_scene_guide",
             description="Return the authoring guide for scene specs: conventions (SI units, z up), how to map a "
                         "user's description and CAD files to a spec, worked examples and common mistakes. Call once "
                         "before writing your first scene.",
             input_schema={"type": "object", "properties": {}}),
        dict(name="inspect_geometry",
             description="Read a CAD/mesh file (STL, OBJ, STEP, IGES) and report its bounding box in metres after the "
                         "given unit and transform, its size, whether it is watertight (closed), triangle count, and a "
                         "unit hint when the size looks like millimetres. Use this before placing liquid or probes "
                         "relative to a part.",
             input_schema={"type": "object", "required": ["path"], "properties": {
                 "path": {"type": "string", "description": "File path (absolute, or relative to base_dir)."},
                 "unit": {"enum": list(geometry.UNIT_SCALE), "default": "m",
                          "description": "Unit of the coordinates in the file."},
                 "transform": copy.deepcopy(specmod.schema()["$defs"]["transform"]),
                 "base_dir": {"type": "string"}}}),
        dict(name="validate_scene",
             description="Check a scene spec without running it. Returns valid, errors and warnings (each with a JSON "
                         "Pointer `path`, a `code`, a `message` and a `hint` saying how to fix it) and, when valid, a "
                         "`plan` with particle counts, time step and a work estimate. Fix every error and call again "
                         "until valid is true. Warnings do not block a run but mention them to the user.",
             input_schema=_scene_input()),
        dict(name="run_scene",
             description="Validate and run a scene on the GPU (or CPU). Blocks until finished. Returns per-output "
                         "summaries (max, time of max, final) and the path of results.json, which holds every time "
                         "series. Check the plan's work_units first: large scenes can take minutes to hours.",
             input_schema=_scene_input({
                 "output_dir": {"type": "string", "description": "New or empty folder for results."},
                 "backend": {"enum": ["auto", "cuda", "cpu"], "description": "Override simulation.backend."}},
                 ["output_dir"])),
    ]


def anthropic_tools():
    return definitions()


def openai_tools():
    return [{"type": "function", "function": {"name": d["name"], "description": d["description"],
                                              "parameters": d["input_schema"]}} for d in definitions()]


# ---------------------------------------------------------------------------- handlers

def _source(args):
    if args.get("scene") is not None and args.get("scene_path"):
        return None, dict(valid=False, errors=[specmod.issue("", "ambiguous_input",
                                                            "Give either scene or scene_path, not both")])
    if args.get("scene_path"):
        return Path(args["scene_path"]), None
    if args.get("scene") is None:
        return None, dict(valid=False, errors=[specmod.issue("", "missing_scene", "Provide scene or scene_path")])
    scene = args["scene"]
    if isinstance(scene, str):
        scene = json.loads(scene)
    return scene, None


def get_scene_guide(**_):
    return dict(guide=GUIDE.read_text(encoding="utf-8"), schema=specmod.schema())


def inspect_geometry(path, unit="m", transform=None, base_dir=None, **_):
    source = dict(type="mesh", path=path, unit=unit)
    if transform:
        source["transform"] = transform
    try:
        return dict(ok=True, **geometry.describe(source, base_dir or "."))
    except geometry.GeometryError as error:
        return dict(ok=False, error=dict(code=error.code, message=error.message, hint=error.hint))


def validate_scene(**args):
    source, problem = _source(args)
    if problem:
        return problem
    report = runner.validate(source, base_dir=args.get("base_dir"))
    report.pop("normalized", None)
    return report


def run_scene(output_dir, backend=None, **args):
    source, problem = _source(args)
    if problem:
        return dict(status="invalid", **problem)
    out = Path(output_dir).resolve()
    if out.exists() and any(out.iterdir()):
        return dict(status="invalid", errors=[specmod.issue("/output_dir", "output_dir_not_empty",
                                                           f"{out} already contains files",
                                                           "Use a new folder for every run.")])
    try:
        results = runner.run(source, out, backend=backend, base_dir=args.get("base_dir"))
    except specmod.SceneError as error:
        return dict(status="invalid", errors=error.issues)
    compact = dict(status=results["status"], backend=results["backend"], wall_time_s=results["wall_time_s"],
                   results_file=str(out / "results.json"), files={k: str(out / v) for k, v in results["files"].items()},
                   plan=results["plan"], warnings=results["warnings"])
    for key, field in (("wave_gauges", "summary_depth_m"), ("pressure_probes", "summary_pa"),
                       ("forces", "summary_magnitude_n")):
        if key in results:
            compact[key] = {ident: {field: v[field]} for ident, v in results[key].items()}
    if "fluid_volume_m3" in results:
        vol = results["fluid_volume_m3"]
        compact["fluid_volume_m3"] = dict(initial=vol[0], final=vol[-1])
    return compact


HANDLERS = dict(get_scene_guide=get_scene_guide, inspect_geometry=inspect_geometry,
                validate_scene=validate_scene, run_scene=run_scene)


def call(name, arguments):
    """Dispatch one tool call (for custom agent loops). Returns a JSON-serializable dict."""
    if name not in HANDLERS:
        return dict(error=f"Unknown tool {name}. Available: {sorted(HANDLERS)}")
    return HANDLERS[name](**(arguments or {}))
