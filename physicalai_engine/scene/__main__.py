"""Command line: schema | tools | inspect | validate | run | mcp. Every command prints JSON."""
import argparse
import json
import sys

from . import tools


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m physicalai_engine.scene", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("schema", help="Print the scene JSON Schema")
    t = sub.add_parser("tools", help="Print agent tool definitions")
    t.add_argument("--style", choices=["anthropic", "openai"], default="anthropic")
    i = sub.add_parser("inspect", help="Report bounds, size and watertightness of a CAD/mesh file")
    i.add_argument("path")
    i.add_argument("--unit", default="m")
    v = sub.add_parser("validate", help="Validate a scene file and print the plan")
    v.add_argument("scene")
    r = sub.add_parser("run", help="Run a scene file")
    r.add_argument("scene")
    r.add_argument("--out", required=True)
    r.add_argument("--backend", choices=["auto", "cuda", "cpu"])
    sub.add_parser("mcp", help="Serve the tools over MCP (stdio). Needs `pip install mcp`.")
    a = p.parse_args(argv)

    if a.command == "schema":
        from .spec import schema
        result = schema()
    elif a.command == "tools":
        result = tools.anthropic_tools() if a.style == "anthropic" else tools.openai_tools()
    elif a.command == "inspect":
        result = tools.inspect_geometry(a.path, a.unit)
    elif a.command == "validate":
        result = tools.validate_scene(scene_path=a.scene)
    elif a.command == "run":
        result = tools.run_scene(a.out, a.backend, scene_path=a.scene)
    else:
        from .mcp_server import serve
        return serve()
    json.dump(result, sys.stdout, indent=2)
    print()
    ok = result.get("valid", result.get("ok", result.get("status", "completed") == "completed")) \
        if isinstance(result, dict) else True
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
