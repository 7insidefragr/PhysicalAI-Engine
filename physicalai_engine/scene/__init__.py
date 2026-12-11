"""Scene spec front end: CAD/STL + a versioned JSON spec -> particles -> WCSPH run -> results.

Python API::

    from physicalai_engine.scene import validate, run
    report = validate("examples/scenes/dam_break_obstacle/scene.json")
    results = run("examples/scenes/dam_break_obstacle/scene.json", "runs/dam_break")

Agents should use :mod:`physicalai_engine.scene.tools` (function-calling definitions) or the
MCP server ``python -m physicalai_engine.scene mcp``.
"""
from .spec import SPEC_VERSION, SceneError, schema
from .runner import run, validate

__all__ = ["SPEC_VERSION", "SceneError", "schema", "run", "validate"]
