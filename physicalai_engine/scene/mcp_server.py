"""MCP server exposing the scene tools over stdio.

Claude Desktop / Claude Code config::

    {"mcpServers": {"physicalai-scene": {"command": "python",
                                          "args": ["-m", "physicalai_engine.scene", "mcp"]}}}
"""
from typing import Optional

from . import tools


def build_server():
    try:
        from mcp.server.fastmcp import FastMCP
    except ImportError as error:  # pragma: no cover - optional dependency
        raise SystemExit("The MCP server needs the `mcp` package: pip install 'physicalai-engine[agent]'") from error
    server = FastMCP("physicalai-scene", instructions=(
        "Simulate free-surface water flows (dam breaks, sloshing, impacts on obstacles, inflows) from CAD/STL "
        "geometry. Call get_scene_guide first, inspect_geometry for each CAD file, then validate_scene until valid, "
        "then run_scene."))
    defs = {d["name"]: d for d in tools.definitions()}

    @server.tool(name="get_scene_guide", description=defs["get_scene_guide"]["description"])
    def get_scene_guide() -> dict:
        return tools.get_scene_guide()

    @server.tool(name="inspect_geometry", description=defs["inspect_geometry"]["description"])
    def inspect_geometry(path: str, unit: str = "m", transform: Optional[dict] = None,
                         base_dir: Optional[str] = None) -> dict:
        return tools.inspect_geometry(path, unit, transform, base_dir)

    @server.tool(name="validate_scene", description=defs["validate_scene"]["description"] +
                 " The `scene` argument follows the schema returned by get_scene_guide.")
    def validate_scene(scene: Optional[dict] = None, scene_path: Optional[str] = None,
                       base_dir: Optional[str] = None) -> dict:
        return tools.validate_scene(scene=scene, scene_path=scene_path, base_dir=base_dir)

    @server.tool(name="run_scene", description=defs["run_scene"]["description"])
    def run_scene(output_dir: str, scene: Optional[dict] = None, scene_path: Optional[str] = None,
                  base_dir: Optional[str] = None, backend: Optional[str] = None) -> dict:
        return tools.run_scene(output_dir, backend, scene=scene, scene_path=scene_path, base_dir=base_dir)

    return server


def serve():
    build_server().run()
