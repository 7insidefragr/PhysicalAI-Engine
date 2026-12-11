**English** | [简体中文](#简体中文)

# Scene specs: CAD/STL + JSON in, results out

The scene front end lets an LLM agent (or a script) describe a free-surface water problem as a
versioned JSON document, attach CAD geometry, validate it with actionable errors and run it on the
existing Taichi WCSPH solver. The hard-coded Test 02 `Tank` is untouched; scenes use a separate
particle system (`physicalai_engine/scene/solver.py`) built on the same vendored kernels.

```
CAD (STL/OBJ/STEP/IGES) ─┐
                         ├─> scene.json ─> validate (errors + plan) ─> run ─> results.json (+ NPZ)
user's words ─> agent ───┘
```

| Piece | File |
|---|---|
| Schema (JSON Schema 2020-12, `spec_version: "1.0"`) | [`physicalai_engine/scene/scene-v1.schema.json`](../../physicalai_engine/scene/scene-v1.schema.json) |
| Agent authoring guide (conventions, mapping, error codes) | [`physicalai_engine/scene/AGENT_GUIDE.md`](../../physicalai_engine/scene/AGENT_GUIDE.md) |
| Agent tools (Anthropic / OpenAI function calling) | `python -m physicalai_engine.scene tools [--style openai]` |
| MCP server (stdio) | `python -m physicalai_engine.scene mcp` |

## Install

```bash
python -m pip install ".[scene]"          # validation, particles, runs
python -m pip install ".[scene,cad]"      # + STEP/IGES through gmsh
python -m pip install ".[agent]"          # + MCP server
```

## Command line

```bash
python -m physicalai_engine.scene inspect examples/scenes/dam_break_obstacle/obstacle.stl --unit mm
python -m physicalai_engine.scene validate examples/scenes/dam_break_obstacle/scene.json
python -m physicalai_engine.scene run examples/scenes/dam_break_obstacle/scene.json --out runs/dam_break
```

Every command prints JSON. `validate` returns `errors` / `warnings` with a JSON Pointer `path`, a
`code`, a `message` and a `hint`, plus a `plan` (particle counts, time step, work estimate).

## Connect an agent

Claude Desktop / Claude Code (`.mcp.json` or the desktop config):

```json
{"mcpServers": {"physicalai-scene": {"command": "python", "args": ["-m", "physicalai_engine.scene", "mcp"]}}}
```

Custom loop: send `physicalai_engine.scene.tools.anthropic_tools()` (or `openai_tools()`) as the
tool list and dispatch each call with `physicalai_engine.scene.tools.call(name, arguments)`.
Tools: `get_scene_guide`, `inspect_geometry`, `validate_scene`, `run_scene`.

## Examples

| Folder | What it shows |
|---|---|
| [`dam_break_obstacle/`](dam_break_obstacle/) | SPHERIC Test 02 rebuilt from a millimetre STL obstacle: gauges H2/H4, pressure probes, obstacle force, height map, particle replay. The particle set is identical to the hard-coded `Tank` (3,960 liquid particles, 0.6754 m^3). |
| [`channel_pier/`](channel_pier/) | Open channel: inflow at 0.5 m/s, open outlet, 100 mm cylindrical pier from an STL, drag force on the pier. |

`make_geometry.py` regenerates both STL files.

## Checks performed

* Still water, 0.3 m deep, 25 mm spacing, 1 s on CPU: floor force within 1.5 % of the water's weight,
  end-wall force within 1 % of 0.5 rho g h^2 W, pressure within ~10 % of hydrostatic, no volume loss.
* Test 02 at 55 mm on CPU, 2 s: runs stably with no liquid lost. Gauge RMSE against the repository's fine
  (36.67 mm) CUDA run is 6.2 cm (H2) / 3.7 cm (H4), compared with 9.0 / 3.0 cm for the original `Tank`
  on CPU. The same `Tank` differs by 6.8 / 3.2 cm between CPU and CUDA, so the coarse run is chaotic and
  these numbers mean "same quality", not "better".

## Differences from the original Test 02 solver

Scenes default to two numerical changes, both switchable for exact legacy behaviour:

* `domain.wall_particles: true`: slip faces get 3 layers of boundary particles. Clamp-only walls gave
  zero pressure support at the floor, so still water boiled and blew up at finer spacings.
* `simulation.artificial_viscosity: 0.02` (Monaghan alpha). With 0, still water stays noisy.

Set `wall_particles: false` and `artificial_viscosity: 0` to reproduce the legacy setup.

---

## 简体中文

场景前端让 LLM Agent（或脚本）用一份带版本号的 JSON 描述自由液面水流问题，引用 CAD 几何，先校验（错误带 JSON 路径、错误码和修复提示），再在现有的 Taichi WCSPH 求解器上运行。原来写死 Test 02 的 `Tank` 没有改动；场景使用独立的粒子系统，复用同一套求解核。

* **规范**：`physicalai_engine/scene/scene-v1.schema.json`（JSON Schema 2020-12，`spec_version: "1.0"`）
* **给 Agent 的说明**：`physicalai_engine/scene/AGENT_GUIDE.md`（坐标与单位约定、自然语言到字段的映射、分辨率选择、错误码）
* **工具**：`get_scene_guide`、`inspect_geometry`、`validate_scene`、`run_scene`，可作为函数调用定义导出，也可通过 MCP 服务接入
* **几何**：STL（ASCII/二进制）、OBJ；STEP/IGES 通过可选的 gmsh 读取。单位（mm/cm/m/in/ft）和平移旋转缩放在规范里声明
* **输出**：浪高仪水位、点压力、物体或壁面的合力、液面高度图、粒子轨迹、液体体积

安装：`pip install ".[scene]"`，需要 STEP 再加 `cad`，需要 MCP 再加 `agent`。

默认数值设置与原 Test 02 求解器有两处不同：域边界加了 3 层壁面粒子，并加了人工粘性 α=0.02。原求解器只靠位置钳制，底板没有压力支撑，静水会“沸腾”，更细的分辨率下会发散。把 `wall_particles` 设为 false、`artificial_viscosity` 设为 0 即可回到原设置。
