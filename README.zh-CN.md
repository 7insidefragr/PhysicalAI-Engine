[English](README.md) | **简体中文**

# PhysicalAI-Engine

**带学习式输出修正的 GPU WCSPH 求解器，用于自由液面预测。**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.9–3.12](https://img.shields.io/badge/python-3.9--3.12-blue.svg)](pyproject.toml)
[![Benchmark: SPHERIC Test 02](https://img.shields.io/badge/benchmark-SPHERIC%20Test%2002-informational.svg)](https://www.spheric-sph.org/tests/test-02)

状态：`v0.2` —— 单一 benchmark、单一几何、留出水深插值。见[局限](#局限)。

## 用 CAD 描述工况，交给 Agent 驱动

带版本号的 JSON 场景规范可以引用 STL/OBJ/STEP 几何，声明初始水体、入流、出流边界和需要的输出（浪高仪、压力测点、物体或壁面受力、自由液面）。LLM Agent 通过四个工具（`get_scene_guide`、`inspect_geometry`、`validate_scene`、`run_scene`）生成并运行规范，工具既有函数调用定义，也有 MCP 服务。校验会给出每个错误的 JSON 路径和修复方法。[规范、Agent 说明、示例和验证](examples/scenes/README.md)

## AI 自主选参 benchmark

在 0.52 m 双错列挡板工况中，Cosmos 自选证据，提出把流体粒距从 36.67 mm 调到 30 mm。四种配对的撞击区三维 IoU 均提高了 0.082–0.125。候选通过限时验收，模型对区域水量变化方向的解释被复算推翻。[运行记录、八条轨迹和复现入口](benchmarks/ai-iteration/staggered-052/)

0.52 m 的获选配置也可直接用于预测。AI 选档和验证在离线运行，已验收工况直接调用求解器。[物理预测核验与固定 30 mm 对照](benchmarks/ai-iteration/policy-trial/)

## 用配置运行新水深、自动校准水舌

填一份工况配置即可求解、导出三维预测并查看诊断。离线校准共用一套阈值，先查开发和历史轨迹，再验证入选候选。首轮扫完撞击窗口的 13 帧和 10 档阈值，发现低阈值扩大了可见水舌的覆盖。四帧实验录像里的分离飞滴难以辨认，程序因此保留 0.50。独立的 0.60 m 工况已用冻结版本完成预测。[运行方法、粒子数据和结果](benchmarks/test02/calibration/README.md) · [本轮自动决策](benchmarks/test02/calibration/results/offline/decision.json)

## 三维撞击回放

[![同一物理时刻的粗 SPH、粗 SPH 加三维模型、细 SPH](benchmarks/test02/splash/impact.png)](https://raw.githubusercontent.com/7insidefragr/PhysicalAI-Engine/main/benchmarks/test02/splash/three-way.mp4)

点击画面查看三栏同步回放，重点看物理时间 0.50–0.80 秒。中栏与左栏共用粗粒子轨迹，学习模型逐体素重建液面。CUDA 留出工况中，全程全槽相对细 SPH 的交并比从 0.8473 升至 0.8632，但撞击时段障碍物上方的交并比从 0.1260 降至 0.1229。下文的水位误差属于独立的探针模型。[三段回放、逐帧结果和复现命令](benchmarks/test02/splash/README.md)

![SPHERIC Test 02 的 H2 与 H4 水位：实验、粗解、细解、修正结果](benchmarks/test02/water-level.png)

---

## 结果

三维溃坝，SPHERIC Test 02。2 s 物理时间，25 ms 输出间隔，81 帧，两个探针（H2 位于闸门下游，H4 位于原水库内）。每种方法取 3 次独立运行的中位数，同一张 RTX 4080 SUPER。

| 方法 | 粒子数 | 端到端耗时 | H2 RMSE | H4 RMSE | 合并 RMSE |
|---|---:|---:|---:|---:|---:|
| 粗 SPH，55 mm | 3,960 | 5.27 s | 8.21 cm | 2.41 cm | 6.05 cm |
| 粗 SPH + 输出修正 | 3,960 | 5.50 s | 5.84 cm | 2.31 cm | 4.42 cm |
| 同开销对照，53 mm | 4,370 | 6.25 s | 7.55 cm | 2.47 cm | 5.71 cm |
| 细 SPH，36.67 mm | 13,365 | 8.45 s | 5.01 cm | 1.85 cm | 3.78 cm |

读表：

- 修正的代价是 **+0.23 s**，合并 RMSE 降低 **27%**。
- 它支配了 53 mm 对照组：快 **0.75 s**，误差低 **1.29 cm**。
- 细解仍比修正结果准 **0.64 cm**，代价是 **+2.95 s**。这是真实的取舍，不是完胜。

逐次原始数据：[`repeats.csv`](benchmarks/test02/repeats.csv) · [`metrics.json`](benchmarks/test02/metrics.json) · [`simulated.csv`](benchmarks/test02/simulated.csv) · 评测口径见 [`METHOD.md`](benchmarks/test02/METHOD.md)

![各方法三次重复的误差与耗时](benchmarks/test02/error-time.png)

---

## 安装

Python 3.9–3.12。CUDA 后端需要 NVIDIA GPU；CPU 后端无需 GPU。

```bash
git clone https://github.com/7insidefragr/PhysicalAI-Engine.git
cd PhysicalAI-Engine
python -m pip install ".[benchmark]"
```

依赖声明在 [`pyproject.toml`](pyproject.toml)。`benchmark` 附加项引入 `matplotlib` 与 `xlrd`，用于绘图和读取 SPHERIC 工作簿。

## 快速开始

```bash
python -m physicalai_engine.run --backend cuda --model models/test02.json --out runs/prediction.npz
```

```python
import numpy as np

with np.load("runs/prediction.npz") as run:
    print(run["time"][-1])          # 物理时间，秒
    print(run["water_level"][-1])   # H2、H4，单位米
```

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--backend` | `cpu` | `cpu` 或 `cuda` |
| `--spacing` | `0.055` | 粒子间距，米。范围 0.01–0.10 |
| `--height` | `0.55` | 初始水深，米。范围 0.1–0.9 |
| `--duration` | `2.0` | 物理时长，秒 |
| `--interval` | `0.025` | 输出间隔，秒 |
| `--model` | 关闭 | JSON 检查点。省略则只做普通核重建 |
| `--training` | 关闭 | 采集全部 35 个探针，而非仅 2 个水位计 |

检查点自带训练时的粒子间距，间距不符会直接报错，不会静默降级。

## 复现

```bash
python benchmarks/reproduce.py --backend cuda
```

脚本在 0.44 m 与 0.66 m 两组水深上各自推进独立的粗、细解，重新拟合修正模型，再重复执行 0.55 m 留出工况三次；读取官方 SPHERIC 数据包前会校验 SHA-256。输出写入 `runs/reproduction/report/`。已有本地数据包可传 `--archive PATH`。

## 实现

- **求解器。** 均匀点阵上的弱可压 SPH，FP32，三次样条核，支撑半径 `2 × spacing`。每个子步重建邻居分箱；声学时间步向下取整以对齐输出网格。外壁采用滑移投影，固定障碍物用固体粒子表示。
- **特征。** 在每个查询位置沿竖直线采样核占据率，提取五个统计量：0.5 等值面高度、0.30 与 0.70 两个阈值下的高度、柱积分、局部最高粒子中心。
- **修正。** 用标准化岭回归，从这五个特征预测「细解减粗解」的高度差。权重在所有查询位置共享；干燥邻域返回零。
- **耦合方式。** 纯输出端。修正只读当前粗解帧，从不回灌积分器，下一步仍从原始粒子状态推进。因此开启模型与否，求解器的粒子状态完全一致。
- **训练。** 0.44 m 与 0.66 m 两组水库，每组各推进两种独立间距，每帧 35 个查询位置。目标是细间距的核高度。

检查点是 742 字节的 JSON —— 五个权重、五个均值、五个尺度、一个偏置。可直接查看：[`models/test02.json`](models/test02.json)。

## 局限

- **是插值，不是外推。** 训练水深为 0.44 m 与 0.66 m，报告工况为 0.55 m。此范围之外的几何、水深、分辨率尚无证据。
- **只修幅值，不修相位。** 修正降低高度误差，不改变时序。首次运行中，修正曲线在 0.525 s 出现局部峰，实验首峰在 1.325 s。粗解里的早期波动会被保留。
- **H4 的改善在噪声内。** 2.41 → 2.31 cm。合并指标的改善几乎全部来自 H2（8.21 → 5.84 cm）。引用合并数字前应先分探针报告。
- **单一 benchmark、单一水槽。** 仅 SPHERIC Test 02。闸门运动、气相、表面张力、实验壁面层均未建模。
- **线性模型。** 五特征岭回归，不是神经网络代理模型。便宜、可检视，但受限于这五个统计量的表达能力。
- **耗时会漂。** 首次编译、驱动版本、粒子插入顺序都会改变耗时与轨迹。表里是单机中位数，不是规格。

## 引用

若使用本 benchmark 设置，请引用原始实验：

```bibtex
@techreport{kleefsman2005spheric,
  title  = {A Volume-of-Fluid Based Simulation Method for Wave Impact Problems},
  author = {Kleefsman, K. M. T. and Fekken, G. and Veldman, A. E. P. and Iwanowski, B. and Buchner, B.},
  year   = {2005},
  note   = {SPHERIC Test 02, MARIN}
}
```

## 致谢

WCSPH 内核复用 Mingrui Zhang 的 MIT 许可项目 [SPH_Taichi](https://github.com/erizmr/SPH_Taichi/tree/b02e13a7ce4c4abda144d6d3aaf2a7697f0f72e2)（`b02e13a`），上游通知随文件一同分发；固定版本与本地改动记录在 [`UPSTREAM.md`](physicalai_engine/vendor/wcsph/UPSTREAM.md)。Benchmark 说明由 Issa 与 Violeau 撰写，测量数据由 SPHERIC 与 MARIN 提供。

## 许可

MIT —— 见 [`LICENSE`](LICENSE)。
