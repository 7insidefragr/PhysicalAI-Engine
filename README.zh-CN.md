[English](README.md)　·　[MIT](LICENSE)　·　[Python 3.9–3.12](pyproject.toml)　·　CPU / CUDA

# PhysicalAI-Engine

**机器学习能改善水流仿真的哪些结果？** PhysicalAI-Engine 用 Taichi 在 CPU 或 CUDA 上模拟三维溃坝。两个模型分别重建测点水位和三维液面，粒子运动仍由求解器计算。

**SPHERIC Test 02 · 测试水深 0.55 m，未参与训练**

- **水位**　与水槽实测值对比，H2、H4 合并均方根误差（RMSE）下降 **27%**（6.05 → 4.42 cm），耗时从 5.27 增至 5.50 s（**+0.23 s**）。[同一张 RTX 4080 SUPER 上三次运行的中位数](#水位与实测数据对比)。
- **飞溅**　以细粒子仿真为参照，三维模型提高了全槽重叠度。只看撞击时障碍物附近，CUDA 组的重叠度下降，CPU 组上升。[结果与数据来源](benchmarks/test02/summary.json)

**[观看同步回放](https://raw.githubusercontent.com/7insidefragr/PhysicalAI-Engine/main/benchmarks/test02/splash/three-way.mp4)**　·　**[用 CPU 复核数据](#用-cpu-复核数据)**　·　**[运行完整实验](#运行完整实验)**

<a href="https://raw.githubusercontent.com/7insidefragr/PhysicalAI-Engine/main/benchmarks/test02/splash/three-way.mp4">
  <picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="benchmarks/test02/splash/impact.png">
    <img src="docs/impact.gif" width="100%" alt="三栏同步回放水流撞击橙色障碍物。左栏和中栏使用相同的 3,960 个粒子，中栏加上模型修正，右栏为 13,365 个粒子的细解。">
  </picture>
</a>

*SPHERIC Test 02 · 初始水深 0.55 m · 2 秒物理时间 · 81 帧*。留意画面时钟 **0.50–0.80 秒** 时的橙色障碍物。左栏和中栏用同一批粒子，只改变了液面重建方法。

| 后端 | 区域与时段 | 粗粒子 SPH | 三维修正后 |
|---|---|---:|---:|
| CUDA | 全水槽 · 0–2 秒 | 0.8473 | **0.8632** |
| CUDA | 障碍物附近 · 0.50–0.80 秒 | **0.1260** | 0.1229 |
| CPU | 全水槽 · 0–2 秒 | 0.8445 | **0.8607** |
| CPU | 障碍物附近 · 0.50–0.80 秒 | 0.1635 | **0.1768** |

**两次实验的全槽重叠度都有提高。到了撞击区，一次下降，一次上升。** 表中指标为含水网格的交并比（IoU），越高表示越接近更细的粒子仿真。[水位实验](#水位与实测数据对比)另用水槽实测值检验。

[CUDA 逐帧数据](benchmarks/test02/splash/frames.csv) · [CPU 逐帧数据](benchmarks/test02/splash/frames-cpu.csv) · [静态对比](benchmarks/test02/splash/impact.png) · [原始粒子回放](https://raw.githubusercontent.com/7insidefragr/PhysicalAI-Engine/main/benchmarks/test02/splash/raw-particles.mp4) · [重建方法与 CPU 结果](benchmarks/test02/splash/README.md)

## 谁可以用它做什么？

| 研究或教学方向 | 可以动手验证的问题 |
|---|---|
| 计算流体力学 | 在相同水槽里，给粗解加修正和直接缩小粒距，[精度与耗时](#水位与实测数据对比)各有何变化？ |
| 科学机器学习 | 结合[水位模型权重](models/test02.json)和[三维模型权重](models/test02-volume.json)，检查两种输出分别在哪些位置出现误差。 |
| 数值方法教学 | [用 CPU 复算公开数据](#用-cpu-复核数据)，解释为什么全槽重叠度提高，局部表现却可能下降。 |
| AI 智能体 | 用存档轨迹[复查一次选参](#复查-ai-选定的参数)，区分参数是否有效和模型能否解释变化方向。 |

## 用 CPU 复核数据

**从公开的 CSV 开始。** 只需 Python 标准库，无需安装求解器或下载实验数据包。

```bash
git clone https://github.com/7insidefragr/PhysicalAI-Engine.git
cd PhysicalAI-Engine
python benchmarks/test02/check_scores.py
```

[脚本](benchmarks/test02/check_scores.py)先核对 [metrics.json](benchmarks/test02/metrics.json) 中四种方法的首轮结果，再从 [repeats.csv](benchmarks/test02/repeats.csv) 按方法逐列计算中位数。三维交并比先累加每帧的交集与并集，再相除。CUDA 的 13 帧 `impact` 一行应显示 `0.1260` 和 `0.1229`。

运行 `python benchmarks/test02/check_scores.py --json` 可从存档数据复算 [summary.json](benchmarks/test02/summary.json)。两条命令都无需运行求解器。

**从粒子轨迹重算。** 另一个实验检验 AI 选择的求解器参数。[下载 69.4 MB 结果包](https://github.com/7insidefragr/PhysicalAI-Engine/releases/download/experiment-staggered-052-r1/staggered-052-results.zip)，核对 [SHA-256](benchmarks/ai-iteration/staggered-052/README.md) 后解压。在包含 `ai-iteration-staggered-052` 的目录下执行以下命令。

```bash
cd ai-iteration-staggered-052
python -m pip install numpy scipy
python audit.py run-001
```

预期输出包括 `"decision": "adopt"`、`"fresh_restarts": 6` 和 `"all_pairwise_metrics_and_frame_counts_reproduced": true`。脚本从八条存档轨迹重算评分，采用结论仅适用于 0.52 m 双错列挡板工况。[已存档的复核结果](benchmarks/ai-iteration/staggered-052/audit-mac.json) · [AI 判断错了什么](#复查-ai-选定的参数)

## 运行完整实验

回到仓库根目录，使用 Python 3.9–3.12 的独立环境。先在 CPU 上模拟水槽，查看两个测点的水位。

```bash
python -m pip install ".[benchmark]"
python -m physicalai_engine.run --backend cpu --model models/test02.json --out runs/prediction.npz
```

```python
import numpy as np

with np.load("runs/prediction.npz") as run:
    print(run["time"][-1])          # 物理时间 2.0 秒
    print(run["water_level"][-1])   # H2、H4 两点的水位，单位为米
```

NVIDIA GPU 可改用 `--backend cuda`。省略 `--model` 就运行原始求解器。[运行参数](#求解器参数) · [更换水深](benchmarks/test02/calibration/README.md) · [记录轨迹与渲染视频](benchmarks/test02/splash/README.md)

要重新拟合水位模型并评测，可以在 CUDA 上运行**完整水位基准**。

```bash
python benchmarks/reproduce.py --backend cuda
```

脚本用 0.44 m 和 0.66 m 两种水深拟合模型，重复运行留出的 0.55 m 工况三次，并在读取 SPHERIC 官方工作簿前核对数据包 SHA-256。已有本地数据包时传入 `--archive PATH`。报告写入 `runs/reproduction/report/`。三维液面实验另需安装 `".[replay]"`，详见[三维复现步骤](benchmarks/test02/splash/README.md)。

## 水位与实测数据对比

[SPHERIC Test 02](https://www.spheric-sph.org/tests/test-02) 的水位对照从 0 到 2 秒每 25 毫秒采样一次，每个测点共 81 帧。计算合并 RMSE 时，闸门下游 H2 和水库内 H4 的每个样本权重相同。改善主要来自 H2。

同一张 RTX 4080 SUPER 上每种方法运行三次，各列分别取中位数。计算误差时，两种重建方法共用同一批粗解帧。统计耗时时，分别完整运行开启修正和关闭修正的程序。

| 方法 | 粒子数 | 端到端耗时 | H2 RMSE | H4 RMSE | 合并 RMSE |
|---|---:|---:|---:|---:|---:|
| 粗 SPH，55 mm | 3,960 | 5.27 s | 8.21 cm | 2.41 cm | 6.05 cm |
| 粗 SPH + 输出修正 | 3,960 | 5.50 s | 5.84 cm | 2.31 cm | 4.42 cm |
| 同开销对照，53 mm | 4,370 | 6.25 s | 7.55 cm | 2.47 cm | 5.71 cm |
| 细 SPH，36.67 mm | 13,365 | 8.45 s | 5.01 cm | 1.85 cm | 3.78 cm |

与 53 mm 对照相比，修正后的粗解快 **0.75 s**，合并误差低 **1.29 cm**。细解比修正后的粗解再降低 **0.64 cm**，耗时变化为 **+2.95 s**。

### 复核时该看哪个文件？

| 数据文件 | 统计范围与单位 | 合并 RMSE，粗解 → 修正后 |
|---|---|---|
| [summary.json](benchmarks/test02/summary.json) | 首页三次运行的中位数，另列三维实验结果 | **6.05 → 4.42 cm** |
| [repeats.csv](benchmarks/test02/repeats.csv) | 每种方法三次运行，误差以厘米计 | 保留第 1 至 3 次原值 |
| [metrics.json](benchmarks/test02/metrics.json) | 仅第 1 次运行，误差以米计 | 换算后 **4.63 → 3.78 cm** |

**27%** 用两组未经四舍五入的误差中位数计算。**+0.23 s** 是两种方法完整运行耗时的中位数之差，涵盖初始化、仿真和输出到内存。[计时方法](benchmarks/test02/METHOD.md) · [第 1 次运行的水位时序](benchmarks/test02/simulated.csv)

![三次水位评测和逐列中位数。三次修正均降低了合并误差，同时增加了完整运行耗时。](docs/test02-runs.svg)

下方的水位曲线取自**第 1 次运行**。

![H2 和 H4 两处的水槽实测值与粗解、修正后粗解和细解的对比](benchmarks/test02/water-level.png)

<details>
<summary>查看每次重复的水位误差与耗时</summary>

![各方法三次重复的误差与耗时](benchmarks/test02/error-time.png)

</details>

## 复查 AI 选定的参数

在一项独立实验中，Cosmos-Reason2-8B 提议把流体粒距从 36.67 mm 减到 30 mm。验证前先封存提案。在水深 0.52 m 的双错列挡板工况中，与两条数值参照形成的四组配对里，撞击区 IoU 均提高 0.082–0.125。候选的两次运行都满足 8 秒的纯求解预算。

**模型对水量变化方向的判断却错了。** 它预计区域水量会减少，两次复算分别增加了 1.884 L 和 1.990 L。另一个水深 0.54 m、中央开口的工况中，能正式评分的 AI 方案与固定 30 mm 策略选了相同的配置。

[封存提案](benchmarks/ai-iteration/staggered-052/run-001/proposal.json) · [独立裁决](benchmarks/ai-iteration/staggered-052/run-001/decision.json) · [实验记录](benchmarks/ai-iteration/staggered-052/RUN.md) · [固定策略对照](benchmarks/ai-iteration/policy-trial/)

## 实现方法

- **物理仿真**采用弱可压缩光滑粒子流体动力学（WCSPH），在 CPU 或 CUDA 上推进粒子。每个子步重建邻居分箱，三次样条核的支撑半径为两倍粒子间距。
- **测点水位**由[五特征岭回归模型](models/test02.json)修正。训练时每帧取 35 个探针，利用三个占据率阈值的液面高度、柱积分和局部最高粒子中心，学习粗细解之间的水位差。干燥区域返回零。
- **三维液面**由[另一个模型](models/test02-volume.json)修正局部液体占据率。两个模型都读取当前粗解帧，粒子仍按原求解器的计算结果推进。

### 求解器参数

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--backend` | `cpu` | `cpu` 或 `cuda` |
| `--spacing` | `0.055` | 粒子间距，米。范围 0.01–0.10 |
| `--height` | `0.55` | 初始水深，米。范围 0.1–0.9 |
| `--duration` | `2.0` | 物理时长，秒 |
| `--interval` | `0.025` | 输出间隔，秒 |
| `--model` | 关闭 | JSON 检查点。省略则只做普通核重建 |
| `--training` | 关闭 | 采集全部 35 个探针，而非仅 2 个水位计 |

测点模型会检查训练时的粒距，运行粒距不匹配时会报错。

## 局限

- **适用范围**仅验证了 Test 02 单一几何下的水深内插。挡板实验单独检验参数选择。新形状、新水深和新分辨率仍需验证。
- **峰值时刻和局部误差**仍需关注。第一次运行中，修正后的 H2 首峰出现在 0.525 s，实验首峰为 1.325 s。H4 的改善较小，落在重复运行的波动范围内。
- **飞溅细节**受输出网格限制。网格只覆盖水槽下部 1.20 m，水滴可能飞得更高。三维修正未强制体积守恒，两组结果尚不足以证明飞溅重建普遍改善。
- **阈值校准**使用的四帧实验录像难以确认分离飞滴。[离线判定](benchmarks/test02/calibration/results/offline/decision.json)保留了 0.50 的表面阈值。[工况和证据](benchmarks/test02/calibration/README.md)
- **物理简化与运行环境**都会影响结果。模型省略闸门运动、气相、表面张力和实验壁面层。编译、驱动及邻居插入顺序会影响计时或轨迹。

## 提交复现反馈

欢迎[记录一次真实复现](https://github.com/7insidefragr/PhysicalAI-Engine/issues/new?template=reproduction.yml)，附上运行命令、版本、硬件与观测值。与公开数据一致或出现偏差的结果都能帮助复核。[贡献指南与实际审查案例](CONTRIBUTING.md)

## 引用

使用这套基准时，请引用原始实验。

```bibtex
@techreport{kleefsman2005spheric,
  title  = {A Volume-of-Fluid Based Simulation Method for Wave Impact Problems},
  author = {Kleefsman, K. M. T. and Fekken, G. and Veldman, A. E. P. and Iwanowski, B. and Buchner, B.},
  year   = {2005},
  note   = {SPHERIC Test 02, MARIN}
}
```

## 致谢

WCSPH 内核复用 Mingrui Zhang 的 MIT 许可项目 [SPH_Taichi](https://github.com/erizmr/SPH_Taichi/tree/b02e13a7ce4c4abda144d6d3aaf2a7697f0f72e2)（`b02e13a`），上游通知随文件一同分发。固定版本与本地改动记录在 [`UPSTREAM.md`](physicalai_engine/vendor/wcsph/UPSTREAM.md)。Benchmark 说明由 Issa 与 Violeau 撰写，测量数据由 SPHERIC 与 MARIN 提供。

## 许可

[MIT](LICENSE)
