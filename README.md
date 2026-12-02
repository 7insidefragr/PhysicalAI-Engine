# PhysicalAI-Engine

面向快速物理预测的开源引擎。首版预测三维溃坝后的自由液面水位：给定水深和探针位置，用 GPU 上的粗粒子仿真计算流动，再用轻量模型修正逐时水位。代码、权重和 MARIN 水槽实验对照均可复现。

**第一次实测** · 在一张 RTX 4080 SUPER 上预测 2 秒物理过程，三个重复运行的中位耗时为 **5.50 秒**。在同一条粗轨迹上打开修正，H2、H4 合并水位误差的中位数从 **6.05 cm 降到 4.42 cm**。验证范围是同一座水槽中留出的 0.55 m 水深。

![SPHERIC Test 02 的 H2 和 H4 水位，实验、粗解、细解与修正结果](benchmarks/test02/water-level.png)

### 运行一个预测

使用 Python 3.9–3.12 和支持 CUDA 的 NVIDIA GPU。CPU 也可运行。以下命令从仓库根目录执行，建议先激活虚拟环境。

```bash
git clone https://github.com/7insidefragr/PhysicalAI-Engine.git
cd PhysicalAI-Engine
python -m pip install ".[benchmark]"
python -m physicalai_engine.run --backend cuda --model models/test02.json --out runs/prediction.npz
```

去掉 `--model models/test02.json` 即可运行普通核重建。改用 `--backend cpu` 可在没有 CUDA 的机器上运行。默认每 25 ms 输出一次，结果包含 81 个时刻和两个探针。读取最后一帧的预测水位：

```python
import numpy as np

with np.load("runs/prediction.npz") as run:
    print(run["time"][-1])          # 物理时间，秒
    print(run["water_level"][-1])   # H2、H4，单位米
```

### 模型学的是什么

每一步都在 GPU 上完成邻域搜索、密度求和、黏性与压力作用、速度和位置积分。输出时，在探针附近重建核占据率，从中提取普通液面高度、不同阈值的液面高度、柱积分和局部最高粒子等五个特征。岭回归模型根据这些量估计粗解和细解之间的水位差。它只读取当前帧，可在给定的水平位置查询高度。仿真的下一步继续使用原始粒子状态。

训练用 0.44 m 和 0.66 m 两组初始水深，每组分别推进粗、细解。模型冻结后，用 0.55 m 的独立轨迹对照实测水位。模型权重、特征顺序和训练水深均可直接查看。[模型文件](models/test02.json)

### 同一块 GPU 上的速度与误差

每组模拟 2 秒物理过程，表中取三次重复运行的中位数。计时覆盖 Taichi 初始化、邻域搜索、步进、GPU 到主机的数据转换、核重建和启用的模型推理，直到结果可在内存读取。文件写入和离线训练另计。CUDA 设备为 NVIDIA GeForce RTX 4080 SUPER，使用 Taichi 1.7.4、Python 3.12.10 和 FP32。

| 方法 | 流体粒子 | 端到端耗时 | H2 RMSE | H4 RMSE | 合并 RMSE |
|---|---:|---:|---:|---:|---:|
| 粗 SPH，间距 55 mm | 3,960 | 5.27 s | 8.21 cm | 2.41 cm | 6.05 cm |
| 粗 SPH ＋ 输出修正 | 3,960 | 5.50 s | 5.84 cm | 2.31 cm | 4.42 cm |
| 相近开销的 SPH，53 mm | 4,370 | 6.25 s | 7.55 cm | 2.47 cm | 5.71 cm |
| 细 SPH，36.67 mm | 13,365 | 8.45 s | 5.01 cm | 1.85 cm | 3.78 cm |

H2 位于闸门下游，修正收益主要出现在这里。H4 位于原水库内，改善较小。首次运行中，H2 首波到达时间从 0.425 s 改到 0.400 s，实验值为 0.375 s。按首次回落 1.5 cm 的判据，修正曲线在 0.525 s 已出现局部峰，实验曲线在 1.325 s 才出现首峰。输出修正仍会保留粗解里的早期波动。每次重复都降低了合并误差，波形和改进幅度则随 GPU 粒子排列而变化。

![每种方法三次重复的水位误差与计算时间](benchmarks/test02/error-time.png)

[逐次耗时与误差](benchmarks/test02/repeats.csv) · [首次运行的逐时水位](benchmarks/test02/simulated.csv) · [抵达时间与首峰](benchmarks/test02/metrics.json) · [几何、模型与评测口径](benchmarks/test02/METHOD.md)

### 复现实验

```bash
python benchmarks/reproduce.py --backend cuda
```

脚本生成两组训练工况的独立粗细轨迹、重新拟合模型、重复执行留出工况，并从 SPHERIC 下载经过校验的实验数据。曲线、散点图和表格输出到 `runs/reproduction/report/`。已有官方 ZIP 可通过 `--archive PATH` 传入。首次编译、驱动版本和粒子邻居的累加顺序会影响耗时与数值结果。原始测量数据由 SPHERIC 提供。[实验说明与数据](https://www.spheric-sph.org/tests/test-02)

### 许可与来源

项目使用 MIT 许可。WCSPH 时间步复用了 Mingrui Zhang 的 SPH_Taichi 代码，并保留上游 MIT 通知。当前版本交付自由液面水位预测。跨几何泛化、压力预测及 RSI 自动调参留待后续验证。[项目许可证](LICENSE) · [固定上游版本和改动](physicalai_engine/vendor/wcsph/UPSTREAM.md)
