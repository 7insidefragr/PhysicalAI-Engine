# 水舌自动校准 · SPHERIC Test 02

**这次自动决策为 `insufficient_evidence`，继续使用阈值 0.50。** 在 0.55 m 的两组独立轨迹上，降低阈值能覆盖更多实验画面里的水舌。四帧录像可以辨认部分水舌，但缺少可确认的分离飞滴和空气间隙，投影配准也只有初步估计。程序记录了候选的得失，结束了本轮搜索。[机器决策](results/offline/decision.json) · [实验来源](https://www.spheric-sph.org/tests/test-02)

0.50 m 已纳入局部失败回归。最新诊断对照到达事件、体素数量和原始粒子位置，并用两张带时标的实验照片复核了 0.55 m 录像。[撞击诊断、冻结算例与复现](impact/README.md)

## 从仓库根目录运行

Python 3.9–3.12。两条命令分别运行，各自写入一个新的输出目录。示例校准直接读取已发布的 CPU 和 CUDA 粒子，不需要在本机安装 CUDA。

```sh
python -m pip install ".[replay]"
python -m physicalai_engine.calibration calibrate benchmarks/test02/calibration/suite.json --out runs/calibration-001
python -m physicalai_engine.calibration case benchmarks/test02/calibration/cases/holdout.json --out runs/case-060-001
```

**加入下一个同几何水深**时，复制 [0.60 m 配置](cases/holdout.json) 到相同目录，修改 `id`、`height` 和 `backend`（`cpu` 或 `cuda`），用 `case` 指向它。路径相对于各自的 JSON。程序从静水初态推进到窗口末端，加载已冻结的三维模型和阈值，保存 13 帧重建及逐帧指标。指定 `coarse` 或 `fine` 路径可以复用已有归档。只做快速预测时省略 `fine_spacing` 和 `fine`，报告会注明缺少数值参照。添加 `observations` 后可比较该水深自己的实验标注。首次范围设为 Test 02 几何、0.44–0.66 m 水深、55 mm 粗粒距和可选的 36.67 mm 细粒距。超出配置范围时返回 `out_of_scope`。

**积累同类失败后**，在 [suite.json](suite.json) 的 `development`、`regression`、`holdout` 列表登记算例，运行 `calibrate`。每个候选共用同一组开发和历史轨迹；留出水深须与这两组及模型训练水深不同。正式运行和离线校准都支持 `--state DIRECTORY`，默认共用 `runs/splash-policy`。只有验收通过才向该目录的 SQLite 策略历史原子地追加版本、父版本、阈值和决策证据。后续 `case` 自动读取这个版本。

## 这次扫描看到了什么

窗口为 0.50–0.80 s，每 0.025 s 一帧。四份 [粒子归档](windows) 保留了两个后端原来 81 帧中的第 20–32 帧、原始 FP32 坐标和完整源归档 SHA-256。每帧重建一次连续占据场，细解和粗解加模型分别在 0.05 至 0.50 的十档阈值上提面。模型权重、平滑宽度和 25 mm 体素边长全程冻结。

| 阈值 | CUDA 细解投影覆盖率 | CPU 细解投影覆盖率 | CUDA 修正解撞击区 IoU | CPU 修正解撞击区 IoU |
|---:|---:|---:|---:|---:|
| 0.50 | 0.1% | 0.4% | 0.1229 | 0.1768 |
| 0.40 | 2.3% | 3.4% | 0.1791 | 0.2069 |
| 0.20 | 34.9% | 36.5% | 0.0876 | 0.0888 |
| 0.05 | 77.0% | 72.9% | 0.0256 | 0.0267 |

覆盖率取四帧实验标注水舌内部被细解投影覆盖的比例，再按帧平均。IoU 针对全部 13 帧，先求交并体素数之和，再相除。所有候选都与同一份阈值 0.50 的细解参照比。前者衡量画面中可见区域的覆盖，后者衡量三维数值结果，两项都不能独立判明空中飞滴与主体是否相连。当前阈值下 CPU/CUDA 撞击区 IoU 相差 0.0540，逐帧配对的主连通水舌顶高绝对差中位数为 0 m。两项均在本轮约定的回归容差内。[CUDA 各阈值](results/offline/development-0/thresholds.csv) · [CPU 各阈值](results/offline/regression-0/thresholds.csv) · [逐帧明细](results/offline/development-0/frames.csv)

独立运行冻结的 0.60 m CPU 工况得到 13 帧预测。这次修正解与独立细解的全槽 IoU 为 0.9252，撞击区为 0.2301。此前同配置的一次独立求解为 0.9263 和 0.2675，可见重新求解会引入波动。这两次均未用于选择候选。0.60 m 缺少独立实验标注，报告将真实水舌和飞滴列为未知。[本次报告](results/frozen-060/report.json) · [首次运行](results/frozen-060/first-run.json) · [逐帧结果](results/frozen-060/frames.csv)

## 程序如何决定采用或停止

1. 每个阈值都检查投影上连到基部的水舌覆盖率、分离飞滴被错误接回基部的比例、可见飞滴召回率及空气间隙被水占据的比例。缺少标注或连接路径取决于遮挡时，相应测量可以返回空值。三维水舌另外按全场六邻域主连通分量统计。
2. 初始门槛要求至少 3 个开发帧的细解水舌召回提升至少 5 个百分点。细解和修正解都受逐帧约束，水舌和飞滴召回分别至少 65% 和 80%，误连和间隙填充各至多 5%。全槽及撞击区的数值 IoU 相对旧版最多回退 0.02。完整门槛在套件配置中，代表本次验收约定。
3. 合格候选按开发水舌召回的平均增量排序，平局优先选最接近当前值的阈值。同水深跨后端的旧阈值及入选阈值都要过容差。程序冻结唯一候选后才对留出轨迹比较它与旧版，并检查最低撞击区 IoU。留出工况只有细 SPH 参照时，记录的结论限于数值迁移。
4. 结果可能是采用、保留、后端差异待查、留出工况未通过或证据不足。留出失败会结束当轮。对证据齐全却全部失败的搜索，报告逐项列出在哪个帧违反了哪道门槛，可据此判断全局阈值的适用范围。

## 实验标注和输出

[实验标注](evidence/marin.json) 记录来源影片校验和、裁剪、原始帧号、近似物理时刻、相机地标、可见水舌、基部和遮挡。仅使用原片右侧实验画面。帧 13、15、18、20 在 25 fps 下近似对应 0.52、0.60、0.72、0.80 s，并与最邻近的求解帧配对。局部仿射相机在用于拟合的障碍物角点上 RMS 为 1.18 像素，时间同步及独立地标仍待验证。实线侧缘供复核，定量评分使用标注内部。飞沫和模糊亮点保留为空标签。要使用 `verified`，需复核时间对齐，并提供至少三个独立非共线 `check_anchors` 及预先指定的最大重投影误差 `max_check_error_px`。单机位的结果只支持投影判断。[标注示意](evidence/traces.png)

持有原始影片时可以叠加标注。影片 SHA-256 会在解码前核对。

```sh
python benchmarks/review_splash_labels.py --movie /path/to/SPHERIC_Test2_animation.mpg --out runs/marin-labels.png
```

`frames.csv` 包含逐帧交并计数、主连通水舌高度、0.30 m 以上连到主体的体素数、实验帧号及可评估的像素指标。`report.json` 汇总已覆盖帧数、输入校验和和分段计时。计时分别记录步进及设备读回、逐帧轨迹压缩、场重建及诊断；复用轨迹时本轮求解耗时为零，视频渲染未执行。`decision.json` 保留所有候选的缺失证据、失败项和下一步动作。

`case` 的 [prediction.npz](results/frozen-060/prediction.npz) 含时刻、阈值、策略版本、网格形状及压缩的逐帧三维液体掩膜。用 NumPy 读取其中一帧：

```python
import numpy as np
with np.load("runs/case-060-001/prediction.npz") as data:
    shape = tuple(data["shape"])
    wet = np.unpackbits(data["wet_bits"][0], count=int(np.prod(shape))).reshape(shape).astype(bool)
```
