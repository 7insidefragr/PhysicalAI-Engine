# 障碍物上方的局部失配诊断

0.50 m 是本项目第一个冻结的局部失败回归工况。两个独立 CPU 粒子对都来自 `8a959a0`。固定物理时间下，三维模型改善了全槽和撞击区的重合度；将粗细解按迎水面到达事件对齐后，撞击区仍低于数值门槛 0.15。相同模型在 0.60 m 的两个既有对照上通过了这道门槛。0.50 m 和 0.60 m 的实验结论均为未知。

![迎水面前的水量和同一到达阶段的原始粒子。两行对应两次冻结的 0.50 m 求解。](arrival-and-particles.png)

| CPU 归档 | 13 帧全槽 IoU，粗解 → 修正 | 13 帧撞击区 IoU，粗解 → 修正 | 主事件粗 / 细到达时间 | 修正解同一组粗帧，固定时间 → 事件对齐 |
|---|---:|---:|---:|---:|
| [0.50 m A](results/050-a/report.json) | 0.9248 → 0.9329 | 0.0350 → 0.0434 | 0.475 / 0.450 s | 0.0434 → 0.0198（12 帧） |
| [0.50 m B](results/050-b/report.json) | 0.9225 → 0.9319 | 0.0437 → 0.0588 | 0.475 / 0.450 s | 0.0588 → 0.0532（12 帧） |
| [0.60 m A](results/060-a/report.json) | 0.9186 → 0.9263 | 0.2389 → 0.2675 | 0.425 / 0.425 s | 0.2675 → 0.2675（13 帧） |
| [0.60 m B](results/060-b/report.json) | 0.9169 → 0.9252 | 0.2030 → 0.2301 | 0.425 / 0.425 s | 0.2301 → 0.2301（13 帧） |

## 复现与加入回归

从仓库根目录运行。两个 0.50 m 算例和 0.60 m B 读取随附的完整原始轨迹，普通 CPU 即可重放。0.60 m A 是对上版首次运行轨迹的复核，仓库保存了它的报告、输入哈希和逐帧统计。

```sh
python -m pip install ".[replay]"
python -m physicalai_engine.calibration case benchmarks/test02/calibration/cases/failure-050-a.json --out runs/check-050-a
python -m physicalai_engine.calibration case benchmarks/test02/calibration/cases/failure-050-b.json --out runs/check-050-b
python -m physicalai_engine.calibration case benchmarks/test02/calibration/cases/regression-060.json --out runs/check-060
python -m physicalai_engine.calibration calibrate benchmarks/test02/calibration/suite-with-050.json --out runs/regression-with-050
```

带独立细解的同类新工况在正常 `case` 入口自动取得相同诊断。报告中的 `paired_iou` 比较同一粗轨迹开关模型的结果。`impact_diagnosis` 解释固定时间窗的 `checks.numerical_overlap`。粗解单跑时给出 `no_fine_reference`。只有撞击窗口、缺少初态至事件的连续采样时，可计算固定时间的体素及粒子指标，首次到达时间留空。

扩展套件以 0.50 m 两次失败和 0.60 m B 作历史回归，保留原有 0.55 m 开发与回归工况。0.58 m 预留为新的验收水深。本轮因飞滴证据和相机配准不足而停止，0.58 m 尚未求解或评分。旧套件仍可重现此前发布的决策。[扩展套件](../suite-with-050.json) · [本轮决策](results/decision.json)

## 数字的含义

- **到达时刻**取障碍物迎水面前 75 mm 内水量连续两帧达到指定值的第一帧。主值为 0.50 L，另算 0.25 L 和 1.00 L。水量为粒子数乘各自粒子体积，采样间隔为 25 ms。固定时间和事件对齐都使用同一组可配对的粗帧；帧配对由原始粒子算得的到达时间确定。IoU 为交集之和除以并集之和。
- **时序判断**要求各个事件水量都可评估，并有足够的配对帧。若各定义下都从门槛下恢复到门槛上，报告记录事件对齐可恢复重合；若对齐后均低于门槛，则记录局部失配仍在；结果随定义变化则单列。0.50 m B 在 1.00 L 定义下变成细解晚两帧，11 个共同粗帧的修正解 IoU 从 0.0298 升到 0.0835，仍低于 0.15。单次到达量只能约束一种整体时间偏移。
- **湿体素数上限**为同一帧较小的湿体素数除以较大的湿体素数。固定两者数量后，这是可能达到的最大 IoU。两边均空时标为缺测。它描述局部体素占据数量，真实水量另按粒子体积计算。
- **原始粒子分布**记录撞击区内的粒子数、水量、三轴质心和各轴 10%、90% 分位位置。主事件对齐后，两次 0.50 m 分别有 11 对帧同时有粗细粒子，三维质心距离中位数为 0.196 m、0.125 m。区域里包含飞滴，因此还需要结合分布和相应粒子帧解释偏移。图中仅显示 x-z 投影。[A 逐帧数据](results/050-a/impact-frames.csv) · [B 逐帧数据](results/050-b/impact-frames.csv) · [B 到达记录](results/050-b/arrival.csv)

## MARIN 实验录像的两个时间锚点

SPHERIC Test 02 Release 1.1 的图 2 和图 3 给出了 0.55 m 实验在 0.40 s 和 0.56 s 的带时标画面。把每张图的实验照片裁出，与原录像右侧画面的前 50 帧逐帧比较。平均灰度绝对误差最小的帧分别是第 10 和第 14 帧（从零开始）。两者都吻合 25 fps 的帧号换算。0.40 s 的第二名为第 11 帧，误差 4.50 对 4.13 灰度级，相邻帧辨识较弱。0.56 s 的对应更清楚，误差为 4.41，第二名为 8.09。这两个匹配只校核该片段的时间关系。空间配准及可见飞滴与主体的间隙仍待独立核验。[原始说明，第 2 页图 2、3](https://9449af45-2363-44f6-8b03-03b6b7c2aee5.usrfiles.com/ugd/9449af_93d8784fff08416ab9a3227af6476b4f.pdf#page=3) · [实验资源](https://www.spheric-sph.org/tests/test-02) · [来源校验和与逐图结果](marin-clock.json)

用原始 PDF 和 MPEG 可复核。工具对两份输入校验 SHA-256，仅使用实验相机区域。

```sh
python -m pip install "pypdf>=4,<6"
python benchmarks/check_marin_clock.py --pdf /path/to/test_case_2_v1p1.pdf --movie /path/to/SPHERIC_Test2_animation.mpg --out runs/marin-clock.json
```
