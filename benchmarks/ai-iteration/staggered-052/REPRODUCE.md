# 复现与审计

以本目录为工作目录。case.json 保存预先登记的目标、几何、时间窗、预算和裁决门槛。lock.json 冻结决策时使用的源码与输入。run-001/events.jsonl 按实际顺序保存启动、提案封存、子进程退出和最终动作。

## 重放评分

需要 Python、NumPy 和 SciPy。在不运行 SPH 或加载模型的条件下，以下命令从原始粒子重做模型实际选择的查询，核对所有验证配对逐帧交并计数、区域水量和最终决策，并检查验证启动次序。

```sh
python audit.py run-001
```

只运行独立评分时，给它一个新输出目录。验证输入都在 run-001/validation 中。

```sh
python judge.py run-001 --output replay
```

## 从静止初态重新运行整轮

锁定的目标为本研究机第二张物理 GPU；编号及 UUID 检查见 card.py 与 case.json。求解 Python 需要 Taichi、NumPy 和 CUDA。模型 Python 需要 Torch、Transformers、Accelerate、NumPy、SciPy 以及已校验的本地 Cosmos 权重。以下命令在 Windows PowerShell 中运行，解释器和权重目录可通过命令行参数指定。

```powershell
& 'G:\3wsl\shared\physicalai-boundary-050\.venv\Scripts\python.exe' -u run_round.py run-002
```

新的运行目录必须尚未存在。首次独立运行基线与参照，为模型提供可查询的开发数据。模型拿到几何、目标区和预算，自选最多三次查询。程序封存提案后，再从相同静止初态启动验收复算。GPU 邻域求和的浮点累加次序可能变化，重新求解允许产生不同粒子轨迹。回放原轨迹则能逐项核对本轮的数值。准则要求四种共享参照的配对全部通过，计时为每次预热后推进 0.80 s 的纯求解时间。模型推理、粒子导出与评分用时另见运行日志。
