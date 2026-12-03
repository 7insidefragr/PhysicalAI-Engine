# 离线选档与物理预测核验

0.52 m 双错列挡板是项目收录的第一个 AI 自主选参 benchmark。30/55 mm 已写入该工况的采用记录。第二个开发工况使用 0.54 m 水深和一对齐平挡板，挡板间中央开口为 0.32 m。能正式评分的一轮中，Cosmos 与固定策略选择了完全相同的 30/55 mm 配置。固定策略通过本次精度和耗时门槛，AI 没有显示额外的选档收益。

## 物理预测与误差预测

| 工况 | 模型预告 | 验收时区域平均水量的实际变化 | 独立结论 |
|---|---|---|---|
| 0.52 m 双错列挡板 | 水量下降，MAE 下降 | +1.884、+1.990 L | 配置通过，MAE 方向正确，水量方向错误 |
| 0.54 m 中央开口，第三次运行 | 水量下降，MAE 下降 | +1.155、+1.574 L | 两策略同档且达标，MAE 方向正确，水量方向错误 |

0.52 m 的核验将原提案中的一句明确预测转录成结构化字段，区域和时间来自它当时引用的 Q1。程序核对原提案哈希，从四条验收轨迹重新计算水量。0.54 m 的有效提案由模型在复算前填入物理量、区域、时间窗、比较对象及方向。核验取每个保存时刻在半开空间盒内的粒子体积，再按时间做算术平均，候选减基线的绝对变化 ≤ 0.01 L 记为持平。两次重复分别判方向。配置门槛和物理预测独立评分。[0.52 m 原文映射与核验](archived-052-check.json) · [0.54 m 封存提案](results/normalized/proposal.json) · [逐帧评分和物理方向](results/normalized/policy-decision.json)

## 与固定 30 mm 的对照

两种策略面对相同的水深、几何、36.67/55 mm 基线和 24.44/24.44 mm 数值参照。每个被评分的配置从静止重启两次，对两条独立参照形成四种共享轨迹的配对。试验在复算前固定了两个问题：

- 原有改进门槛要求每种配对 IoU 提高至少 0.015、水量 MAE 最多增加 0.20 L，且两次预热后的纯求解时间均 ≤ 8 s。
- 选档比较要求各配对的绝对 IoU ≥ 0.40、水量 MAE ≤ 5 L，并通过相同耗时门槛。这样较粗的配置也有资格参加。两种不同设置都达标时，只有两次配对计时均至少节省 10% 才判成本优势。这些阈值只用于本次研发比较。[预先设置的几何和门槛](central-gap-054.json)

| 尝试 | Cosmos 的可执行决定 | 固定策略 | 记录 |
|---|---|---|---|
| 原提示增加物理预测字段 | 一次有效查询。两次自动格式纠正后仍缺必填字段，最后的保留决定缺少理由，协议失败 | 30/55 mm 通过 | [模型原答](results/original/model-answers.json) |
| 单一完整模板 | 首个查询在 JSON 前加了动作名。没有取得有效查询，程序拒绝了无证据的提案 | 30/55 mm 通过 | [模型原答](results/compact/model-answers.json) |
| 同一模板，兼容等价的调用写法 | 自选整窗指标、沿 x 三分区、区域进出水量。查询预算用尽后选择 30/55 mm | 与 AI 共用相同的两条候选轨迹 | [模型原答](results/normalized/model-answers.json) · [启动顺序](results/normalized/events.jsonl) |

每次尝试使用新发现轨迹和新验收轨迹，三次属于同一开发工况。第一次失败后人工改写了模板；第二次失败后人工增加了调用格式兼容，兼容范围为动作名前缀、空间与时间字段别名和等价的六坐标写法。未知参数、缺少的证据或物理预测仍触发校验。每次正式运行中，模型自选证据与参数，程序封存提案并独立裁决。三次运行分别留档，运行差异同时包含浮点求解波动。前两次的回退不作为 AI 主动选择基线计分。

第三次同档对照中，目标区 0.50–0.80 s 三维 IoU 为 0.460–0.483，相对基线提高 0.062–0.081；水量 MAE 为 1.66–2.48 L，相对基线下降 1.15–1.72 L。两次纯求解时间为 4.18、4.47 s。模型预报 MAE 减少 0.151 L，方向正确，低估了幅度。区域水量实际增加，符号预测再次失败。这些读数衡量与细档数值参照的吻合程度。0.54 m 保留为开发对照，0.58 m 最终留出继续封存。[三次比较与计时汇总](results/summary.json)

## 复核与运行

从[结果包](https://github.com/7insidefragr/PhysicalAI-Engine/releases/download/benchmark-policy-central-gap-054-r1/central-gap-054-policy-trials.zip)解压，使用装有 NumPy 和 SciPy 的 Python 在解压目录执行。包内保存了全部三次运行的场景、冻结源码、原始粒子、模型回答、事件顺序与裁决。SHA-256 为 `268422f771db7947992d10322732d0bb1f57765298af331655bd87adb0b5486c`。

```sh
python audit_policy.py central-gap-054/run-001
python audit_policy.py central-gap-054-compact/run-001
python audit_policy.py central-gap-054-wire/run-001
```

核验第一个 benchmark 时，先解压[0.52 m 原始结果包](https://github.com/7insidefragr/PhysicalAI-Engine/releases/download/experiment-staggered-052-r1/staggered-052-results.zip)，从本源码目录运行 `python archive_052.py /path/to/ai-iteration-staggered-052`。

若要用冻结的 Windows GPU 环境从头重跑最终协议，先从本目录执行 `python prepare.py --normalize /path/to/fresh-directory`，再进入创建的目录执行 `python run_policy.py run-001`。求解与模型环境的路径可通过命令行指定。当前冻结的实验驱动绑定原研究机 GPU。首次协议省略 `--normalize`，中间协议改用 `--compact`。

实际预测可绕过整轮离线选档，在已验证环境中直接运行以下命令。它读取绑定到 0.52 m 场景及原裁决哈希的配置，只启动一次求解，输出粒子轨迹和计时。其他工况名会明确报错。

```sh
python ../predict_verified.py staggered-baffles-052 /path/to/new-output
```
