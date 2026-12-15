# Contributing to PhysicalAI-Engine

[中文说明](#中文说明) · [Benchmark methods](benchmarks/test02/METHOD.md) · [Report a reproduction](https://github.com/7insidefragr/PhysicalAI-Engine/issues/new?template=reproduction.yml)

## Check a result

A useful report makes one comparison easy to repeat. Pick a level of evidence and state which one you ran.

| What you ran | What it checks | What to include |
|---|---|---|
| `python benchmarks/test02/check_scores.py` | CSV arithmetic for Test 02, standard library only | Revision and printed scores |
| [Particle audit](benchmarks/ai-iteration/staggered-052/README.md) | The 0.52 m configuration decision from eight archived trajectories | ZIP digest, Python, NumPy and SciPy versions, audit output |
| [Fresh solver run](README.md#run-the-experiment) | New trajectories on your hardware | Backend, hardware, driver, spacing, depth, interval, repeats and observed values |

When checking the particle audit, use the released ZIP. The checkout alone lacks the large trajectory archives. Its expected SHA-256 is `47fd05d1f84602566af9ec0c4cbe7e83432ffd55b31bdc064ff13a8a56d29ec0`.

A fresh CPU run can differ from a published CUDA run. Compare the same metric, region and time window. The splash comparison uses fine SPH as a numerical reference. The gauge benchmark uses lab measurements. Please include regressions, incomplete runs and null results.

## Propose a change

1. Start from the public default branch. Keep a numerical change separate from a change to the evaluation protocol.
2. Name the case and describe the observed behavior. For a solver or reconstruction change, provide a small regression test or a before/after comparison under the same conditions.
3. Run the relevant tests from the repository root. For the full suite, use Python 3.9–3.12 with the optional dependencies installed.

```bash
python -m pip install ".[benchmark,replay]"
python -m unittest discover -s tests
```

For a documentation or CSV change, these checks use only the standard library.

```bash
python -m unittest discover -s tests -p "test_benchmark.py"
python -m unittest discover -s tests -p "test_public_scores.py"
```

Keep the English and Chinese result tables in sync. Preserve the archived inputs, predictions and decisions of completed trials. Document new measurements separately with their provenance, including the command and revision. Remove tokens, private file paths and identifying data from logs before sharing.

## A review example

[Pull request #1](https://github.com/7insidefragr/PhysicalAI-Engine/pull/1) illustrates how a Codex review led to reproducible checks on the proposed scene interface. Each finding has a concrete assertion in [the follow-up commit and tests](https://github.com/7insidefragr/PhysicalAI-Engine/commit/5d0751e87dd44b87ffed08115310bee0c95c05de).

| Finding | Behavior covered by the regression test |
|---|---|
| [Occupied inlet](https://github.com/7insidefragr/PhysicalAI-Engine/pull/1#discussion_r4885078340) | Avoid adding a second layer of liquid to an already filled inlet. |
| [Empty height map](https://github.com/7insidefragr/PhysicalAI-Engine/pull/1#discussion_r4885078344) | Reject a grid with an empty horizontal dimension before sampling. |
| [Particle budget](https://github.com/7insidefragr/PhysicalAI-Engine/pull/1#discussion_r4885078352) | Check the size of a solid lattice before allocating it. |

The linked changes live on the PR branch. The commands above target the public benchmark on `main`.

## 中文说明

复现反馈可以用中文填写。先说明做了哪一种检查，避免把同一份存档的复核当成新的物理仿真。

- **复算公开数字**　运行 `python benchmarks/test02/check_scores.py`，附仓库版本和终端输出。只需要 Python 标准库。
- **重算粒子轨迹评分**　按[结果包说明](benchmarks/ai-iteration/staggered-052/README.md)核对 ZIP 的 SHA-256，使用 NumPy 和 SciPy 运行 `python audit.py run-001`。仓库本身不含完整的八条轨迹。
- **重新运行求解器**　按[中文实验步骤](README.zh-CN.md#运行完整实验)运行，记录后端、硬件、驱动、初始水深、粒距、采样间隔、重复次数及实际数值。区分用细粒子仿真作参照的三维交并比和用水槽实测数据检验的水位误差。

[提交复现反馈](https://github.com/7insidefragr/PhysicalAI-Engine/issues/new?template=reproduction.yml)时请保留失败和无改善的结果，移除私有路径、凭证与个人信息。修改程序时请附能复现问题的小测试或同条件前后对照，运行上面的测试命令，并同步中英文文档。已封存的实验保留原始输入、预测与裁决，新测量另行记录。

[PR #1 的审查](https://github.com/7insidefragr/PhysicalAI-Engine/pull/1)涉及入口重复注水、空高度图和固体粒子内存预算。[后续提交](https://github.com/7insidefragr/PhysicalAI-Engine/commit/5d0751e87dd44b87ffed08115310bee0c95c05de)在该 PR 分支上为三项修复分别补了回归测试。
