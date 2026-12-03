# 0.52 m 双错列挡板 · AI 选参实验

Cosmos-Reason2-8B 从一次区域水量查询提出将流体粒距从 36.67 mm 减到 30 mm，障碍物粒距保持 55 mm。提案封存后，程序从静止初态完成六次复算。四种配对的撞击窗口三维 IoU 提高 0.082–0.125，水量 MAE 减少 1.88–1.99 L。两次候选分别耗时 4.58 s 和 5.30 s，均通过 8 s 的纯求解预算。采用范围为本开发工况。模型预测区域水量会进一步减少，两次复算均观测到水量增加。详见[完整报告](RUN.md)、[模型原答](run-001/model/turn-02.json)及[独立裁决](run-001/decision.json)。

![两次验收复算中的区域水量](water-volume.png)

## 从原始粒子重放

[下载完整结果包（ZIP，含八条原始轨迹）](https://github.com/7insidefragr/PhysicalAI-Engine/releases/download/experiment-staggered-052-r1/staggered-052-results.zip)。解压后进入包内目录。Python 环境需安装 NumPy 和 SciPy，复核过程可在 CPU 上完成。

```sh
cd ai-iteration-staggered-052
python audit.py run-001
```

审计应返回 `adopt` 并复现六次验收复算的逐帧交并计数和水量。结果包 SHA-256 为 `47fd05d1f84602566af9ec0c4cbe7e83432ffd55b31bdc064ff13a8a56d29ec0`。在 GitHub 上也可以直接核对[冻结条件](case.json)、[模型的数值查询](run-001/model/Q1.json)、[事件顺序](run-001/events.jsonl)和[跨机审计回执](audit-mac.json)。[从静止初态重新运行的环境和命令](REPRODUCE.md)记录了原实验的 Windows GPU 绑定。
