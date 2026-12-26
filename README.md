# AsyncSTM

研究分布式智能体如何从成功动作和失败轨迹中的重复错误提取短期决策经验，写入独立参数，并异步分享给其他智能体。当前使用 Qwen2.5-7B-Instruct 和 ALFWorld。

## 接手项目

1. 先读 [AGENTS.md](AGENTS.md)，所有 Agent 共用同一套规则。
2. 在仓库根目录运行 `python3 scripts/handoff.py`。只读显示[阶段进度](STATUS.md)、当前任务认领、最近交接和已登记实验的现场状态。无需加载模型或激活 Conda。
3. 在实验服务器主工作树读 `docs/next_steps.md` 顶部。只读了解进展可直接进行，写入或启动任务前先认领。代码分支与服务器实验目录分别管理。

只拿到 Git 副本时可阅读 [STATUS.md](STATUS.md)。原始记录、数据、模型、环境和运行状态留在实验服务器。缺少这些文件时，先向主工作树核对。不要据此重复启动实验。

不自动读取项目规则的工具，可把这句话作为首次提示。

> 请先读仓库根目录 AGENTS.md，执行 python3 scripts/handoff.py，核对主工作树的 docs/next_steps.md 和运行状态，再按本次指示接手并完成交接。用中文交流。
