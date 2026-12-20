# AsyncSTM

研究分布式智能体如何把成功交互中的短期决策经验写入独立参数，并异步分享给其他智能体。当前使用 Qwen2.5-7B-Instruct 和 ALFWorld。

## 研究问题与实现

一个端解决任务后，另一个端能否在新任务上做出更好的选择？当参数包到达时，其他端可能已经提交了多次更新。判断共享是否有用，需要分别观察一次更新带来的获益和受损、各方法独立交互后的累计效果，以及共同计算预算下完成了多少任务。

|环节|当前约定|实现|
|---|---|---|
|开题与交互|五个虚拟端共用冻结底座。开题读已提交版本 `b_i`，整题固定。模型在合法命令树上逐 token 贪心决策|[交互](src/async_stm/benchmarks/alfworld/constrained.py) · [在线入口](scripts/online_loop.py)|
|提取与传输|仅监督成功轨迹中合格的动作。在末两层 `down_proj` 旁训练独立残差 `E_i`，两步分块梯度归一化 SGD。上传秩上限 16 的因子，解码增量为 `D_i`。下行取完整残差|[动作更新](src/async_stm/client/action_stm.py)|
|异步提交|共享残差 `W_v` 初始为零。逐包 Add 写入 `0.5 D_i`，Stale 再除以 `1 + 0.1 τ_i`。其中 `τ_i = v - b_i` 取提交前版本差。无包也消耗时间|[事件引擎](src/async_stm/sim/engine.py) · [服务器](src/async_stm/sim/server.py)|
|实验比较|F 固定逐包完成机会，D 按本次工作量重新计时。共同预算内取六个切点，另报耗尽末态。在线记录更新前成败，冻结快照在固定面板独立评测|[排程](src/async_stm/sim/schedule.py) · [数值测试](tests/test_protocol_alignment.py)|

先比较 Frozen、Local-only、Add、Stale。用 Add 对 Local-only 检验相同更新规则下开放共享的效果。方向衰减候选还需要与等范数标量对照比较。当前开发证据和缺失的对照见 [STATUS.md](STATUS.md)。服务器主工作树的 `docs/README.md` 提供研究索引，`docs/00_project_understanding.md` 解释课题，`docs/11_heterogeneous_asyncstm_protocol.md` 定义符号和协议。

## 接手项目

1. 先读 [AGENTS.md](AGENTS.md)，所有 Agent 共用同一套规则。
2. 在仓库根目录运行 `python3 scripts/handoff.py`。只读显示[阶段进度](STATUS.md)、当前任务认领、最近交接和已登记实验的现场状态。无需加载模型或激活 Conda。
3. 在实验服务器主工作树读 `docs/next_steps.md` 顶部。只读了解进展可直接进行，写入或启动任务前先认领。代码分支与服务器实验目录分别管理。

只拿到 Git 副本时可阅读 [STATUS.md](STATUS.md)。原始记录、数据、模型、环境和运行状态留在实验服务器。缺少这些文件时，先向主工作树核对。不要据此重复启动实验。

不自动读取项目规则的工具，可把这句话作为首次提示。

> 请先读仓库根目录 AGENTS.md，执行 python3 scripts/handoff.py，核对主工作树的 docs/next_steps.md 和运行状态，再按本次指示接手并完成交接。用中文交流。
