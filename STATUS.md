# AsyncSTM 全局进度

2026-12-23 北京时间 · 阶段为 **`LIVE-REALSIM-01`（纯 STM 完整实现 + 完整真实异步 `K=10` 500 题四方法 GPU 实跑 + `dev_seen_48` 冻结评测）已在空闲 GPU 0 后台启动** · 主分支 `codex/asyncstm-handoff`

当前只研究短期决策经验（STM）的参数化与异步共享。各端从同一冻结底座和零 STM 出发；不研究长期记忆、不划示范池、不加载 LoRA 专家、不做专家路由、端侧 $Q_L$ 保护投影或失败惩罚（`docs/2026-12-18.md` 仅参考其异步部署参数）。

已完成 30 题开发闭环、3,553 题冻结参考与审计、`DEV-01` 工具、`CAL-01` 标定、`CLOCK-02` 排程、`VIZ-01` 时间轴工具（含真实 `τ=14` 自证切片）、已止损留档的 `RUN-01` 精简批次（`F-add` 3,553/3,553 审计通过、`F-frozen` 保留 762 份断点文件）、`REAL-SIM-01` 17 场景时序回放与 4 张汇报图，以及 `LIVE-REALSIM-01` 的 15 题 GPU 0 冒烟验证（`exit=0`、`base_after` 不变、抓到 `rank=24` 下 `Heat`/`Clean` 重叠度 `88%–90%` 的真实现象）。

| 顺序 | 工作 | 状态与进入下一步的条件 |
|---|---|---|
| REF-01 / DEV-01 / CAL-01 / VIZ-01 | 冻结参考、面板、标定与时间轴 | 均已完成（详见 `docs/experiment_list.md`） |
| RUN-01（精简时钟批次） | 五端 `seed 0`（`1:2:4`/无网络） | 已干净止损留档（`F-add` 3,553 审计通过；`F-frozen` 762 封存；`F-local` 未启） |
| REAL-SIM-01（纯 STM 时序回放） | 17 场景真实 7B token 回放与 4 张图 | 已完成并通过核验（`docs/figures/realsim_01..04.png`） |
| **LIVE-REALSIM-01（GPU 实跑）** | **`K=10` 500 题 `add → asyncstm → local → frozen` + `dev_seen_48`** | **GPU 0 后台运行中**（`asyncstm-live-realsim-500.service`，实时状态查 `handoff.py`）；`valid_unseen` 继续封存 |

本页记录里程碑。实时状态用 `python3 scripts/handoff.py` 查询，操作与恢复详见服务器主工作树 `docs/next_steps.md`。离线副本不能确认 GPU 空闲或任务结束。
