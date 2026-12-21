# AsyncSTM 全局进度

2026-12-21 北京时间 · 阶段为 `CLOCK-02` 新标定全量排程完成，启动 `RUN-01` 托管队列（待 GPU 3 空闲后自动预演并串行运行 `seed 0` Stage A） · 主分支 `codex/asyncstm-handoff`

当前只研究短期决策经验的参数化与异步共享。各端从同一冻结底座和零 STM 出发，正式在线流使用全部 3,553 道训练题。

已完成真实 7B 五端 30 题开发闭环（F/D 各跑 Frozen、Add、Stale）、全部 3,553 题冻结参考采集与审计（成功 1,224/3,553）、`DEV-01` 工具合入、`CAL-01` 隔离更新扩充标定（44 行，外推率 0/1,224）与 `DownProjSTM` 支路速率实测（残差支路较裸底座慢约 13.6%），以及基于新标定重编的 `seed 0` 全量排程（`outputs/dec21/train3553_seed0/clock`，外推 `0/1,224`，`B=4.919 h`）。小样本在线净改善为零，全量在线训练、正式未见集评测及中慢档硬件实测尚未开展。

| 顺序 | 工作 | 状态与进入下一步的条件 |
|---|---|---|
| REF-01 / REF-CHECK | 全部 3,553 题冻结参考与审计 | 已完成并通过审计（`exit=0`，12 项清单指纹吻合，`docs/active_runs.json` 已更新为当前队列） |
| DEV-01 | 扩大验证方案与离线工具 | 已合入 `codex/asyncstm-handoff @ 9c76c22`（独立 `valid_seen` 48/128 题面板已锁定） |
| CLOCK-01 / CAL-01 / CLOCK-02 | 全量排程与标定补齐 | 已重编 `outputs/dec21/train3553_seed0/clock`（44 行零外推表 + 支路速率 `7,736.79 / 24.07 tok/s`，`B=17,710,051 ms`，`T(1)/T(K)=93.95%`），`outputs/dec20/` 保留未动；54 项测试与 Ruff 通过 |
| RUN-01 | 扩大五端在线实验 | 托管服务 `asyncstm-run01-seed0` 已就绪，待 GPU 3 空闲稳定后自动运行断点恢复预演，通过后串行执行 `F-frozen → F-local → F-add` 并逐阶段审计；实时状态查 `handoff.py`；`valid_unseen` 继续封存 |

本页记录里程碑。实时状态用 `python3 scripts/handoff.py` 查询，操作与恢复详见服务器主工作树 `docs/next_steps.md`。离线副本不能确认 GPU 空闲或任务结束。
