# AsyncSTM 全局进度

2026-12-22 北京时间 · 阶段为 `RUN-01` 在空闲 GPU 0 启动（先断点恢复预演，再按 `F-add → F-frozen → F-local` 串行运行并自动审计） · 主分支 `codex/asyncstm-handoff`

当前只研究短期决策经验的参数化与异步共享。各端从同一冻结底座和零 STM 出发，正式在线流使用全部 3,553 道训练题。

已完成真实 7B 五端 30 题开发闭环（F/D 各跑 Frozen、Add、Stale）、全部 3,553 题冻结参考采集与审计（成功 1,224/3,553）、`DEV-01` 工具合入、`CAL-01` 44 行零外推更新标定与 `DownProjSTM` 支路速率实测、`CLOCK-02` 新标定 `seed 0` 全量排程（`outputs/dec21/train3553_seed0/clock`），以及各节点参数上传时间轴绘图与导出脚本（`scripts/plot_upload_timeline.py`，已基于既有 30 题真实记录出图）。全量在线训练、正式未见集评测及中慢档硬件实测尚未完成。

| 顺序 | 工作 | 状态与进入下一步的条件 |
|---|---|---|
| REF-01 / REF-CHECK | 全部 3,553 题冻结参考与审计 | 已完成并通过审计（`exit=0`，12 项清单指纹吻合） |
| DEV-01 | 扩大验证方案与离线工具 | 已合入 `codex/asyncstm-handoff @ 9c76c22`（独立 `valid_seen` 48/128 题面板已锁定） |
| CLOCK-01 / CAL-01 / CLOCK-02 | 全量排程与标定补齐 | 已重编 `outputs/dec21/train3553_seed0/clock`（`outside_range=0/1,224`，`B=17,710,051 ms`）；54 项测试与 Ruff 通过 |
| VIZ-01 | 参数上传时间轴可视化 | 已提交 `scripts/plot_upload_timeline.py`（`9418822`），已出既有 30 题 `F-add`/`D-add` 双层时间轴 PNG 与 CSV |
| RUN-01 | 扩大五端在线实验（`seed 0`） | **GPU 0 后台运行中**（`asyncstm-run01-seed0.service`，`F-add → F-frozen → F-local`，实时状态查 `handoff.py`）；`valid_unseen` 继续封存 |

本页记录里程碑。实时状态用 `python3 scripts/handoff.py` 查询，操作与恢复详见服务器主工作树 `docs/next_steps.md`。离线副本不能确认 GPU 空闲或任务结束。
