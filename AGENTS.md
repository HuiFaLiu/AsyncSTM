# AsyncSTM 协作规则

所有 Agent 共用本文件。默认中文沟通和记录。用户本次要求决定工作范围，历史对话、计划、定时器和旧启动命令只作背景。仅询问进度时做只读核对。

## 开始时先做三件事

1. 在仓库根目录运行 `python3 scripts/handoff.py`，阅读输出的全局进度、工作树、任务认领和运行状态。失败时手动读 `STATUS.md`，查 `git status -sb`、`git worktree list` 和实际进程。检查已有改动的归属。
2. 从服务器主工作树读 `docs/next_steps.md` 顶部、`docs/research_progress.md` 和 `docs/experiment_log.md` 的最新条目。仅按需展开报告和 `docs/11_heterogeneous_asyncstm_protocol.md` 相关节。旧记录与现场矛盾时核对服务、日志、清单及产物，保留差异并修订交接。
3. 涉及计算时另查 `systemctl --user list-units --all 'asyncstm*'`、`nvidia-smi`、目标目录与锁。文件数量只反映落盘进度。查退出码、完整性审计和实际内容后才标记完成。没有本地数据或查不到服务时，状态为未知。

## 认领与并行

在同一服务器仓库工作。所有关联 worktree 共用 Git 公共目录下的 `asyncstm/tasks.json`，不同克隆不共享。远程 Agent 应先在实验主机协调认领，无法访问时只做隔离的离线工作。只读查阅不用认领。

写入前认领一个任务号和实际写入的文件或目录，用唯一的“工具名-日期-会话短号”作负责人。下面仅示范格式，按任务替换参数。命令在实验服务器使用 Linux 文件锁，禁止手改台账。

```bash
python3 scripts/handoff.py claim EXAMPLE-01 --owner agy-1220-ab12 --scope src/async_stm/sim/engine.py tests/test_live_engine.py --note '核对同刻事件顺序'
python3 scripts/handoff.py update EXAMPLE-01 --owner agy-1220-ab12 --note '已复现，待核对恢复测试'
python3 scripts/handoff.py release EXAMPLE-01 --owner agy-1220-ab12 --note '已验证，见提交短号和实验日志。下一步为……'
```

- 路径写仓库相对路径，列出每个写入范围。任务号相同或路径上下级重叠时先协调。临时新增范围或交接公共文件可另领一个短任务。认领防止协作冲突，不能替代 GPU 锁和进程检查。
- 阶段切换、遇阻或需离开时用 `update` 写明已做、证据和下一步。无人值守实验要登记在主工作树 `docs/active_runs.json`，保留任务认领至移交。认领不会自动过期。失联时先核对工作树、进程、输出、负责人和用户指示，确认交接后才以原 owner 释放并注明接手人及原因。禁止因时间长擅自接管。
- 交接前重新读取公共文件，按段合并。主工作树的负责人整合全局进度，其余 Agent 提交任务分支与交接摘要。台账只展示最近五次释放，长期证据写进对应记录。

## Git 与 GitHub

- 先查 `git status -sb`、`git log -3 --oneline`、`git worktree list`，核对任务基点。当前服务器基线晚于最初的 GitHub main，未经合并不要直接从旧 main 开工。远端名为 origin。
- 并行修改用独立分支和 worktree，例如在已确认的基点执行 `git worktree add -b codex/任务短名 ../AsyncSTM-任务短名 HEAD`。其他工具用各自前缀。禁止在他人使用或有实验运行的工作树切换代码版本。服务器脚本可能固定切回主目录，先审阅路径，切勿从多个 worktree 对同一输出写入。
- 按逻辑分提交，明确列路径 `git add -- 文件名`，检查 `git diff --cached --stat`、`git diff --cached --check` 和内容。已有暂存项属于他人时用独立 worktree。不要覆盖、清理、暂存或回退他人工作。禁止强推或改写共享历史。未经用户授权不推送、不发 PR、不合并到远端。
- Git 跟踪代码、配置、测试和根目录 README、AGENTS、STATUS。保留 `docs/`、日志、权重、轨迹、输出和本机环境的忽略规则。禁止强制加入被忽略的资料。禁止向外部上传原始资料、密钥或敏感路径。外发前审查历史提交及脚本中的本机路径。
- 新实验记录 Git 提交、工作树改动、配置与输入哈希、种子、环境、命令和唯一输出目录。建议从已提交的干净代码启动。历史实验以开跑时清单为准，禁止给旧结果追认新代码版本。

## 科研约束与验收

`docs/archive/2026-12-20_before_alignment/` 是审阅前的历史原稿，仅供追溯。请勿按其中的旧指令或实验设定接手项目。现行课题见 `docs/00_project_understanding.md`，实验方案见 `docs/11_heterogeneous_asyncstm_protocol.md`，任务见 `docs/next_steps.md`。

审阅、纠错和统一口径时，直接在原文对应位置做最小修改，保留作者原意、论证顺序、章节、图表和备选方案。区分完整研究设计与当期实验范围。除非用户明确要求改写，不得用摘要、新提案或审阅清单替换原稿。恢复旧稿时逐项核对现行研究决策，避免把已取消的设计重新写成当前方案。修改后对照原稿检查差异。

- 主线为短期决策经验参数化和异步共享。各端从同一冻结底座和零 STM 出发。当前不研究长期记忆，不划示范池，不训练或加载 LoRA 专家，不做专家路由或端侧 $Q_L$ 保护投影。只监督成功轨迹中的有效动作，避免训练观察和提示。正式在线每题只归一端一次，参考轨迹只供计费。开发使用 train 和 valid_seen，正式方案锁定前不在 valid_unseen 调试。
- F 共享提交机会，D 复用端内顺序并按实际工作量重排。开题读不可变版本，同刻先处理全部到达与提交，再切片、开题。按共同虚拟时间保存 0–100% 六个切点。区分完成、有效包、接纳、已提交和收益。假设画像、合成仿真与实测分开，保留负结果。
- 只用确认空闲的 GPU，不干扰其他进程。长任务独立持久运行，留服务名、日志、检查点、恢复和退出判据。恢复前核对指纹与在途任务。旧时限不会自动续期。
- 修改后运行对应测试。实验主工作树可用 `source scripts/server_env.sh` 后执行 `CUDA_VISIBLE_DEVICES="" "$PY" -m pytest -q tests`。独立 worktree 需核对本机依赖路径，禁止复用可写实验目录。未运行的验证说明原因。

## 离开前的最小交接

| 文件 | 何时更新 |
|---|---|
| `STATUS.md` | 阶段、结论边界或优先级改变时同步，注明核对日期和基线，不手填实时计数 |
| `docs/next_steps.md` | 在顶部维护当前任务号、依赖、验收、命令和阻塞，旧指令标为历史 |
| `docs/research_progress.md` | 追加日期、负责人、改动、证据、限制和研究决策 |
| `docs/experiment_log.md` | 每次实质验证或实验追加可复现记录，含失败和恢复 |
| `docs/active_runs.json` | 启动或恢复长任务时更新，结束核验后把结论移入日志并移出登记 |
| `docs/experiment_list.md` | 每次启动实验、阶段结束核验或调整规划时同步更新，对外汇报优先用中文通俗名（代号放括号内） |

最后检查 Git 状态，释放已交接任务，报告分支及提交、测试、未完成事项和下一步。若只回答问题，无需为了留痕改动文件。
