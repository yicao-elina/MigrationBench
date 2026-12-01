# 论文证据矩阵与旧副本清理状态 — R59 增补

**记录时间：** 2026-12-01 15:22 UTC
**检查范围：** MigrationBench / X-FORCE 证据索引，以及已授权的 personal roots；大原始载荷不读取。R56–R58 继续保留其各自时间点的层级图和 inventory 快照。

## 当前代码主线与集群执行状态

- GitHub MigrationBench `main`: `219737fbf5219e06347e8d632dc2b3280a694ff9`, tree `0080201a8e4a9851e93d003ede41e8876aa8e00a`；Scratch16 `/scratch16/pclancy3/yi/MigrationBench` 已在 PR #98 后同步且 clean `main`，R30 receipt 在其 `MigrationBench_data_archive/storage_audits/canonical_mainline_sync_20261201_r30/`。
- GitHub X-FORCE `main` 在本次记录时为 `51a4dfa40a34447cedd9cb7acaf842a326110955`, tree `78e923c626fc34d9f8313782e2f83ce00d677621`；包含 #36 workspace R2 index、#37 MB context pins 和 #38 E1 清理 SQL sidecar。Scratch16 X-FORCE 当时仍在 #37 的 `056f5b7d...`；#38 和后续 MB pointer 更新待合并同步后再形成新 receipt。
- Rockfish owner-only Slurm 刷新于 `2026-12-01T15:22:20Z`：`33370192_[3-5]` 仍 `RUNNING`（gpu03/gpu11/gpu09），`_[0-2]` `COMPLETED`。`/scratch16/pclancy3/yi/dualx_al_20261129/ws8/omat0_ft` 继续保留原位。

## 清理进展

- 旧 `/data` X-FORCE checkout 的 E1 精确重复副本于 `2026-12-01T15:08:44Z` 清理：44 个文件、678,929,792 logical B；哈希核验均与集中 archive 的对应 manifest 条目一致；删除前 44/44 lstat 与 hash 后快照一致；9 个相关 Slurm IDs 无当前队列记录且已终态；login02 `lsof -a`/`fuser` 未发现路径持有者。文件删除后 44/44 缺失，非目标 Git status 没有变化。
- 文件系统分配估算 680,722,432 B；quota/free-space delta 未测。登录节点使用检查不是对所有计算节点、未受 Slurm 管理进程或未来 restart 的绝对证明。
- Rockfish receipt 与 44 行 manifest 在 `/scratch16/pclancy3/yi/X-FORCE_data_archive/storage_audits/legacy_checkout_cleanup_20261201_E1/`；GitHub X-FORCE PR #38 又以 SQLite 表 `cleanup_batch`/`cleanup_file`、只读 Q01–Q05 登记。`quick_check=ok`、FK violations=0，44/44 exact-hash match 与 path-missing verified。清理只覆盖这些 44 个路径，未删整个 clone。
- 旧 X-FORCE 的 E3 517 个文件虽同 hash，作业/restart 关系未闭环；两份约 9.84 GB staged WFC Git blobs 还不在 archive；继续 HOLD。旧 MigrationBench clone `/data/pclancy3/yi/flare-data/1-Cr-Sb2Te3/3.fine-tuning/AI4MAT25/mlff-benchmark-cr-sb2te3` 已分解：`.git` 约 22,903 KiB，worktree 约 1,708,760 KiB；313 个 tracked 文件约 90,242,198 B，78 个符合 `.gitignore` 的 payload 约 1,650,691,047 B，另有 13 个小型 untracked 项约 30,611 B。20 个 >10 MB 文件的 lstat/status 见 [large-file inventory](legacy_mb_clone_r2/OLD_MIGRATIONBENCH_CLONE_LARGE_FILES.tsv)。其中只有一个在 archive manifest 中命中 exact path+size 且 source/archive streaming SHA-256 相同：`results/MD/3-multi_T-fine-tuning/2L_octo_Cr2_v2_relax_maceMD_eval_5x5x1_T600K.xyz`，320,656,648 B，SHA-256 `e2f72e149940af7fd9016d2e1d58545cbe4734f935d91d9e4dc84c2e7645e454`。当前 MB `MODEL_REGISTRY.tsv` 仍以 `/data/...` 路径引用它；尽管相关作业已终态且 login02 当前无打开 FD，需先把重跑路径改为可恢复的 archive pointer，再决定删除源副本。其余 19 个大文件没有 exact path+size archive-manifest 命中，未重哈希，保留；不删除整个旧 clone。
- intercalation 的 8 个 WFC（约 38.87 GB）处于单独的新试验范围；待用户定保留策略。既有 Revision 1 删除许可不外推到这些 WFC。

## 论文单元与模型矩阵的精确覆盖

R4 source-native lineage overlay 的 pinned database SHA-256 为 `d033f47913eaf33d61a2ce7b0b0281b90b385d23190890a97f477e2f901896d7`。审计结果要求区分设计单元、结果指针和实验 attempt：

| 粒度 | 可核验数量 | 当前可说的内容 | 未闭合部分 |
|---|---:|---|---|
| model × task 设计目录 | 44 × 16 = 704 design cells | 这是预期设计空间 | R4 只有 110 coverage rows，来自 32 个非空 model IDs × 12 个 task IDs；594 个设计格没有 coverage row，不能称完整测量矩阵 |
| R4 lineage | 229 `lineage_results`、16 runs | 存在稀疏 source-native result/run 记录；226 个 object→result links（其中 30 个 figure panels） | 不代表 16 个 run 覆盖或接受了哪些具体论文数值；仍需 exact protocol、attempt、artifact、科学状态 |
| numeric table cells 的 result pointer | 76 / 227 | Table S3 24、S4 28、S5 24 都能精确连到 R4 result key | R4 中没有这些表格单元的 cell→run link；S3 24 行为 `CONFLICT`，S4/S5 共 52 行为 `PARTIAL`，不能提升为完整证据链 |
| 其他 numeric table cells | 151 / 227 | 当前 R4 未发现 exact cell→result key | 可从其他 source-native 表补链的候选需逐个核对；不按数值/标签相似度猜测 |
| R4 publication-cell links 合计 | 196 | 包含 Figure 5 120 + Table S3/S4/S5 的 76 条 | `cell→result` 不自动意味着 `cell→attempt→raw artifact`，也不等于科学结论接受 |

除此以外，R4 现有 639 条 claim inventory 大量标为 MISSING/PARTIAL；Figure 5 的 120 行仍有 24 个 checkpoint SHA 缺项，并保留 12 组固定路径与跨任务 checkpoint hash 冲突。SQL 侧车当前是保留 source-native identity 的 federation，并非一个已经完整归一、覆盖全文所有结果的中心数据库。

## 继续工作的次序与真正的决策项

1. 将 MB `MODEL_REGISTRY.tsv` 中仍引用旧 `/data` 的同哈希 MD 输入改为可恢复的 archive pointer；完成路径重跑/读取策略记录后，再评估清理这一个 320.7 MB 源副本。旧 clone 其余 19 个大文件先保留。
2. 将 76 个已有 result pointer 补到各自原始 attempt/输出，并按冲突/部分状态呈现；再为其余 151 个 numeric cells 查找精确 source row。未找到时保留 `MISSING`。
3. 对 594 个无 R4 coverage row 的模型×任务设计单元，区分未执行、失败、未收录、协议不兼容和身份未知，不填零或默认完成。
4. 运行中的 ws8 终态后再核查 input/output 与 workspace 清单；解释 ws6 缺失。之后才考虑移动 workspace 内容。
5. 主动学习闭环仍需真实事件链 `diagnostic → decision → selected label → retrained checkpoint → matched held-out gain`；当前只有诊断索引和部分运行记录，不能声称 loop 增益已验证。

**等待用户定向的两组文件：** intercalation 新试验 8 个 WFC（保留全部/只保留 endpoint/清理全部）；旧 `/data` X-FORCE `.git` 中未入 archive 的两份 staged WFC blobs（恢复到集中 archive/暂留旧 clone/放弃）。在选择前均保留。其他独立工作继续推进。
