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
| model × task 设计目录 | 44 × 16 = 704 design cells | 这是预期设计空间 | R4 有 110 条原始 coverage rows，但只形成 52 个唯一非空 model×task pairs（散布于 32 个 model IDs × 12 个 task IDs）；16 行 `model_id` 为空，部分 scope 重复，不能把 110 rows 当 110 个唯一测量格。因此 652 个设计 pair 未被这 52 个唯一 pair 覆盖。只有 11 个 pair 带 checkpoint SHA。44 个 registry models 中只有 10 个有 64 字符 checkpoint SHA、33 个为空、1 个格式异常。coverage 只代表 coverage metadata，不代表结果。 |
| R4 lineage | 229 个混合粒度 `lineage_results`、16 runs | 包含 120 Fig. 5 行、76 表格格、30 Fig. 4 汇总、3 个终态摘要 | 全库仅 3 条 result→run link，都是被排除的 MD terminal-failure summary → failed run；publication cells 无 attempt link，仍需 protocol/attempt/raw artifact/science status |
| R4 表格 cell→result objects | 76 | R4 有 S3 24、S4 28、S5 24 个 source-native cell objects | R4 中 0 个表格 cell→run/attempt links。只有 S3 的 24 个可按精确行/列/值候选 crosswalk 到 R1 claim rows：18 `R05_MATCH`、6 `GROUP_RECLASSIFICATION_CONFLICT`。S4/S5 的 52 个对象在 639 行 claim TSV 中没有对应 `sql_item_id`，需先核 manuscript 版本和 label。 |
| 227 个 numeric claim cells 的 R4 crosswalk | 24 个候选可 crosswalk；其余 203 尚未完成 | R1 claim matrix 中 227 个 numeric cells 当前均为 `PARTIAL`；24 个 S3 可按上述候选对上 | 6 个 S3 conflict 仍保留冲突；S4/S5 52 个结果对象待 claim-ID crosswalk；另 151 个 numeric cells 目前无 R4 table-cell result object。不能按数值相似度推断。 |
| 其他 numeric table cells | 151 / 227 | 当前 R4 未发现 exact cell→result key | 可从其他 source-native 表补链的候选需逐个核对；不按数值/标签相似度猜测 |
| R4 publication-cell links 合计 | 196 | 包含 Figure 5 120 + Table S3/S4/S5 的 76 条 | `cell→result` 不自动意味着 `cell→attempt→raw artifact`，也不等于科学结论接受 |

639 行 claim inventory 状态为 13 `TRACEABLE`、313 `PARTIAL`、313 `MISSING`；227 个 numeric `TABLE_CELL` 全部为 `PARTIAL`。R4 的 120 个 Figure 5 result rows 没有 `task_id`/`model_id`；96 行有 SHA（15 个 distinct digest），24 行 SHA 为空。96 个 SHA 中仅 18 个能精确命中 model registry，且落在 3 个 placeholder model IDs；不能据此补齐 120 个单元身份。24 个缺 SHA 的 fixed-sliding 值已有 sidecar 证明 12 组与同标签/seed的其他列和 fixed-path checkpoint SHA 冲突，保留 `IDENTITY_UNRESOLVED_DIFFERENT_HASHES`。44 个 registry models 仅 10 个有有效 SHA、33 个为空、1 个格式异常；coverage hash 只涉及 7 个模型/11 个 model-task pairs。

S4/S5 的 R4 处理产物当前也不能硬接到 639 TSV：S4 的 28 行可指向 `fig5_corrected_input.tsv`（SHA `ee9d43cbb4f6141fb50730a073b25d0a71f6963379ab54614ebe4b17a5019ead`）和 `current_neb_errors.tex`（SHA `2faaab944be402b919b2c05e5225acf1e603ea3add4bdcbd451523ff6f13dd84`），但 manuscript cell label/version 尚未 crosswalk，也没有 attempt；S5 的 24 个 DFT NEB cells 中 12 行有 `neb.out` path/hash（6 个 unique files）、12 行没有现存 output link，全部没有 run link，状态是 12 `PROVISIONAL` / 12 `PROVENANCE_PARTIAL`。Task3 R01 单独有 171 source-result rows、19 models、3 operators/paths；90 行按 checkpoint SHA 命中 R4 中 10/19 模型，但缺 attempt UUID、trajectory/path SHA 和精确 figure-cell link；DFT 参考保留 `COMPLETED_BUT_SCF_WARNING`。这些都是有限子集，不是完整模型矩阵或接受的科学结论。SQL 侧车是保留 source-native identity 的 federation，并非完整归一、覆盖全文所有结果的中心数据库。

R50 failure-mode register 的 7 类信号在审计库里全部是 `AUDIT_SUMMARY_NOT_FAILURE_EVENT`，且 `benefit_status=NOT_ESTABLISHED_IN_AUDIT`。已观察到的 MACE 终止步数、QE 力残差门槛和协议依赖 NEB 结果只能作为这些具体运行的 QC/诊断，不证明它们触发后续选样或提高收益。DUAL-X v14 有 80 个 run rows、414 个设计单元；其单独 X-FORCE run scaffold SQL 的 `runs/predictions/attributions/artifacts` 仍为空。E2 文档界定为回顾性预测有效性，前瞻性 AL 脚本未执行。因此当前仍缺 event-level `diagnostic → acquisition decision → selected label batch → retrain input/checkpoint → matched holdout pair`，不能宣称 active-learning gain。

## 继续工作的次序与真正的决策项

1. 将 MB `MODEL_REGISTRY.tsv` 中仍引用旧 `/data` 的同哈希 MD 输入改为可恢复的 archive pointer；完成路径重跑/读取策略记录后，再评估清理这一个 320.7 MB 源副本。旧 clone 其余 19 个大文件先保留。
2. 下一步可安全建立 additive `revision1_s3_cell_source_links_r1` sidecar，只处理 24 个 `Table S3 / tab:profile_coverage` 数值 cells：以 `matrix_id`、`source_object_id`、row/column、submitted SI/table hash `2e65eb40ca03c0b90332ae64998447f453e33acdfeabfe51be8dcc66b8226ab5` 和 cell value 为来源 pin；按 manuscript object key/cell key 连接 R4 `lineage_results.result_key/source_row_key` 及 `result_artifact_links`，核对 24:24 唯一性和 inventory count/value。另 pin R1 claim TSV SHA `8373598837d3525a0702c2be85954ad2335dadd29cb2878b3aff6bc0389072e0`、R4 DB SHA `d033f47913eaf33d61a2ce7b0b0281b90b385d23190890a97f477e2f901896d7`、R02 coverage TSV SHA `16413c0831c45205752384945a80d105647ec7e0043672baa819a95f2de0e3c2`，R05 comparison TSV SHA `753de574b2e73912500385f3edfbbdd088fae95623975a10c3d8ecab93db3cc3`。保留 18 `R05_MATCH` 和 6 `GROUP_RECLASSIFICATION_CONFLICT`，只表述 `INVENTORY_COUNT` 指针，不补模型身份、attempt 或科学接受。再确认 S4/S5 到 639-claim TSV 的 manuscript version/label key，禁止直接按值 join；R4 中 151 个无 table-cell result object 的 numeric cells 要独立找 source row，找不到时保留 `MISSING`。
3. 对 594 个无 R4 coverage row 的模型×任务设计单元，区分未执行、失败、未收录、协议不兼容和身份未知，不填零或默认完成。
4. 运行中的 ws8 终态后再核查 input/output 与 workspace 清单；解释 ws6 缺失。之后才考虑移动 workspace 内容。
5. 主动学习闭环仍需真实事件链 `diagnostic → decision → selected label → retrained checkpoint → matched held-out gain`；当前只有诊断索引和部分运行记录，不能声称 loop 增益已验证。

**等待用户定向的两组文件：** intercalation 新试验 8 个 WFC（保留全部/只保留 endpoint/清理全部）；旧 `/data` X-FORCE `.git` 中未入 archive 的两份 staged WFC blobs（恢复到集中 archive/暂留旧 clone/放弃）。在选择前均保留。其他独立工作继续推进。
