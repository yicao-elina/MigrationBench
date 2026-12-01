# 项目与目录秩序当前状态 — R57 增补

**采样/整理日期：** 2026-12-01 UTC
**基线：** MigrationBench `main` `cc2c32d63e6afa36df59bf61bf2ac395f0351a4e`；X-FORCE `main` `8b1320e6f4deb9c87cfd8de67e292caff54d4d1f`。本增补接在 R56 后，记录 R27/R28 同步及 `/data` 旧 X-FORCE checkout 对归档的精确内容核验。R56 原文保留其当时的历史 refs 和 R2 快照。

## 1. 规范代码仓库：当前已收敛到两个主线 checkout

| 仓库 | GitHub 主线 | Scratch16 主 checkout | 当前核验 | 职责 |
|---|---|---|---|---|
| MigrationBench | `cc2c32d63e6afa36df59bf61bf2ac395f0351a4e`，tree `f236b00c739c276c4eb47bfbefdd20f1f7748d3f` | `/scratch16/pclancy3/yi/MigrationBench` | `main`、工作树干净、与主线 commit/tree 一致；`git fsck --connectivity-only` 通过 | 论文、方法/代码、图表来源、SQL schema/query、紧凑证据包和跨项目发现文档 |
| X-FORCE / DUAL-X | `8b1320e6f4deb9c87cfd8de67e292caff54d4d1f`，tree `97f3fb579c8d13ac488c6f9dc68f29f31111e2b3` | `/scratch16/pclancy3/yi/X-FORCE` | `main`、工作树干净、与主线 commit/tree 一致；`git fsck --connectivity-only` 通过 | DUAL-X 设计/方法/claim、AL 审计、SQL、指向 MB exact-identity 来源的桥接 |

最新同步包与验收回执在 `/scratch16/pclancy3/yi/MigrationBench_data_archive/storage_audits/canonical_mainline_sync_20261201_r27/` 和 `.../canonical_mainline_sync_20261201_r28/`。R27 固定 MB 当前主线以及 X-FORCE PR #34；R28 固定 X-FORCE PR #35。回执包含 bundle SHA-256、目标 commit/tree 和工作树核对。X-FORCE PR #35 的复用发现包链接的是历史 MigrationBench 导出 revision `412ba9c5276a07a13026184cf62e6ff36588e05f`；它与当前 MB 主线 `cc2c32d` 分开标识，避免把历史 SQL export 误称为实时完整矩阵。

```text
/scratch16/pclancy3/yi/
├── MigrationBench/                 唯一 MB Git 主线 checkout
├── MigrationBench_data_archive/    MB 大型科学载荷、SQL snapshots、同步/清理回执
├── X-FORCE/                        唯一 X-FORCE/DUAL-X Git 主线 checkout
├── X-FORCE_data_archive/           DUAL-X 载荷、源结果库及来源清单
├── dualx_al_20261129/              活跃 AL 工作区；ws8 仍有 RUNNING 作业，ws6 缺失
├── intercalation_switch_audit_20261130/ 独立新实验；8 个 WFC 等用户定保留方向
├── intercalation_r0r1_20261130/    相关但分开的 R0/R1 实验目录，需 campaign 对账后再归并
├── cross_element_generalization_*  训练输出已迁入 MB archive；旧名称为兼容链接
├── neb_data_infra/                 独立 NEB 来源数据基础设施
├── FLARE/                          长期训练/评估项目，保留原项目边界
└── Gen-COMPAS/, Smoke-Tests/        独立项目仓库，不并入 MB/DUAL-X
```

`/data/pclancy3/yi` 放长期源材料和旧 checkout；`/scratch4/pclancy3/yi` 放较小的 Cr-Sb2Te3/WSe2 运行配方/辅助材料；`/scratch16/pclancy3/yi/MigrationBench_data_archive` 与 `X-FORCE_data_archive` 是大载荷的集中目录。三根 personal roots 的数字仍以 R2（09:53–10:18Z 顺序 metadata scan）为基准，不是当下 quota：logical size 不能当作可回收空间。R2 的两条 cross-element 根在稍后改成 archive 的兼容 symlink，不能重复加计为副本。

## 2. `/data` 旧 X-FORCE checkout 的只读 hash 对账

旧 checkout：`/data/pclancy3/yi/flare-data/1-Cr-Sb2Te3/3.fine-tuning/2-layer/X-FORCE`。它的 `main` commit `3fa6bb8` 已是 canonical X-FORCE 主线的祖先，没有独有分支提交；完整 checkout 仍暂时保留，因为其中存在 E3 staged WFC Git blobs 和 11 个未跟踪文件，且用户尚未决定两份 WFC blobs 的处置。

2026-12-01 14:48:19–14:48:35Z 对旧 checkout 中与 X-FORCE archive manifest 匹配的候选做了一次源端流式 SHA-256；数据未写出 Rockfish，也未更改源路径。逐文件在读取前后记录 `lstat` 与 fd `fstat` 的 size/mtime/inode/device/ctime，全部稳定。

| 分组 | 文件数 | 逻辑字节 | 哈希结果 | 处理状态 |
|---|---:|---:|---|---|
| E1 | 44 | 678,929,792 | 44/44 与 archive SHA-256 一致 | 作业都已终态；作为重复载荷清理候选。删除前仍需核对源路径当前使用并留下逐项删除回执 |
| E3 | 517 | 1,945,876,707 | 517/517 与 archive SHA-256 一致 | 作业 ID/重启依赖未闭合；HOLD，保留源路径 |
| 合计 | 561 | 2,624,806,499 | 561/561 `HASH_MATCH_ARCHIVE` | 无 missing、mismatch、unstable 或 hash error |

原始逐文件结果见 [FILE_HASH_AUDIT.tsv](e1_e3_archive_hash_audit_r57/FILE_HASH_AUDIT.tsv)，SHA-256 `221d261fb9f0604df46d0b6fb1b779a9c4294082374a64d0b21c7fa373fd3a0a`；运行摘要见 [HASH_AUDIT.log](e1_e3_archive_hash_audit_r57/HASH_AUDIT.log)，SHA-256 `7f5d583a7da06864f910def3daff25040acb2abb3321b39060a053677d3bc7d8`。此核验只覆盖精确候选项，不代表整个旧 checkout 已逐项去重。两份 staged-added、worktree-deleted 的 `wfc1.dat`/`wfc2.dat` blob 不在候选清单，Git 对象大小合计 9,838,899,512 B，仍未哈希、未迁移、未删除；用户决策前继续保留旧 `.git`。

旧 MigrationBench checkout 中的 13 个未跟踪文件已逐项审阅：内容为过时 rebuttal 材料、固定旧路径的 launcher、不可运行的 NUL-byte Python 文件和空临时文件；无独有主线提交，也未发现凭据或删除命令。它们不是可直接合入主仓库的研究证据，先完成映射再处理旧 clone。

## 3. 数据库/证据链目标层级与当前完成状态

```text
论文版本与 claim / figure / table cell
  └── publication link（精确 manuscript/Overleaf revision + claim/cell ID）
      └── result / metric observation（状态：planned/observed/failure/diagnostic/accepted）
          └── evaluation attempt（protocol、seed、job、环境、处理代码 revision）
              ├── model checkpoint（精确 SHA-256、family、训练 lineage）
              ├── input / structure / trajectory（原始 artifact SHA-256）
              └── raw output / log / scheduler evidence（artifact URI + SHA-256）
                  └── source-native SQL snapshot（版本、schema、snapshot hash）
```

Git 仓库保存 schema、查询、紧凑证据和来源指针；大型 raw/model/trajectory/result DB 放在两个集中 archive 根或保留有界的项目运行目录。每个 SQL sidecar 必须声明时间/commit 范围、源库 hash、粒度、缺失项和只读查询；通过 hash 相等能建立身份/内容对应关系，但不能单独证明任务等价、结果可复用或科学结论成立。

| 能力 | 已有可复用成果 | 仍未达到 SOTA 完整度的边界 |
|---|---|---|
| 清理与目录导航 | R56 三根 personal roots inventory；R27/R28 两仓主线同步；cross-element 归档 receipt；MatPES status sidecar；旧 X-FORCE 561 个候选文件精确 hash 对账 | E1/E3 旧副本尚未完成 path-use/删除闭环；WFC 两组处置等用户方向；workspace ws6 缺失、ws8 运行中 |
| MB 矩阵可查询 | 中心 catalog + source-pinned auxiliary SQL snapshots；Figure 5、Table S5、R05/Task3 等来源索引 | 44×16 目录设计有 110 条稀疏 coverage；639 条 claim inventory 中大量 MISSING/PARTIAL；227 个数值表格单元缺 cell→source-row 键；Figure 5 仍有 24 个 SHA 空缺和 12 组 hash 冲突 |
| DUAL-X 复用 MB | X-FORCE SQL reuse-discovery package，按 exact SHA 连接历史 MB export，并保留 unmatched/conflict；MB main pointer 已更新到 `cc2c32d` | 它不是当前全量矩阵，也不证明 DUAL-X 的运行/科学结果；414 个设计单元仅 80 run rows；新 workspace R2 SQL 包还在整理中 |
| 主动学习证据回路 | failure-mode 和诊断导航、分组 run/retry 索引 | 还没有闭合 `diagnostic → decision → selected label → retrained checkpoint → matched holdout gain`；不得宣称诊断稳定贡献了增益 |

因此，代码主仓库的 branch/工作树已收敛到各自唯一 `main`，但“论文全文所有数值/图表 E2E 可追溯”和“完整 MB 模型矩阵与 AL 增益数据库”尚未完成。接下来的工程顺序是：先完成活动 workspace/旧副本映射和允许的去重；再补 publication cell→source row→attempt/artifact 键；补完整 model×task design/attempt coverage 和失败状态；将可复用的 MB checkpoint/result 以 exact identity 指针给 DUAL-X；最后闭合诊断至 matched holdout 的 AL 决策链及自动化验收。

## 4. 保留/决策边界

1. **正在运行的 DUAL-X ws8**：2026-12-01 14:43:43Z Slurm 观察到 array tasks `33370192_[3-5]` 为 RUNNING；相关 ws8 workdirs 仍原地保留。独立 workspace R2 SQL 包正在经 PR 形成；记录 snapshot 与 scheduler observation 分表，不推断行间关系。
2. **intercalation 的 8 个 WFC**：约 38.87 GB；原先用户 async 选择尚未返回。已存在可选保留/仅留 endpoint/全清的决策项；本增补不把 R1 已授权删除范围外推到它们。
3. **旧 X-FORCE staged WFC blobs**：两份合计约 9.84 GB，仅 Git object 可寻回，不在当前 archive manifest；可选恢复入集中归档、保留旧 clone 或放弃。用户选择前不修改。
4. **E1 同哈希副本**：44 个文件与 archive 已逐项同 SHA，作业终态；等待 path-use 检查和逐项删除 receipt 后才执行源副本清理。E3 517 个文件同 hash 但来源作业/重启依赖不明，继续 HOLD。

## 5. 记录与复现

- R2 inventory、R56 hierarchy map 及既有 receipts 继续通过 R56 原文导航；其快照时间戳和统计边界不变。
- 本增补与 hash TSV 是 R57 append-only evidence；不修改旧 manifest、科学结果或源路径。
- Rockfish 修改仅限此前已授权的 Git 主线同步和 PR bundle/runs receipts；本轮 E1/E3 哈希对账为只读。
