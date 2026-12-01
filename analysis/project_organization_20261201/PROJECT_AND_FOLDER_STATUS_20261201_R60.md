# 三根个人目录的项目层级与整理状态 — R60

**记录时间：** 2026-12-01 16:13 UTC

**范围：** 仅 `/data/pclancy3/yi`、`/scratch4/pclancy3/yi`、`/scratch16/pclancy3/yi` 这三条用户个人根目录及其已授权项目索引；不遍历其他用户目录或整个挂载点。
**依据：** R57、R58、R59，PR #100 / PR #39 合并信息，以及 Scratch16 canonical sync R32 / R20 receipts。旧报告保留各自时间点，本文是增量状态图，不重写旧记录。

## 三根目录的职责和快照边界

```text
/data/pclancy3/yi/       长期个人数据、环境、来源材料和旧 checkout
└── 只对 MigrationBench / X-FORCE 相关旧 checkout 做定向对账与清理

/scratch4/pclancy3/yi/   Cr-Sb2Te3、WSe2 的较小运行配方与辅助材料
└── 保持各自研究用途；没有识别出需要并入两个 canonical 仓库的主线

/scratch16/pclancy3/yi/  集群执行区、两个唯一 canonical checkout、项目归档及分开的实验 workspace
    ├── 两个 Git 源仓库
    ├── 与项目一一对应的集中 data archives
    ├── 有运行约束的研究 workspace / 日期化 campaign
    └── 独立研究基础设施、其他项目和待映射旧材料
```

R58 使用的三根 inventory 是 Rockfish `login02` 在 **2026-12-01 09:53:13–10:18:09 UTC** 按顺序完成的 metadata-only R2 扫描，不是原子快照、实时 quota 或可回收空间测量：

| 个人根 | R2 普通文件 | R2 目录 | R2 symlink | R2 逻辑路径字节 | 边界 |
|---|---:|---:|---:|---:|---|
| `/data/pclancy3/yi` | 673,601 | 79,150 | 22,992 | 257,588,816,651 | 早于 R59 的 E1 清理；不得把该数写作清理后的当前总量 |
| `/scratch4/pclancy3/yi` | 2,875 | 59 | 0 | 382,958,312 | 当前整理判断以 R2 与后续已记录扫描为界，不代表 quota |
| `/scratch16/pclancy3/yi` | 246,336 | 41,467 | 1,273 | 1,438,564,855,420 | R2 早于 cross-element move、后续 Git 和文件操作；旧目录大小不能重复计为当前副本 |

该 inventory 只用 `lstat` 记录目录项，不读取普通文件内容或跟随 symlink。R59 记载 `/data` 后续只删除了明确列出的 44 个 E1 重复文件；不从 R2 总量推算删除后的全根统计。逻辑字节、inode 分配估算和 quota 变化是不同量。

## Scratch16 项目层级

```text
/scratch16/pclancy3/yi/
├── MigrationBench/                         唯一 MB canonical Git 主线
│   └── paper/code/SQL/schema/紧凑证据/可审查 source maps
├── MigrationBench_data_archive/            MB 集中 archive，非 Git
│   └── raw/model/checkpoint/MD/NEB/QE/SQLite snapshots/transfer 和清理 receipts
├── X-FORCE/                                 唯一 X-FORCE / DUAL-X canonical Git 主线
│   └── 设计、方法、claims、workspace index、SQL、MB 精确身份复用接口
├── X-FORCE_data_archive/                    DUAL-X 集中 archive，非 Git
│   └── 大型模型/轨迹/运行源库和操作 receipts
├── dualx_al_20261129/                       独立 DUAL-X campaign workspace；不等于 archive
├── revision1_migrationbench_runs/           R1 campaign 输出与保留的原始证据
├── cross_element_generalization_*           已迁入 MB archive；旧路径留兼容 symlink
├── intercalation_switch_audit_20261130/      独立、日期化新试验
├── intercalation_r0r1_20261130/              分开的 R0/R1 workspace，campaign 关系仍需对账
├── neb_data_infra/                           独立 NEB source-data infrastructure
├── FLARE/                                    独立长期项目
├── Gen-COMPAS/, Smoke-Tests/                 独立项目/仓库边界
└── 其他日期化 campaign 与旧 sidecars           映射前保留，不假定已并入 archive
```

**组织规则：** MigrationBench 和 X-FORCE 是这两个协作项目的 canonical code roots；各自 data archive 保存不可入 Git 的大型来源材料。campaign directory 仍可保留在原路径，通过 source ID、commit、artifact/checkpoint hash、manifest、job/attempt 与只读 SQL 连接。SQL pointer 不代表 payload 已物理搬迁；同名目录不证明是副本。`Gen-COMPAS`、`Smoke-Tests`、`FLARE` 和 `neb_data_infra` 保持其独立来源/项目边界。

## Canonical Git refs 与 Scratch16 receipts

| 仓库 | 当前 GitHub `main` 与 Scratch16 HEAD | Rockfish 验收 receipt | 同步状态 |
|---|---|---|---|
| MigrationBench | `0ed803c3c6e5e12e88befb2d881e12e6f81a25e5`，PR #100 | `/scratch16/pclancy3/yi/MigrationBench_data_archive/storage_audits/canonical_mainline_sync_20261201_r32/ROCKFISH_SYNC_RECEIPT_R32.json` | R32 记录 verified bundle、fast-forward only、clean `main`、local/origin HEAD 与 tree 相符；PR `test-and-audit` 成功 |
| X-FORCE | `a1a9ccc1fdbfe066083cfc500fd894d479cd3e5c`，PR #39 | `/scratch16/pclancy3/yi/X-FORCE_data_archive/storage_audits/canonical_mainline_sync_20261201_r20/ROCKFISH_SYNC_RECEIPT_R20.json` | R20 记录 PR #38/#39 后 verified bundle、fast-forward only、clean `main`；PR #39 guardrails 成功，并 pin MB `0ed803c3…` |

R32/R20 的 transfer bundles、bundle SHA-256、目标 tree、旧 HEAD 和连接性检查均写在对应 receipts。它们证明这些时间点的两个 Scratch16 canonical checkouts 与各自 GitHub `main` 对齐；不证明非 Git campaign 完整、科学结果被接受或全站 workspace 没有其他内容。

## Manuscript source identity boundary

`paper/revision1/` in the canonical MigrationBench Git repository is the **pinned submitted Revision 1 source** for the audited publication package. The authority audit records source-sync baseline commit `334260cdda3869d55999081cd610b34bfba53257`; the submitted-tree comparison uses release commit `f924ca6c11236c4b75469e290a0abff884c56c02`. These are distinct source-record roles, not claims that either is the latest live Overleaf ref. On the current GitHub main, the submitted main and SI files have these SHA-256 values:

| Submitted file | SHA-256 |
|---|---|
| `paper/revision1/sn-article-final.tex` | `a2252edcf786a4ce575eb6afaa018b1b8aad5b8266874934b3da5fd95566416f` |
| `paper/revision1/sn-article-SI.tex` | `2e65eb40ca03c0b90332ae64998447f453e33acdfeabfe51be8dcc66b8226ab5` |

A separate read-only Overleaf capture pinned `main` at `de5adab0f53f0161878d12eb87a7b58b9196a8d4` at **2026-12-01 07:03:51 UTC**. Its captured main and SI blobs matched the submitted versions in that comparison. This is a time-stamped prior capture; no new Overleaf fetch was made for R60 at 16:13 UTC, so a later/current Overleaf tip is **not bound by this report**. The source authority and tree-comparison reports preserve those distinctions; no manuscript text, scientific status or figure was changed here.

## 三根范围内的目录状态

| 根/层 | 已整理到的状态 | 保留 / 未完成边界 | 下一步 |
|---|---|---|---|
| `/data`：旧 X-FORCE checkout | R57 对 E1/E3 archive 候选 561 个文件做精确源端 SHA 对账；R59 删除 E1 44 个文件（678,929,792 logical B），保留 Rockfish receipt 与 X-FORCE PR #38 SQLite cleanup ledger | E3 517 个文件（1,945,876,707 B）仍 HOLD：虽同 archive SHA，job/restart 关系未闭合。旧 `.git` 两个 staged WFC blobs 合计约 9.84 GB、未入 archive，继续保留 | 先查 E3 job/重启与源路径使用；决定 staged WFC blobs 如何归档前不删旧 `.git` |
| `/data`：旧 MigrationBench checkout | 13 个小型 untracked 项已逐项审阅；未发现独有可直接合入主线的提交 | 19 个 >10 MB 候选没有 exact path+size manifest 命中且未重哈希，保留。另一个 320,656,648 B 轨迹已 exact path/size/SHA 命中 archive，但 canonical `MODEL_REGISTRY.tsv` 仍引用旧 `/data` 路径 | 先把 registry 改成可恢复的 archive pointer，记录读取/重跑策略，再评估该精确源路径；不要删除整个旧 clone |
| `/scratch4` | Cr-Sb₂Te₃ (`2.Cr-Sb2Te3`) 与 WSe₂ (`3.WSe2`) 辅助目录已纳入三根 inventory；R2 约 382.96 MB 逻辑路径字节 | 不并入 MB/X-FORCE data archives；R58 未发现独立 canonical Git 主线需要合入 | 保持原项目边界；只有在出现可复现映射与明确重复证据时再评估迁移 |
| `/scratch16`：cross-element | 两个 `cross_element_generalization_*` 大目录按同文件系统 move receipt 迁入 MB archive；旧名称是兼容 symlink，不计为第二份副本 | 迁移核验基于 move receipt 与目录 metadata，不是对每个 payload 新算 hash | 保留兼容链接；将归档路径/manifest 用于后续检索 |
| `/scratch16`：DUAL-X workspace | R57/R58/R59 将 `ws1–ws8` 作为独立 workspace map；R59 15:22 UTC owner-only Slurm 快照见 `ws8/omat0_ft` array `33370192_[3-5]` RUNNING、`_[0-2]` COMPLETED；workspace `ws6` 缺失 | scheduler 是有时间戳的观察，不代表此刻状态；活动输出不可移动。14:20 metadata / 14:43 Slurm 记录分表，不推断 row-level 结果关系 | 等 ws8 所有作业终态后再核对输入/输出和路径；解释/补记 ws6 缺口，之后才讨论 workspace 归档 |
| `/scratch16`：intercalation | R0/R1 与 switch-audit 分开存放，保留 campaign 来源边界 | 新试验的 8 个 WFC 约 38.87 GB，job/restart/保留方向未闭合 | 先核对当前 job、打开文件和重启依赖，再按已给用户的保留决策处理；既有 R1 删除许可不外推 |
| `/scratch16`：Revision 1 清理 | R1 runs 中此前明确授权的 4,298 个 WFC/mixing 文件（1,036,297,176,856 logical B）已有 itemized receipt；transfer partial 另有独立删除收据 | 历史 catalog snapshots 保持不可变；既有清理字节不并入新 totals | 只沿用原授权和历史回执；不把清理范围扩大到别的 campaign |
| `/scratch16`：grouped-A2 | 三个 source trajectories 有 archive exact size+SHA 对应项，合计约 1,781,506,196 B；原始 source path 作为历史 provenance 保留 | 源文件尚未删除；过往检查仅证明当前 Slurm WorkDir 不指向该目录，不能排除其他启动路径的读者 | 删除前重新核对 exact-path 使用/恢复关系，完成逐项 receipt；此前保留 |
| `/scratch16`：训练与 provenance 历史 | 2,997 个中间 MACE checkpoints 按现有 `keep-all` 策略保留；历史 catalog snapshots 不可变 | 这些模型/运行史不是可由大小或 basename 推断出的重复件 | 维持当前保留策略；无新的删除动作 |

R59 删除回执对 E1 记录：44/44 文件源端与 archive 内容 hash 匹配，删除前 lstat/hash 后状态相同，删除后 44/44 缺失；9 个相关 Slurm IDs 已终态且未在当前队列，login02 的 `lsof`/`fuser` 未见持有者。该检查不能排除非 Slurm 进程或未来重启，也没有测得 quota/free-space delta。因此状态仅为“精确 E1 路径删除已验证”，不外推到整个旧 X-FORCE checkout。

## SQL / 论文与模型复用的当前闭合度

MigrationBench PR #100 新增独立 `revision1_s3_cell_source_links_r1` sidecar：

- Repo 路径：`analysis/revision1_evidence_bridge_20261126/revision1_s3_cell_source_links_r1/`；SQLite SHA-256 `6f11f07276b8a013d05bc0d332db3f6201662163280b24d69e45fcc51b4adb5e`，143,360 bytes，权限 `0600`，`quick_check=ok`、FK violations 0。
- 映射仅覆盖 Revision 1 Table S3 的 24 个数值 count cells；一个文本 header 保留在 claim inventory 但不进入此 numeric sidecar。使用显式 `(observable, path_class, group)` 键，值只作验证，不作 join key。
- 24 个链接全部到 R4 inventory-count result 与 R02 source row；R05 比较有 18 个 `R05_MATCH` 和 6 个 `GROUP_RECLASSIFICATION_CONFLICT`（`scratch_legacy` 分组不等同于 R05 的两组）。
- 24 个 claim rows 仍为 `PARTIAL`；`run_attempt_linkage=NOT_LINKED`、`scientific_acceptance=NOT_ASSESSED`。这证明表格 inventory 来源链接，不证明模型结果、实验 attempt 或科学接受。

R59 记录的 Table S4 / S5 结果对象应与 Table S3 的 24-cell link 分开看。S4 的 28 个对象有处理输入引用，但 manuscript cell label/version 到 claim inventory 的 cell-level key 与 attempt link 未闭合。S5 有 24 个 DFT NEB cells、0 个 run/attempt links：12 行链接至 6 个唯一 `neb.out` 文件，12 行无现存 output link；状态为 12 `PROVISIONAL`、12 `PROVENANCE_PARTIAL`。可能存在的 `TABLE_OBJECT` 容器级 crosswalk 不等于数值 cell→source row→attempt 链；这里仍将细粒度 publication cell lineage 标为 unresolved，不能按相似值补链或提升状态。

整体数据库仍是版本化 source-native SQLite snapshots、sidecars 与 federation，不是已经归一并覆盖全文的单一数据库。R59 的 639 行 claim inventory 仍为 13 `TRACEABLE` / 313 `PARTIAL` / 313 `MISSING`；227 个 numeric table cells 都是 `PARTIAL`。S3 sidecar 没有提升这些状态。R59 的模型空间为 44×16=704 个设计 cells；R4 的 110 条 coverage rows 只形成 52 个唯一非空 model×task pairs，不能把 coverage rows 当作完成测量。DUAL-X v14 的 414 个 design cells 和 80 个 run rows 也不是完整模型结果矩阵。现有失败模式审阅没有闭合 `diagnostic → decision → selected label → retrain → matched holdout gain` 的事件链。

**因此，目录层级和版本化证据导航已明显集中，但“全文 claims / 每个图表和单元 E2E 可追溯”及“MB 完整模型矩阵可被 DUAL-X 直接复用”的目标仍未完成；不把工程同步、SQL link 或 hash identity 写成科学结论。**

## 有序下一步

1. 完成旧 MigrationBench clone 中那条 320.7 MB 数据路径的 registry/archive-pointer 修正与恢复策略，再评估单路径清理；E3 和 WFC blobs 继续 HOLD。
2. 等 DUAL-X ws8 终态后做 workspace-level manifest/output reconciliation，解释 ws6 缺失，再移动或归档非活动内容。
3. 对 grouped-A2 三个源副本补 exact-path 使用/恢复核对与逐项 receipt；不删除历史 provenance 记录。
4. 将全稿 claim / figure-panel / table-cell 逐项连接到固定 manuscript revision、source snapshot、模型/输入、evaluation attempt、raw/derived artifact hash 与处理版本；无证据行保持 MISSING/PARTIAL。
5. 补齐 MB model×task 的设计、attempt、metric、失败和未执行状态；区分 coverage metadata 与实际观测，不能补零或推定完成。
6. 以 checkpoint SHA 建立 MB→DUAL-X identity bridge，再按 task/protocol/input/attempt 判断是否能复用结果；保留 unmatched/conflict，不把模型同一性当作结果等价。
7. 将诊断、采集决策、选中标签、重训 checkpoint 与匹配 holdout outcome 记录成可审计事件链；在闭环数据存在前不声称主动学习增益。
8. 仅在恢复、path-use、owner scope、科学 status 和逐项收据完整时清理其他大型候选；逻辑字节不作为 quota 释放证据。

## 可复核路径

- 本报告的历史三根 inventory 与分层图：[R56](PROJECT_AND_FOLDER_STATUS_20261201_R56.md)、[R57](PROJECT_AND_FOLDER_STATUS_20261201_R57.md)、[R58](PROJECT_AND_FOLDER_STATUS_20261201_R58.md)、[R59](PROJECT_AND_FOLDER_STATUS_20261201_R59.md)。
- 稿件 source authority：[MANUSCRIPT_SOURCE_AUTHORITY_AUDIT_R3](../revision1_evidence_bridge_20261126/claim_matrix_r3/MANUSCRIPT_SOURCE_AUTHORITY_AUDIT_R3.md)；time-stamped Overleaf tree capture：[R4 README](../revision1_evidence_bridge_20261126/claim_matrix_r4_overleaf_live/README.md) 与 [capture manifest](../revision1_evidence_bridge_20261126/claim_matrix_r4_overleaf_live/CAPTURE_MANIFEST.json)。
- R58 inventory rollup：[个人根一级目录 TSV](root_level_rollup_r58/PERSONAL_ROOTS_TOP_LEVEL_R2.tsv)；扫描数据库与查询见 [R2 inventory bundle](../project_organization_20261126/scoped_personal_inventory_20261201_r2/README.md)。
- R59 旧副本核验：[E1/E3 hash audit](e1_e3_archive_hash_audit_r57/FILE_HASH_AUDIT.tsv)、[旧 MB 大文件清单](legacy_mb_clone_r2/OLD_MIGRATIONBENCH_CLONE_LARGE_FILES.tsv)。Rockfish 删除回执/44 行 manifest 位于 `/scratch16/pclancy3/yi/X-FORCE_data_archive/storage_audits/legacy_checkout_cleanup_20261201_E1/`。
- PR #100 S3 sidecar：[README](../revision1_evidence_bridge_20261126/revision1_s3_cell_source_links_r1/README.md)、[queries](../revision1_evidence_bridge_20261126/revision1_s3_cell_source_links_r1/queries.sql)、[snapshot manifest](../revision1_evidence_bridge_20261126/revision1_s3_cell_source_links_r1/snapshot_manifest.json)。
- Scratch16 MB R32 receipt：`/scratch16/pclancy3/yi/MigrationBench_data_archive/storage_audits/canonical_mainline_sync_20261201_r32/ROCKFISH_SYNC_RECEIPT_R32.json`。
- Scratch16 X-FORCE R20 receipt：`/scratch16/pclancy3/yi/X-FORCE_data_archive/storage_audits/canonical_mainline_sync_20261201_r20/ROCKFISH_SYNC_RECEIPT_R20.json`。
