# 三根个人目录一级结构与当前主线 — R58 增补

**记录时间：** 2026-12-01 14:58 UTC
**范围：** 仅 `/data/pclancy3/yi`、`/scratch4/pclancy3/yi`、`/scratch16/pclancy3/yi`。源数据未复制或修改。本文件补充 R56/R57 的项目地图，导出一级目录 rollup，并记录 PR #97/#36 合并后的 Scratch16 同步状态。

## 三根目录如何分工

| 根 | R2 顺序扫描中的规模 | 主要职责/组织判断 | 当前整理状态 |
|---|---:|---|---|
| `/data/pclancy3/yi` | 673,601 files、79,150 dirs、22,992 symlinks、257,588,816,651 logical B | 长期个人数据、conda 环境、FLARE 与历史项目/checkout。一级目录中 `flare-data` 约 202.55 GB、`.conda` 约 45.72 GB；本次只处理与 MB/X-FORCE 相关的旧 clone 索引，其他课题和环境不合并。 | 两个相关旧 clone 已映射。旧 MB checkout 没有独有分支提交；13 个未跟踪文件已审阅。旧 X-FORCE checkout 的 561 个候选源文件已做 archive SHA-256 对账；E1 等待最后 path-use/删除 receipt，E3 和 staged WFC blobs 保留。 |
| `/scratch4/pclancy3/yi` | 2,875 files、59 dirs、382,958,312 logical B | Cr-Sb₂Te₃、WSe₂ 项目配方/辅助数据。R2 一级目录主要是 `2.Cr-Sb2Te3`（约 378.59 MB）和 `3.WSe2`（约 4.37 MB）。保持独立于论文主仓库和 Scratch16 大数据归档。 | 已纳入个人范围盘点；未发现需要并入 MB/X-FORCE 主仓库的独立主线。继续保留项目边界。 |
| `/scratch16/pclancy3/yi` | 246,336 files、41,467 dirs、1,273 symlinks、1,438,564,855,420 logical B | 集群计算主区：两个规范 Git 仓库、相应大载荷 archive、模型/MD/NEB/DFT 运行和分开的研究项目根。R2 对 cross-element 目录的记录早于迁移；当前兼容链接指向 MB archive，不是重复副本。 | MigrationBench 与 X-FORCE 唯一主线 checkout 已分别同步到 PR #97/#36 后的 GitHub main；两个 checkout 均为干净 `main`，连接性检查通过。运行中的 ws8 保留原位。 |

三根逻辑字节合计 1,696,536,630,383。它们来自 2026-12-01 09:53:13–10:18:09Z 的顺序 metadata inventory，遍历错误为 0；扫描不是原子快照。该数字、一级目录 rollup 和 inode 分配估算均不代表当前 quota 或删除后释放量。

完整的一级目录列表（353 条，包含三根下目录/文件的扫描时名称、类型、文件数、子目录数、symlink 数与逻辑字节）见 [PERSONAL_ROOTS_TOP_LEVEL_R2.tsv](root_level_rollup_r58/PERSONAL_ROOTS_TOP_LEVEL_R2.tsv)，SHA-256 `e7738e391873e967c2f2d4f08cc02626e5ac3ce28c11032e6e709fc2485967ec`。它按 R2 inventory DB 的 `top_level_name` 导出，不读取普通文件内容。请把表中旧时一级目录体量与 R56 记录的后续 move receipt 合读；例如 cross-element 两个根在扫描时仍为 DIR，后来变成指向 archive 的 symlink。

## 研究数据和仓库的推荐层级

```text
/scratch16/pclancy3/yi/
├── MigrationBench/                 唯一 MB Git 主线：论文、代码、图表、证据 schema/query
├── MigrationBench_data_archive/    MB raw/model/checkpoint/trajectory/QE/SQL snapshot 与操作回执
├── X-FORCE/                        唯一 DUAL-X Git 主线：设计、claim、AL、SQL、MB 身份桥接
├── X-FORCE_data_archive/           DUAL-X raw/model/trajectory/source-results 与同步回执
├── dualx_al_20261129/              工作区快照；ws8 活动，ws6 缺失，暂不搬动
├── cross_element_generalization_*  已归档；旧名称保留相对兼容链接
├── intercalation_switch_audit_20261130/  独立新实验；WFC 方向待用户决策
├── intercalation_r0r1_20261130/    单独的 R0/R1 实验；campaign 关系待对账
├── revision1_migrationbench_runs/  R1 历史 runs；已授权的 WFC/mixing 清理有回执
├── FLARE/                          长期项目，保持源数据与训练项目边界
├── neb_data_infra/                 NEB 数据基础设施
└── Gen-COMPAS/, Smoke-Tests/        独立研究仓库/项目，保持自身主线
```

在 Git 中保存可审查的方法/claim/代码、schema/query、紧凑 hash-pinned 证据和 archive pointer。大型原始输出、模型权重、MD 轨迹、QE 数据和运行数据库放集中 archive 或保留必要的有界运行根。跨项目连接使用精确 commit、checkpoint hash、artifact hash 和 protocol；不能仅凭名称或模型标签复制结果。

## 当前规范主线与 sync receipts

| 仓库 | GitHub `main` / Scratch16 `HEAD` | Tree | 回执 |
|---|---|---|---|
| MigrationBench | `4bb48d5a7a6277d87eac8fde8401b337839027db` | `dd48c44d17018e2514c64fd12b11b13a76045f62` | `/scratch16/pclancy3/yi/MigrationBench_data_archive/storage_audits/canonical_mainline_sync_20261201_r29/` |
| X-FORCE | `dc0e8980199f1882e376af964815498f165e47eb` | `9b590e922f74d67134531300331051cbaf598fbf` | `/scratch16/pclancy3/yi/X-FORCE_data_archive/storage_audits/canonical_mainline_sync_20261201_r18/` |

MigrationBench #97 将 R57 层级图和 E1/E3 精确哈希账目合入 main。X-FORCE #36 合入 14:20Z workspace metadata index 与单独的 14:43Z Slurm capture SQL 包：68 条索引记录、64 个小型 manifest/document hashes、0 个 payload hashes；ws6 缺失；workspace 行与 `squeue` array-task / `sacct` parent capture 分表，既不连接到结果也不代表当前队列。#36 CI guardrails 通过。两个 Scratch16 Git worktree 在同步后都是干净 `main`。

最新 owner-only Slurm 刷新（2026-12-01 14:57 UTC）显示 ws8 作业 `33370192_[3-5]` 仍为 RUNNING；`_[0-2]` 已 COMPLETED。不要在相关 workspace 仍有活动作业时归档或删除。

## 清理与论文证据进度

- 已完成并保留回执：明确授权的 Revision 1 清理（3,817 WFC + 481 mixing restart，共 4,298 个文件，逻辑长度 1,036,297,176,856 B）；旧 transfer partial 1,966,440,448 B；cross-element 大目录迁入 archive 并保留兼容 symlink。
- 精确副本候选：旧 `/data` X-FORCE checkout 的 E1 44 个文件（678,929,792 B）和 E3 517 个文件（1,945,876,707 B）与 archive SHA-256 逐文件匹配，读前后元数据稳定。E1 已知作业都终态，最后 path-use/删除回执仍在收集；E3 作业/重启依赖未知，HOLD。
- 决策前保留：intercalation 8 个 WFC（约 38.87 GB）；旧 X-FORCE `.git` 中两份 staged WFC blobs（约 9.84 GB、尚未进入 archive）；活跃 ws8 工作区；2,997 个中间 checkpoint 按既有 keep-all 策略保留；历史 provenance DB snapshots 保留。
- 论文数据库仍不是全文完备的 SOTA E2E trace：MB 设计矩阵、数值表格单元到 source row 的连接、Figure 5 checkpoint hash 缺口、QE/NEB attempt 来源和主动学习的 `diagnostic → decision → label → retrain → matched holdout gain` 均有明确缺口。X-FORCE 复用包目前通过精确模型身份暴露 MB 历史输出，不把身份命中说成已完成 DUAL-X 结果或科学接受。

**下一工作顺序：** 完成 E1 的安全源副本清理和旧 checkout 路径收敛；等 ws8 终态并补齐/解释 ws6；将全文 figure/table/claim cell 键连到 source snapshot、attempt、artifact hash；扩充 model×task coverage 与 failures；最后实现跨项目 SQL 可复用接口和诊断到 matched-gain 的 AL 事件链。
