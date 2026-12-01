# MigrationBench 项目与目录层级、清理状态 — R56

**报告时间：** 2026-12-01 UTC
**撰写基线：** 初稿基于 MigrationBench `main` `df66235d065672e285334c5bf29b7d971f310547` (tree `9dc1165739a4c37aed754c9f4818f308d8fe3bd7`)。PR #94 `codex/matpes-md-status-sql-r1` 于 2026-12-01 13:46:23Z 合并，`test-and-audit` 通过；其 MatPES 1 ns SQL sidecar 已纳入本报告当前状态描述。X-FORCE PR #33 也已合并。PR #95 于 13:51:22Z 合并，加入本报告。以下 GitHub refs 是 PR #96 基线 `d70b3bc` 时查询的主线状态；Rockfish checkout 是否已同步到这些 commit，以 §3 所链接的最新 sync receipt 为准。

**后续核对：** R2 inventory 在 09:53–10:18Z 扫描时，两个 cross-element 顶层名称仍是普通目录；10:34:02Z 的同文件系统迁移回执随后将其改为指向 archive 的兼容 symlink。当前只读路径核对确认 2/2 链接和目标目录计数与回执相符（该核对在 14:04:14Z 的 Git 同步后、14:07:44Z 前完成，单次命令时间未记录）。因此 §2 中的 891 GB 是迁移前快照，不能作为当前额外副本或可回收空间；§5 对这两个路径的待决项已解除。原始文件未逐个重哈希，依据是同文件系统 rename 回执及相符的 metadata counts。见 [move receipt](../project_organization_20261126/cross_element_generalization_archive_r1/ARCHIVE_MOVE_RECEIPT_R1.json)，SHA-256 `eff11acb204f71a1a9b4dc4458658d9e6efe2ef6331aeeea6e4cbbd7b14b4e1a`。

**范围：** 只汇总用户授权的 `/data/pclancy3/yi`、`/scratch4/pclancy3/yi`、`/scratch16/pclancy3/yi`，以及这三根目录中与 MigrationBench、X-FORCE/DUAL-X 直接相关的项目索引。未扫描其他所有者目录，也没有读取、移动或删除原始科学数据。本报告是 R56 新增版本；R53/R55 保持原样。

## 1. 当前目录盘点快照

以下数字来自 owner-only metadata inventory R2 `personal-roots-r1-20261201-r2`，Rockfish `login02` 上按顺序扫描，开始 `2026-12-01T09:53:13Z`、结束 `2026-12-01T10:18:09Z`。它不是同一瞬间的原子快照：扫描期间目录可能变化。方法只对路径做 `lstat`；不读普通文件内容、不跟随符号链接。3 根目录 traversal error 均为 0。

| 个人根目录 | 普通文件 | 目录 | 符号链接 | 逻辑字节 | inode 去重分配字节* |
|---|---:|---:|---:|---:|---:|
| `/data/pclancy3/yi` | 673,601 | 79,150 | 22,992 | 257,588,816,651 | 257,957,907,456 |
| `/scratch4/pclancy3/yi` | 2,875 | 59 | 0 | 382,958,312 | 403,117,056 |
| `/scratch16/pclancy3/yi` | 246,336 | 41,467 | 1,273 | 1,438,564,855,420 | 1,438,460,732,928 |

合计逻辑字节为 1,696,536,630,383。`*` 分配量是清单按 inode 去重后的元数据估计，不是文件系统 quota、可回收空间或配额变化；硬链接、压缩、并发写入、文件系统计费和权限视图都会影响两者关系。快照自身是 518,832,128 字节 SQLite，权限 `0600`，SHA-256 `496a801ddb9b9b95af8198bede57ac3427abba9cc77ce258062eacbedc42eb4d`，`quick_check=ok`、外键违规 0。源说明和查询见 [R2 inventory README](scoped_personal_inventory_20261201_r2/README.md)、[R2 rollup](scoped_personal_inventory_20261201_r2/SNAPSHOT_SUMMARY_R2.json)、[R2 queries](scoped_personal_inventory_20261201_r2/queries.sql)。

## 2. 项目层级与推荐归档逻辑

目录应按“论文/软件主仓库 → 对应的大型不可入 Git 载荷 → 项目工作区 → 独立基础设施和其他课题”阅读。项目同名不代表内容已经同步；归档前需要以路径、manifest、hash、作业/attempt 和使用状态核对。

```text
/scratch16/pclancy3/yi/                 研究计算与两个规范主仓库
├── MigrationBench/                     论文、方法/代码、图表源、SQL schema/query、紧凑证据索引
├── MigrationBench_data_archive/        MB 原始输入、模型/检查点、MD/NEB 轨迹、QE 输出、SQL 快照、清理/同步回执
├── X-FORCE/                            DUAL-X 代码、主张、任务注册、SQL、MB 精确身份/复用指针
├── X-FORCE_data_archive/               DUAL-X 原始载荷、权重、源结果 SQLite、同步回执
├── dualx_al_20261129/                  ws1–ws8 AL 工作区；ws6 当前缺失
├── cross_element_generalization_*      训练/检查点大目录；需逐路径与 archive 对账
├── intercalation_switch_audit_20261130/
├── intercalation_r0r1_20261130/         新的 QE/NEB 试验和 WFC；使用状态需核实
├── neb_data_infra/                     独立 NEB 来源数据基础设施
├── Gen-COMPAS/, Smoke-Tests/            各自独立的主仓库/项目
└── 其他按日期命名的试验根目录        暂保留项目边界，先追溯再整理

/data/pclancy3/yi/                       owner 的长期项目数据、环境、FLARE 来源/数据
/scratch4/pclancy3/yi/                   owner 的 Cr-Sb2Te3、WSe2 及集群运行配方
```

R2 清单给出的 Scratch16 一级目录体量排序如下：

| 一级路径 | 逻辑字节 | 文件数 | 当前组织含义/下一步 |
|---|---:|---:|---|
| `cross_element_generalization_seeds_20261004` | 594,104,723,780 | 2,023 | R2 捕获时是源目录；现为指向 archive 对应目录的兼容 symlink，元数据与迁移回执相符 |
| `cross_element_generalization_final_20261004` | 297,052,346,839 | 1,013 | R2 捕获时是源目录；现为指向 archive 对应目录的兼容 symlink，元数据与迁移回执相符 |
| `dualx_al_20261129` | 109,739,957,720 | 17,281 | 暂留原地；ws6 缺失，工作区级 scheduler/path-use 尚未闭环 |
| `MigrationBench_data_archive` | 87,979,248,490 | 10,019 | MB 大型数据、模型、运行、快照与回执的规范归档候选根 |
| `intercalation_switch_audit_20261130` | 79,891,919,058 | 1,768 | 新 QE/NEB 试验；WFC 使用/恢复状态待验证 |
| `FLARE` | 42,847,277,741 | 4,399 | `/data` 长期 FLARE 项目；保留训练/评估和源材料边界 |
| `revision1_migrationbench_runs` | 24,990,085,914 | 8,597 | R1 运行载荷历史根；删除目标已完成，需保留回执和确认残余用途 |
| `X-FORCE_data_archive` | 20,466,039,251 | 10,579 | DUAL-X 数据与数据库规范归档候选根 |
| `intercalation_r0r1_20261130` | 14,272,981,914 | 996 | 与 switch audit 分开保留，直到 campaign/输入/作业链核实 |

**对账注记：** R2 是 09:53–10:18Z 的顺序扫描，迁移回执时间为 10:34:02Z，因此 R2 将迁移前的目录记为普通目录是预期结果。回执记录同文件系统目录 rename 并在旧路径创建相对兼容链接；之后只读检查确认两条链接均解析到所列 archive 目标，目标文件数/逻辑字节分别为 2,023 / 594,104,723,780 和 1,013 / 297,052,346,839，遍历错误为 0。两路径现状映射为 2/2；旧路径的 R2 字节不能再加计为额外副本。此项不需要清理决定，保留兼容链接即可。回执未包含逐文件内容 hash，故本核对不声称对每个 payload 做了新哈希。

## 3. 两个规范主仓库及证据工作流

R56 的代码/查询目录与大文件归档目录职责分开：

```text
Scratch16
├── MigrationBench/                唯一 MB Git 主仓库；论文、代码、schema/query、紧凑审计包
├── MigrationBench_data_archive/   MB 受控大文件根；模型/轨迹/QE/DB snapshots/receipt
├── X-FORCE/                       唯一 DUAL-X Git 主仓库；实验逻辑、状态、对 MB 的引用
└── X-FORCE_data_archive/          DUAL-X 载荷根；大型模型、轨迹、源数据库
```

| 仓库 | 当前 GitHub `main` | Git tree | 本次实时核验 |
|---|---|---|---|
| MigrationBench | `d70b3bc44297091519aaeb07dd1be04a36748fb2` | `5e2910f9e63961d8dd6b89ac565e0f784ebbc082` | GitHub API `repos/yicao-elina/MigrationBench/commits/main`，PR #94 与 #95 已并入 |
| X-FORCE / DUAL-X | `9ba1e14f156fc244165676d5717cfb3d39c385b7` | `cfa091628a8985b4c97a81eca5eef5fe88975829` | GitHub API `repos/yicao-elina/X-FORCE/commits/main`，PR #33 已并入 |

以上是 GitHub live refs/tree；Scratch16 checkout 的当前状态须另用同步回执核实。R2 对目录层级做盘点，不构成 Git checkout clean/branch/ref 的证明。

MB 的 Revision 1 SQL 层目前是有版本和哈希的 source-native snapshots + 只读 federation，而不是单一已归并数据库。中心 provenance catalog 仍为 2026-11-24 快照，manifest sidecar 等增量库独立存放；SQLite 连接数限制下，部分证据留在 auxiliary snapshots。Figure 5 checkpoint 冲突 PR #93 已合入；24 个空 SHA 仍保留，sidecar 说明 12 组 fixed-path hash 与同标签/seed 的其他任务 checkpoint 不一致。PR #94 新增的 `analysis/foundation_matpes_md_status_sql_r1_20261201/` 已纳入 `AUXILIARY_SQL_SNAPSHOTS.json`：1 ns MD 达到 1,000,000 step、两条 Slurm job 为 `COMPLETED`，但科学状态仍是 `NOT_ACCEPTED_EVIDENCE_INCOMPLETE`。sidecar 保留缺失的 continuation metrics、R1 chain audit 漏掉最后一段且将缺失 force 错当零等问题；不得据此宣称 Dxy/transport 已接受。它是 federation attachment cap 外的独立只读 SQLite，不是新 central catalog。不能按标签回填 SHA 或提升科学状态。

跨项目链接也应按身份复用而非数据搬运来理解：Task3 R01 ↔ DUAL-X 当前 SQL bridge 只证明 10/19 个模型的 checkpoint SHA 完全相同，并返回 90 条 MB Task3 结果；这不是 DUAL-X 运行结果。DUAL-X 的 414 个设计单元是 23 模型 × 18 任务的设计表，目前 80 个 run rows，不等于完整完成矩阵。

## 4. 已完成的整理与清理

以下事项有日期化回执或版本化证据；列出的字节数是逻辑文件长度，不代表 quota 回收：

| 已完成 | 记录结果 | 证据边界 |
|---|---|---|
| R1 识别的 WFC 与 mixing restart 清理 | 3,817 WFC + 481 mixing 文件 = 4,298 文件，记录逻辑长度 1,036,297,176,856 字节 | 按此前明确授权的目标集执行；之后可访问个人目录扫描未见非空 WFC/mixing；不外推到未授权目录 |
| 陈旧数据库上传 partial 清理 | 删除 `provenance_catalog_20261124.sqlite.transfer2.partial`，逻辑长度 1,966,440,448 字节 | 有回执；分配字节和 quota 变化未测得。兄弟 partial 曾缺失但无匹配删除回执，不归因本轮 |
| 临时 inventory 和构建产物 | 中断清单产物与临时 Git build 有日期化清理记录 | 不作为研究数据清理或科学结果 |
| cross-element 目录组织 | 已登记移入 archive 的完成项，并保留兼容路径的记录 | 与 R2 一级目录余量之间仍需路径级 reconcile（见上文）；没有在本报告删除副本 |
| MigrationBench / X-FORCE 主线 | 各有 Scratch16 唯一 main checkout，PR 以小包增量合入 | 分支/树和完整 fsck 需以最新 sync receipt 为证；不以拷贝文件冒充 Git 同步 |

本次 R56 工作只创建和推送报告分支，不对 Rockfish 原始数据、模型、轨迹、数据库或其他 checkout 作更改。

## 5. 保留/hold 项与理由

| 项目 | 当前观察 | 处理状态与下一步 |
|---|---|---|
| 2,997 个 MACE 中间 checkpoint，约 889.5 GB | 训练目录原有 keep-all 策略 | **显式保留**；除非用户改变保留策略，不做删除 |
| 8 个 intercalation WFC，约 38.87 GB | R2 查到路径存在；其作业/后续用途未以当前 owner-only queue + file-use 闭环 | **HOLD**；先查当前 job、打开文件/重启依赖及归档哈希 |
| 三条 grouped-A2 轨迹，约 1.78 GB | archive 有精确哈希副本 | **HOLD**；需要源路径仍未使用证明和源路径删除回执 |
| `dualx_al_20261129/`，约 109.74 GB | ws1–ws8 workspace snapshot 中 ws6 缺失；旧 cancellation 仅是历史状态 | **HOLD**；逐 workspace 对运行输入/输出、current queue、manifest 后才能迁移或删 |
| 历史 provenance catalog snapshots，约 72.56 GB | 审计链依赖历史快照 | **保留**；需要完整备份、保留周期与回滚规则，不做粗粒度清理 |
| 桌面旧 MigrationBench clone，约 17.17 GB / 12,739 个展开路径 | dirty 且与 canonical history 不具备可直接合并的共同基础 | **保留原地**；仅按路径/hash/claim 选择迁移，完成后再讨论空间回收 |
| MigrationBench Git 历史格式诊断 | connectivity 检查通过，保留历史 dangling objects | 不重写历史、不 prune 旧对象；先核对 unreachable object 的内容和可达引用 |

这些 hold 不要求用户立即决策。对 checkpoint keep-all 与历史快照保留政策按现有明确策略执行；其余项目可先完成只读使用/重复/路径映射，再集中呈报真正改变保留策略的选择。

## 6. 科研溯源、SQL 与 SOTA infra 的完成顺序

建议按对论文主张和模型共享复用的依赖关系排序，不按目录大小排序：

1. **先冻结论文来源和 claim inventory。** 逐项确认提交稿、SI、Overleaf/GitHub 文件版本；对每一主图/SI 图、表格数值行和文字 claim 指定唯一 source revision。旧版本、候选稿和 live Overleaf tip 未核实项保持分开。
2. **补成可测量的模型×任务矩阵。** 统一 `model_checkpoint`、`task_protocol`、`design_cell`、`evaluation_attempt`、`metric_observation`、`publication_cell_link` 粒度。每个测量结果至少连 exact model hash、输入/结构、protocol/version、attempt/job、原始输出/日志 hash、处理脚本版本、失败或接受状态；planned/missing/diagnostic/failure 不填成完成值。R4 coverage 和 MB15 status 不是完整矩阵。
3. **先闭合 Revision 1 当前稿件关键的结果路径。** Figure 5 的 120 行切片、Table S5 QE NEB、Figure 4/R05、Task3 R01 171 行是不同粒度/协议，分别连到原始 attempt、image/input/output、处理表和 manuscript numeric cell；固定路径、IDPP 自松弛、MIC 自松弛与 QE/DFT 参考不应混成同一 barrier 概念。SCF/力残差、缺失 force/energy、部分 trace 均保留原状态。
4. **建立 DUAL-X 可复用模型矩阵接口。** 用精确 checkpoint SHA 作为候选身份桥，加上 task/protocol/input/attempt 和 artifact hash 来裁定可复用单元；只把满足同一任务定义与输入的已测结果做成引用，不把 414 个计划单元或 hash 命中说成已完成模型表现。为未匹配模型保留显式 unmapped 状态。
5. **把诊断信号与主动学习决策做成可审计事件链。** 定义 `diagnostic_event → acquisition_decision → selected_structure/reference_label → retraining_dataset/checkpoint → matched held-out evaluation`；存保留/拒绝/无行动的原因、时间和 protocol。现有七行 failure-mode review 是导航总结，不是训练标签或增益验证。
6. **再统一数据库/归档自动化。** 将 manifest/hash 校验、数据库 `quick_check`/FK 检查、只读查询、来源快照、容量与保留策略作为版本化流程；central catalog、sidecars、federated views 保留各自 source-native IDs，在制定迁移/备份/回滚方案后再考虑 catalog 正规化。逻辑字节不能当作 quota 回收验证。
7. **最后发布可复现 release。** 冻结 Git commit、Overleaf revision、输入/model/figure/table hashes、确定性 rebuild 命令、软件环境、视觉检查和科学验收 gate；PR/CI 通过只是工程检查，不替代结果科学验收。

截至 R56 更新，矩阵仍缺大量 attempt/result 映射，Figure5 有 24 个 checkpoint SHA 缺口，source-native claim-to-run links 多为 manifest scope 或 NOT_LINKED，active-learning 缺少从诊断到下一轮 matched gain 的闭环。因此 R56 记录的是更易理解的目录秩序与证据导航，不声称现有数据已满足完整 SOTA 数据库或全文 E2E 追溯。

## 7. 待持续更新的对象

- Rockfish metadata inventory 继续限定在上述三个 owner 根；重新盘点时记录开始/结束时间、遍历错误、扫描器与输出 SHA，勿把顺序扫描写成原子快照。
- 大文件清理账本要区分路径/owner、大小、inode/hash、科学项目/体系、创建与作业结束/最后包装时间、当前作业/重启依赖、删除收据、逻辑字节、分配字节和 quota delta。
- 任何归档移动先验证源/目标 hash 和 manifest，再记录兼容指针、Git PR 与 Rockfish receipt；先完成映射和恢复证据，再讨论源副本清理。
- 本报告反映 2026-12-01 R2 inventory；初稿撰写于 `df66235` 基线，PR #96 基线核验的 GitHub 主线为 MigrationBench `d70b3bc` / tree `5e2910f9`、X-FORCE `9ba1e14f` / tree `cfa09162`。之后的主线提交应继续更新本报告或加 addendum。
