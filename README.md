# 面向通用规划的视觉隐空间世界模型研究

**简体中文** | [English](README.en.md)

视觉隐空间世界模型能够在多大程度上支持目标条件规划（Goal-Conditioned Planning）？当规划器未能完成目标时，瓶颈究竟出在动力学预测误差，还是隐空间目标打分与采样覆盖？本项目以 **Push-T** 视觉推物操作为研究平台，串联**世界模型训练与适配、多步自由推演评估、规划失败归因诊断**，发布紧凑、可哈希追溯的代码与离线分析管线。

项目以 **DINO-WM** 与 **LeWM** 为核心研究对象，并引入 **JEPA-WMs** 官方预训练权重作为参照。在 **80 个固定离线候选池**（共 2,560 条候选动作序列）上的诊断结果表明：**42 / 80** 个候选池中确实包含物理成功解，而模型仅在 **13 / 80** 个池中将其排至 Top-1；通过引入特权级 Oracle 对比，进一步将规划退化量化拆解为“候选采样覆盖不足（38/80）”与“隐空间打分漏选（29/42）”两类核心瓶颈。

仓库包含项目适配器、训练与评估封装、模块化搜索与目标函数、缓存测量及 CPU 分析。上游架构归原作者所有。项目标题描述研究方向；现有证据尚未证明通用规划能力或新的最优方法。

![真实 Push-T 固定候选池：初态、执行中间观测、最终观测与目标](docs/assets/pusht_val003_fixed_bank.png)

上图展示了 DINO-WM 自训练模型（`cov100 last checkpoint`，10,000 次优化更新）在 `W8_primary / val_003 / id` 任务上的典型轨迹对比（前三列为模拟器真实执行观测 $t=0/5/25$，末列为目标图像）：模型首选动作（上排，候选 42）未能将 T 型块推入目标位姿，而同一候选池中的物理 Oracle 动作（中排，候选 63）与已知参考动作（下排）均成功完成任务。案例溯源见[案例来源与哈希](docs/assets/pusht_val003_provenance.json)及[排序指标记录](data/ranking_metrics.json)。

## 主要技术工作

### A. 世界模型训练与统一适配（World Model Training & Adaptation）

- 构建统一模型适配器与评测接口，支持 **DINO-WM** 与 **LeWM** 的端到端训练及规划评估，并集成 **JEPA-WMs** 官方 checkpoint 作为基准参照。
- 完成 DINO-WM 与 LeWM 各 **10,000 次优化器更新**的独立训练：DINO-WM 冻结 DINOv2 视觉编码器（`micro-batch 8`、梯度累积 `4`，等效 Batch Size `32`，无解码器）；LeWM 采用预测损失联合 `0.09 SIGReg` 正则项从零端到端训练编码器与预测器。
- 完整归档训练配置、损失曲线、checkpoint 版本身份与评测协议记录。

### B. 多步预测评估（Multi-step Prediction Evaluation）

- 基于 DINO-WM 与 LeWM 推理缓存，在历史窗口长度 3 的设置下系统评估 **H = 1、3、5、10、20** 步的预测表现，覆盖 **30 个评估窗口 / 10 个代理来源组**。
- 对比闭环自回归自由推演（Free Rollout）与对应时刻真实历史条件下的单步预测（Teacher-forced），量化模型内部误差随预测时域（Horizon）的增长规律（由于不同架构的隐空间维度与归一化尺度不同，误差分析聚焦于单模型内部随步长的退化趋势）。
- 构建隐状态物理探针（Physical Probe），通过验证集与内部测试集准入检验界定隐表征物理状态解码的边界。

### C. 规划失败归因诊断（Planning Failure Diagnosis）

- 针对分布内（ID）与布局平移条件下的 **80 个池 × 32 个候选 = 2,560 条动作序列**（40 个配对代理来源组），从原始归档重算终态物理成功率、任务代价、模型选中索引及特权级 Oracle 诊断指标。
- 保留 **248 条 Stage C 回合评测记录**，实现模块化的 CEM、MPPI、基于梯度的动作搜索（Gradient-based Shooting）与多目标代价函数组件，并配套完整的 CPU 合成单元测试。

## 核心诊断：同一候选池中的覆盖与选择

| 诊断项 | 成功池数 | 测量含义 |
|---|---:|---|
| **Candidate Coverage（候选覆盖）** | **42/80** | 32 个保留候选中至少一个满足终态物理成功条件 |
| **Model Top-1（模型首选）** | **13/80** | 根据模型预测代价选中的候选，其实际物理成功情况 |
| **Real Latent Oracle Top-1** | **32/80** | 使用真实未来观测的编码及 latent 目标度量进行选择 |
| **Physical Oracle Top-1** | **42/80** | 使用真实终态物理结果进行选择；本例中等于候选覆盖 |

![固定候选池诊断：Model Top-1 13/80，Real Latent Oracle 32/80，Physical Oracle 42/80](figures/04_oracle_ranking.png)

1. **候选采样覆盖瓶颈（38 / 80 池）**：有 38 个候选池保留的 32 条后验候选序列均未达到终态成功阈值，表明仅对固定池重新排序无法突破初始采样分布的覆盖上限。
2. **隐空间打分排序瓶颈（29 / 42 池）**：在存在成功候选的 42 个池中，模型 Top-1 漏选了 29 个；将预测隐状态替换为真实未来观测编码后，命中率从 `13/80` 提升至 `32/80`（量化揭示了多步预测误差的影响），而 `32/80` 与 `42/80` 之间的剩余差距则指向隐空间特征距离与物理几何目标之间存在度量失配。

详细统计分层、候选池生成机制与来源分层 bootstrap 置信区间见[结果与局限](docs/results_and_limitations.md)。

## CPU 离线复现

**无需 GPU、模型权重或物理仿真器，即可完整复现已发布的分析结果与诊断图表。** 推荐 Python 3.10+ 环境，在仓库根目录安装依赖后执行：

```bash
python -m pip install -r requirements.txt
python scripts/rebuild_tables.py
python scripts/analyze_fixed_banks.py
python scripts/plot_figures.py
python scripts/validate_release.py
```

| 命令 | 输出或验证 |
|---|---|
| `rebuild_tables.py` | 从冻结 JSON 重建 31 份 CSV 视图和四张 Markdown 主表 |
| `analyze_fixed_banks.py` | 从原始状态校验成功与代价；核对 13/32/42、38 个覆盖失败、29 个选择漏选及来源等权 RMS 统计 |
| `plot_figures.py` | 重建七组图，每组包含 PNG 和 SVG |
| `validate_release.py` | 校验数据与视图一致性、来源哈希、本地 Markdown 链接、Python 语法、文件大小与禁止文件类型；刷新验证报告和清单 |

CPU 复现流程边界与可选的规划器合成测试见[复现指南](docs/reproduction.md)。

## 历史规划结果：独立协议记录

下表记录了三类模型在对应历史适配协议下的任务完成表现（由于观测模态、历史长度、解码器使用与 MPC 重规划预算不同，各行作为独立协议基准参考）：

| 模型 | 官方权重 | 自训权重 | 历史评估协议与范围 |
|---|---:|---:|---|
| **DINO-WM** | **87 / 100** | **76 / 100** | 观测含 RGB + 本体感知（proprioception）；`custom_bounded_mpc`，最多 3 轮 MPC 重规划 |
| **LeWM** | **17 / 20** | **1 / 20** | 纯 RGB 视觉输入；公共任务冒烟测试，原生 CEM 封装 |
| **JEPA-WMs** | **15 / 20** | N/A | 官方预训练权重；保留图像 decoder 的原生规划封装 |

详细协议参数与模型配置差异见[实验协议](docs/experiment_protocol.md)与[方法说明](docs/methodology.md)。

## 延伸发现与实验边界

- **目标函数消融（Stage C）：** 在 248 条 Stage C 评测记录（含 120 条单模块筛选、16 条组合、64 条开发集及 48 条新种子留出评估）中，对比了原始目标、动作平滑正则与进度奖励，三者在 16 个新种子留出任务上的成功率均为 `0/16`，表明无额外物理监督的启发式目标微调难以跨随机种子泛化。
- **物理探针与风险过滤边界：** 隐状态物理探针未通过验证集与内部测试集准入检验；动作均方根（Action RMS）与物理代价的回溯相关性较弱（Spearman ≈ 0.07656，失败识别 AUROC ≈ 0.52068，基于 42 个混合标签池 / 33 个有效代理组统计），表明单纯依赖隐空间统计量尚不足以构建可靠的在线风险过滤。
- **后续方向：** 在统一观测与等算力协议下建立跨架构横向基准，并引入几何感知的隐空间目标度量以缩小 `32/80` 至 `42/80` 的排序差距。

## 仓库导航

代码目录已按模型与功能模块化重构（旧路径映射、迁移哈希及历史证据边界见[路径迁移说明](docs/path_migration.md)）：

| 路径 | 职责 |
|---|---|
| `experiments/dino_wm_planning/` | 历史 DINO 适配与有界 MPC 评估封装 |
| `experiments/lewm_planning/` | LeWM 适配、原生 CEM 与公共任务评估封装 |
| `experiments/jepa_wms_reference/` | 官方 JEPA checkpoint 参考评估接口 |
| `experiments/latent_rollout/` | 冻结窗口准备、原生特征提取及多步预测 / Probe 诊断 |
| `planning_search/` | 模块化搜索与目标函数、冻结探索网格及合成组件测试 |
| `src/adapters/`、`src/eval/` | 项目模型适配器与 episode 执行接口 |
| `reproduction_prepare/` | 依赖外部环境的历史 GPU 训练与导出入口 |
| `scripts/` | 支持的 CPU 表格、原始候选池、绘图与发布验证流程 |
| `configs/` | 脱敏历史训练 / 规划配置与协议摘要 |
| `data/` | 紧凑测量、原始候选池、manifest 与训练曲线 |
| `tables/`、`figures/` | 四张主表、九类附录与七组 PNG/SVG 图 |
| `reports/` | 来源与输出哈希、验证回执及版本化基线证据 |
| `docs/` | 方法、协议、复现、结果与局限及上游归属 |

未打包完整 Stage C GPU 编排流程。MPPI、梯度搜索与稳健重排序属于探索组件，尚无经验证的等计算量成功率优势。

## 归属与许可

- **上游开源项目：** [DINO-WM](https://github.com/gaoyuezhou/dino_wm)（MIT）、[LeWM](https://github.com/lucas-maes/le-wm)（MIT）、[JEPA-WMs](https://github.com/facebookresearch/jepa-wms)（CC BY-NC 4.0 及附加第三方声明）。仓库未内置上游完整代码库、模型权重或全量数据集；`planning_search/original_*_source.py` 中的两份 DINO 参考摘录保留完整 MIT 归属，审计版本与使用方式见[上游来源](docs/upstream_sources.md)。
- **本仓库许可：** 鉴于本混合来源发布包含原创分析与上游适配代码，原创增补与分析报告暂以保留全部权利的方式供审阅参考，上游衍生材料继续遵循其上游开源条款，详见 [LICENSE](LICENSE) 与[第三方声明](THIRD_PARTY_NOTICES.md)。外部数据集与预训练权重的访问及许可需单独处理。
