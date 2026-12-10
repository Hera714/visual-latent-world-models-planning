# 面向通用规划的视觉隐空间世界模型研究

**简体中文** | [English](README.en.md)

视觉隐空间世界模型能够在多大程度上支持目标条件规划？当规划器无法完成目标时，问题发生在哪里？本项目以 Push-T 为研究任务，串联**世界模型训练与适配、多步预测评估、规划失败诊断**，发布紧凑、可复现的代码与证据。

DINO-WM 和 LeWM 是主要研究模型，JEPA-WMs 提供官方 checkpoint 参考。核心诊断在同一批 **80 个固定候选池**上进行：**42/80** 个池存在成功候选，而模型评分只在 **13/80** 个池中选中成功候选。这揭示了发布候选池中的覆盖不足与成功候选漏选，并支持同时检查预测误差与目标度量对齐。

仓库包含项目适配器、训练与评估封装、模块化搜索与目标函数、缓存测量及 CPU 分析。上游架构归原作者所有。项目标题描述研究方向；现有证据尚未证明通用规划能力或新的最优方法。

![真实 Push-T 固定候选池：初态、执行中间观测、最终观测与目标](docs/assets/pusht_val003_fixed_bank.png)

上图为 **DINO-WM 自训练 cov100 last checkpoint**（10,000 次更新）的历史 `W8_primary / val_003 / id` 案例。前三列是已保存的模拟器真实执行观测（t=0/5/25），末列是目标图像，均非模型预测 RGB。模型首选（上排，候选 42）失败；物理 Oracle（中排，候选 63）与已知参考动作（下排）成功。该图按最大物理 regret 挑选，用于说明漏选，不代表发生频率或可部署方法改进；未补造缺失中间帧。见[案例来源与哈希](docs/assets/pusht_val003_provenance.json)及[对应实验记录](data/ranking_metrics.json)。

## 主要技术工作

### A. 世界模型训练与适配（World Model Training and Adaptation）

- 将 DINO-WM、LeWM 适配到项目工作流，并为官方 JEPA-WMs checkpoint 增加参考评估记录接口。
- DINO 与 LeWM **各完成 10,000 次 optimizer update**。DINO 冻结 DINOv2 encoder，micro-batch 为 8、梯度累积为 4（有效 batch 32），不使用 decoder。LeWM 从头联合学习 encoder/predictor，使用预测损失加 **0.09 SIGReg**。
- 保留历史配置、损失曲线、checkpoint 身份与协议记录。JEPA 未自训；10,000-update 训练不等同于完成官方 100 epochs 复现。

### B. 多步预测评估（Multi-step Prediction Evaluation）

- 基于 DINO 与 LeWM 缓存，在 history length 3 下评估 **H = 1、3、5、10、20** 个模型步，覆盖 **30 个相关窗口 / 10 个代理来源组**。
- 比较自由 rollout 与对应真实时刻、真实历史条件下的一步预测。每个模型内部的自由 rollout 误差随 horizon 增长；不同架构的原生 latent MSE 尺度不支持横向排名。
- 检查物理 Probe，以及预测误差与候选排序结果的关联。Probe 未通过验证集和内部测试集验收，因此可靠的物理 rollout ADE/FDE 仍为 N/A。

### C. 规划失败诊断（Planning Failure Diagnosis）

- 分析 **80 个池 × 32 个候选 = 2,560 个相关候选**，对应 ID 与布局平移条件下的 **40 个配对代理来源组**。
- 从紧凑原始归档重算终态物理成功、代价、选中索引、候选覆盖及 Oracle 诊断。
- 保留 **248 条 Stage C episode 记录**，以及 CEM、MPPI、梯度搜索和目标函数组件的 CPU 合成测试。这些组件可供审查与测试，尚不构成经验证的规划性能改进。

## 核心诊断：同一候选池中的覆盖与选择

| 诊断项 | 成功池数 | 测量含义 |
|---|---:|---|
| **Candidate Coverage（候选覆盖）** | **42/80** | 32 个保留候选中至少一个满足终态物理成功条件 |
| **Model Top-1（模型首选）** | **13/80** | 根据模型预测代价选中的候选，其实际物理成功情况 |
| **Real Latent Oracle Top-1** | **32/80** | 使用真实未来观测的编码及 latent 目标度量进行选择 |
| **Physical Oracle Top-1** | **42/80** | 使用真实终态物理结果进行选择；本例中等于候选覆盖 |

![固定候选池诊断：Model Top-1 13/80，Real Latent Oracle 32/80，Physical Oracle 42/80](figures/04_oracle_ranking.png)

**A. 候选覆盖。** **38/80** 个池的保留候选全部失败。仅对这些相同候选重新排序，无法获得成功轨迹。

**B. 候选选择。** 在存在成功候选的 42 个池中，模型漏选 **29/42** 个。这是可观察的选择失败，可能涉及预测误差、目标度量对齐及其交互；不能把全部漏选归因于单一目标函数错误。

**C. Oracle 的解释边界。** 将预测未来替换为真实未来的编码后，Top-1 达到 32/80；使用物理结果排序后达到 42/80。这些比较用于诊断固定池内的预测差距与 latent 到物理目标度量的差距，不是严格因果分解。两个 Oracle 都依赖特权未来真值，不能部署为规划器，也不代表方法改进。

这些是历史固定候选池的选择结果，不是 80 次纯模型闭环 episode。候选生成包含模拟器均值检查与成功提前停止；每池保留的 32 个候选是后验样本，不是完整的逐轮 CEM 日志。候选及配对候选池之间存在依赖，代理组尚未完全核实为原始 demonstration 谱系。误差线沿用归档的来源分层 bootstrap 区间。详见[结果与局限](docs/results_and_limitations.md)。

## CPU 离线复现

**无需 GPU、模型权重或模拟器，即可复现已发布分析。** 建议 Python 3.10+。在仓库根目录安装 CPU 依赖后执行：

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

此流程只使用发布缓存，不调用已学习模型或模拟器。置信区间沿用归档结果，不独立重新采样。历史 GPU 训练与评估还需要外部代码、数据集、checkpoint 和兼容的模型环境；CPU 路径不重现全部历史实验。详见[复现说明与可选 CPU 合成测试](docs/reproduction.md)。

## 历史规划结果：不同适配协议

| 模型 | 官方 checkpoint | 自训 checkpoint | 历史评估范围 |
|---|---:|---:|---|
| DINO-WM | 87/100 | 76/100 | 适配任务；`custom_bounded_mpc`，最多 3 轮 MPC |
| LeWM | 17/20 | 1/20 | 公共任务 smoke 评估；原生 CEM 封装 |
| JEPA-WMs | 15/20 | N/A | 官方 checkpoint；保留图像 decoder 的原生规划封装 |

这些结果记录不同的适配工作流，**不构成公平的三模型排行榜**。观测、历史长度、执行与终止规则、decoder 使用和计算预算均有差异。DINO 使用 RGB 与 agent proprioception，LeWM 使用 RGB。W4 checkpoint、W6 自训 checkpoint 与后续 DINO cov100 checkpoint 的身份不同。统一 ID/OOD 分数及可比延迟仍为 N/A。详见[实验协议](docs/experiment_protocol.md)与[方法说明](docs/methodology.md)。

## 其他发现与局限

- Stage C 包含 120 条单模块筛选、16 条组合、64 条开发集及 48 条新 seed 留出评估记录。Original、smoothness、progress 在新 seed 任务上均为 **0/16**。开发集表现未转化为经验证的规划成功率提升；留出结果现已查看。
- 物理 Probe 未通过验证集与内部测试集验收。其解码误差不是物理动力学预测误差，其预测也不能作为未来真值。
- Action RMS 与物理代价的回顾性关联较弱（**Spearman ≈ 0.07656**），失败识别接近随机（**AUROC ≈ 0.52068**，仅在 42 个混合标签池 / 33 个有效代理组上定义）。未建立可部署的风险感知规划器。
- 正式多类型闭环 OOD 评估、共享协议下的公平三模型比较、受控 episode 覆盖率训练，以及独立确认的规划改进，仍未执行或未获验证。仅凭布局平移候选池分析，不能证明 OOD 规划泛化。

## 仓库导航

当前入口按模型与功能组织；旧路径、迁移哈希及历史证据边界见[路径迁移说明](docs/path_migration.md)。历史协议中的 W4/W6/Stage C 标识保留。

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

上游来源：[DINO-WM](https://github.com/gaoyuezhou/dino_wm)、[LeWM](https://github.com/lucas-maes/le-wm)、[JEPA-WMs](https://github.com/facebookresearch/jepa-wms)。审计版本与使用方式见[上游来源](docs/upstream_sources.md)。

DINO-WM 与 LeWM 上游代码使用 MIT。JEPA-WMs 使用 CC BY-NC 4.0，并包含额外第三方声明。`planning_search/original_*_source.py` 中的两份 DINO 参考摘录保留 MIT 归属。仓库未内置上游完整代码仓库、模型权重及全量数据集。

本混合来源发布**不适用整仓库 MIT 许可**。原创项目增补与生成分析暂以保留全部权利的方式供审查，等待明确许可决定；上游衍生材料继续遵循其上游条款。见 [LICENSE](LICENSE) 与[第三方声明](THIRD_PARTY_NOTICES.md)。数据集和 checkpoint 的访问与许可需单独处理。
