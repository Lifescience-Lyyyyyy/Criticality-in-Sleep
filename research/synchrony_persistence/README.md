# Spatial synchrony and temporal persistence

[中文研究报告](REPORT_zh.md) · [分阶段方案](protocol.md) · [上轮独立 OFF 检验](../off_memory/REPORT_zh.md)

## 用提交的结果重建表图

在仓库根目录使用 Python 3.12、NumPy、SciPy、Matplotlib、h5py 和 remfile。以下命令只使用已有数值输出。先运行三个批次的汇总，再画图。

```bash
A=research/synchrony_persistence
python "$A/checks.py"
python "$A/analyse_st.py" factor
python "$A/analyse_st.py" transfer
python "$A/analyse_st.py" recovery
python "$A/figures.py"
python "$A/shape_checks.py"
```

若有原始 Actions 压缩包，可以在上述三条 analyse_st 命令末尾追加相应 zip 的路径，例如 `python "$A/analyse_st.py" factor /path/to/factor.zip`。这会先对照收据，检查运行号、提交、输入和产物 SHA-256、工具箱、MATLAB、滤波系数及求解状态，再重建 CSV。重新压缩后的文件摘要会变。新运行需另存自己的收据。

| 阶段 | 输入 | GitHub Actions | 输入提交 | 收据 |
|---|---|---|---|---|
| factor | [288 条](results/factor.json) | [51753672256](https://github.com/Lifescience-Lyyyyyy/Criticality-in-Sleep/actions/runs/51753672256) | `157d1ba` | [JSON](results/factor_receipt.json) |
| transfer | [432 条](results/transfer.json) | [51754824483](https://github.com/Lifescience-Lyyyyyy/Criticality-in-Sleep/actions/runs/51754824483) | `910024e` | [JSON](results/transfer_receipt.json) |
| recovery | [198 条](results/recovery.json) | [51755859074](https://github.com/Lifescience-Lyyyyyy/Criticality-in-Sleep/actions/runs/51755859074) | `aaa53ce` | [JSON](results/recovery_receipt.json) |

[MATLAB 入口](../criticality_dynamics_atlas/fit_native_d2.m) 使用原始目标函数和优化器，先做时序入口与相关向量入口的等价性检查。β=2，40 ms，Yule–Walker AR(5/10)。[工作流](../../.github/workflows/dynamics-atlas.yml) 由 `matlab-dynamics-atlas-native-<阶段名>-<后缀>` 格式的新标签触发。每个批次分开核验。transfer 生成前两个模型的表，recovery 在此基础上重新生成包含全部四个模型的预测表。

## 从头生成输入

本轮使用 Colab CPU，Python 3.13.18、NumPy 2.4.6、SciPy 1.16.3、h5py、remfile 0.1.16。每个阶段在平铺的 Colab 工作目录中执行。原始数据只进入计算临时区。私有日志存有输入代码、执行笔记本、数值诊断与未经重新打包的 MATLAB 产物。

1. 复制本目录的 `factor.py`、[prepare.py](../method_extension/prepare.py)、[metrics.py](../criticality_dynamics_atlas/metrics.py)。运行 `python factor.py`。将 factor.json 保存到 results。16 个解析组、16 个恒 Fano 解析组、256 个模拟组。通过科学核验后再运行第二阶段。
2. 沿用 prepare.py 和 metrics.py，加入 `transfer.py`、[colab_extract.py](../criticality_dynamics_atlas/colab_extract.py) 及[图谱归档](../criticality_dynamics_atlas/results/)的两个 `*-unit-windows-receipt.json.gz`。复制 [off_memory](../off_memory/) 的 verify.py、events.py、extend.py、results/states.json 和 results/off.json。再放入 [mouse-preparation.json](../../manifests/mouse-preparation.json) 与 [V1 计数存档](../neuron_rnn_criticality/results/) 的 v1_counts.json.gz、v1check_counts.json.gz。
3. 先运行 `python verify.py`，再运行 `python transfer.py`，保存 transfer.json。核验的 V1 源文件摘要与[前轮记录](../off_memory/results/v1_sources.json)相同。对于 PoSub 和 CA1，仅取已指定 NWB 单元及时间窗，51 个单元矩阵必须匹配前轮摘要。90 个原始输入的 10 个相关系数全部逐一复算。此步不读取任何实测 d₂ 作为优化目标。
4. 第三批为事后检验。把 `recovery.py`、prepare.py、metrics.py、off.json 和第二批的 transfer.json 放在同一目录，在 Colab 运行 `python recovery.py` 生成 recovery.json。训练只读 Fano 和前四个滞后，无需再次读取单元数据。
5. 每批只有在 MATLAB 完成预测之后，分析才读取[原始 d₂](../off_memory/results/off_fits.csv)进行评分。内部交叉验证没有使用外部新队列。

## 输出索引

- [grid](results/grid.csv) 和 [effects](results/effects.csv) 给出每格理论值、平均估计与种子配对差。grid 的 negative 仅由通用汇总函数生成，原始距离非负。effects 中的 negative 表示该操纵降低距离的种子数。
- [alignment](results/alignment.csv) 和 [alignment_summary](results/alignment_summary.csv) 分开列出原始、共同移位、独立移位的期望矩估计，delta 为独立减共同，boundary 为共同减原始。share 是移位去掉的群体方差比例。cross200 与 rest200 分别为移除部分和保留部分按自身零延迟值归一后的 200 ms 协方差，gap200 为前者减后者。
- [predictions](results/predictions.csv) 中 loo 为同区留一单位，external 为整区留出。shape 在 single 中为毫秒，在另三种模型中为慢成分权重。feedback 的 h 和 b 保存在 recovery.json。state_mean 直接使用训练集同一状态的距离均值，blind 使用训练集三个状态的平均值。它们是比较基线。重复列出的整区预测共享一个区域预测值。
- [scores](results/scores.csv)、[contrasts](results/contrasts.csv)、[swaps](results/swaps.csv) 分别给出绝对误差、状态差与最初两个模型的参数交换分解。same_sign 是各动物或会话中预测差与实测差同号的个数。组均方向需用 obs 与 pred 另行比较。rho200_mae 对每个区域三种状态的组均偏差取绝对值并平均。[shape_checks](results/shape_checks.csv) 是事后的解析限制检验，三个检验的正值均指向违反相应的形状限制。
- [第一批拟合](results/factor_fits.csv)、[第二批](results/transfer_fits.csv)和[第三批](results/recovery_fits.csv)均以 id 和 order 联合定位。bins 为 0 表示解析或模型输入，残差诊断只对有时间序列的模拟行定义。
