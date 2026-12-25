# 睡眠深度与慢波响应的复算

[研究报告](REPORT_zh.md) · [锁定方案](protocol.md) · [上轮空间质控](../spatial_length/README.md) · [原增益模型](../slow_gain/README.md)

## 数据和对照

使用 [DANDI 000003](https://dandiarchive.org/dandiset/000003/0.261122.2143) 原有的 7 只小鼠。数据来源、分期、去光刺激窗口和分区沿用[配对数据](../paired_regions/README.md)。使用上轮在同一批单元上固定的[筛查表](../spatial_length/results/units.csv)。主分析使用 clean，另用 strict 和剔除门区参照杆上的单元做敏感性检查。YutaMouse55 首选场缺少标注的门区通道，整场排除，保留其余日期。[时段与摘要](results/blocks.json) · [前置窗口覆盖](results/coverage.csv)

| 样本 | 用途 | 场次 | 动物 | 总块数 | 有合格前置块 |
|---|---|---:|---:|---:|---:|
| reserve NREM | 原日期预留段，估计响应 | 20 | 7 | 4,583 | 4,451 |
| paired NREM | 配对窗口外推 | 20 | 7 | 505 | 466 |
| paired REM | 状态独立估参及留鼠外推 | 20 | 7 | 505 | 378 |
| other NREM | 其他日期检验 | 18 | 5 | 3,651 | 3,520 |

所有块长 20 秒。前置块与自身目标块严格相邻、无重叠、同分期，通过相同的状态边界和光刺激排除。前置块可以属于另一个目标块。间隔窗口与分群不是独立动物。读取必要的 NWB 字段，核对发布方 SHA-256、版本、原计数摘要和预留时段的门区波形摘要，另记录配对时段及前置波形摘要。没有重新散列整份 NWB。

## 计算增益

在 1,250 Hz 门区场电位上分四个 5 秒窗做 Hann 周期图。令 R 为 0.5–4 Hz 功率占 0.5–30 Hz 的比例。X = −10(R − 本块均值)，1 单位表示相对功率下降 10 个百分点。D 为前一块四个 R 的平均，按同场同态所有可用前置测量做标准化。D 在 NREM 用作局部睡眠深度代理，REM 中只表示相对慢波功率高低。D 和 X 来自同一通道的不同时间。分期采用原作者标签，不用发放率划分深度。

将每个区域的 5 秒群体平均放电率减去本块均值，记为 Y。逐场拟合 Y = (g + bD)X。D = −1 或 +1 时，增益为 g − b 和 g + b，故二者差为 2b。按鼠内日期等权后再按动物等权。脑区差只用同场的两区系数相减。在原日期预留段对 DG、CA3 和 DG 减 CA3 的 b 做双侧精确符号翻转，三个检验用 Holm 校正。其余检验为描述性。敏感性分析用前置块的平均对数绝对功率替代 D，或额外控制当前 R 二次项的块内变化。shift 在可用目标块的时间序列内把 D 循环移动一半的位置。[逐场](results/slopes.csv) · [逐鼠](results/mouse_slopes.csv) · [汇总](results/modulation.csv)

留一鼠预测每次用其余六只的最小二乘正规方程，先在场内按可用观测数归一，再平均同鼠日期，最后平均动物。固定斜率模型仅用 X，变增益模型加入 DX。时间错配模型在训练和预测时都使用错配的 D。放电率预测不使用目标鼠的放电标定。R² = 1 − 残差平方和 / 观测平方和，零预测表示 20 秒基线。R² 可为负。按 D 排序，等分高低两组，奇数时丢掉中间块。除比较 X 的均方，还计算异单元乘积均值，即从群体总率平方中减去各单元平方和，除以有序不同单元对数，所有率均已块内居中。比较高低差与预测率平方的高低差。模型仅预测参照可解释的部分。[训练权重](results/coeff.csv) · [逐场](results/rates.csv) · [逐鼠](results/rates_animals.csv) · [汇总](results/rates_summary.csv)

## 从放电预测到临界距离

以[原不同增益模型](../slow_gain/results/weights.csv)留鼠预测的单元私有项除以匹配单元数，加共有项，得到基础协方差。原参数训练早于空间筛查，测试时使用筛后单元数。该基线不使用目标场电位。新模型使用目标场电位，属于给定场电位的条件预测。输入没有目标鼠放电响应，但保留原来的样本量、时段和单元筛选信息。留出的是整只动物的全部放电，过去发现效应使用过同一批动物。

在训练时，另将 Y 除以 40 ms 放电率的平均自协方差减异单元协方差在零滞后之差的平方根，拟合归一化系数。把得到的四个预测值各重复 125 个箱。没有合格前置段时所有模型使用固定斜率。令 M 为这条预测波形扣除给定窗口均值后，在 20 秒块内循环配对得到的前 11 个矩，含零滞后。目标协方差等于旧模型同窗口投影加目标场 M 减该模型在训练集上的 M 均值。减项避免将旧模型中已包含的平均慢波共同方差再加一次。这项设计检验逐场偏差，不能用来重新估计所有动物共有的平均偏移。该机制假定同区单元有相同的预测变化。

在 5 秒窗口 M 精确为零，直接沿用旧模型的距离。在 2 秒窗口内有部分 5 秒边界穿过，因此按真实窗口投影。旧预测与历史输入逐个核对。用新的零滞后归一化其余各阶，再乘以 1 − 1/(500n)，n 为实际块数。验证 Toeplitz 矩阵正定。[映射](results/design.csv)中 clean 与 gain 引用上轮编号，fixed、vary、shift 除 5 秒窗口外均使用本轮编号。[零滞后修正](results/adjustments.csv) · [拟合输入](results/depth.json)

对每场每脑区每状态，先算 d₂(2 秒) − d₂(20 秒)，再作 NREM 时 DG 减 CA3 或 CA3 中 REM 减 NREM。分段时分别用 5 减 20 和 2 减 5。nrem_only 为 NREM 使用变增益，REM 维持固定斜率。按鼠内平均对比量后计算鼠间平均绝对误差。单个距离误差先取绝对值再按鼠内条件和场次平均。loo_min 与 loo_max 为逐只删除后相对固定斜率的误差变化范围。[逐场距离](results/distances.csv) · [逐场对比](results/endpoints.csv) · [逐鼠对比](results/animals.csv) · [误差](results/errors.csv) · [单项误差](results/absolute.csv)

## 事后时序诊断

在放电率结果出现后补充，未修改距离预测。对同一批可用 NREM 块，比较前一整块与当前块前 10 秒对当前块后 10 秒的代表性。使用最后两个 5 秒窗口的放电率差和慢波功率差，重复交互项拟合。近背景在场次内标准化，功率与响应取自不重叠的时段。[逐场](results/timing.csv) · [逐鼠](results/timing_animals.csv)

另在各场的预留段内无放回抽取与短配对记录等量的可用块，复用预留段的 D 标准化。两区使用相同抽样索引。由 751 和资产 UUID 前八位确定随机种子，重复 2,000 次，计算逐鼠平均后再取组均值。[重抽样结果](results/subsampling.csv)的 2.5% 和 97.5% 分位描述在这些预留记录上缩短取样的波动范围。未保留短样本原有的睡眠周期位置和邻近相关，不能作为独立动物置信区间。

## 复算顺序

起点 1e93b0a，锁定方案 e64b20f，冻结预测 2295083。Colab CPU 使用 Python 3.13.18、NumPy 2.4.6、SciPy 1.16.3、pandas 2.2.3、h5py 3.14.0、remfile 0.1.16。BLAS 单线程。操作次序如下。

1. 在仓库根目录运行 `python research/spatial_length/checks.py` 和 `python research/slow_reference/checks.py`，核验 [inputs.json](results/inputs.json) 列出的文件摘要。将这些文件和本目录的 recover.py、measure.py、forecast.py、score.py、timing.py 平铺到空白 Colab 目录。
2. 依次运行 `python recover.py`、`python measure.py`、`python forecast.py`。每一步先核验覆盖、合成信号或预测回放。重算 348 条基线曲线与历史输入完全一致。只将聚合统计与拟合输入放入 results。
3. [MATLAB R2024b 作业](https://github.com/Lifescience-Lyyyyyy/Criticality-in-Sleep/actions/runs/51822703355) 通过标签 `matlab-dynamics-atlas-native-pair-depth-2295083` 调用[固定入口](../criticality_dynamics_atlas/fit_native_d2.m)。β = 2，Yule–Walker 五阶与十阶。下载原始 dynamics-atlas-fits 为仓库根目录下的 matlab.zip，核对[回执](results/depth_receipt.json)。新的运行更换作业号、提交、产物编号和摘要。运行以下命令，检查输入、版本、根、创新方差、系数与求解器状态。由矩不能唯一恢复残差时间序列。

```bash
PYTHONPATH=research/method_extension python -c "from pathlib import Path as P; from audit import verified; verified('depth',P('matlab.zip'),P('research/depth_gain/results'))"
```

4. 核验 8 个审计输入的两阶结果与已归档的 [triad_fits.csv](../three_model/results/triad_fits.csv) 绝对误差小于 10⁻⁵。上传 [depth_fits.csv](results/depth_fits.csv) 到 Colab 运行 `python score.py` 和 `python timing.py`。取回汇总表后，在仓库运行 `python research/depth_gain/checks.py`、`python research/depth_gain/figure.py`。笔记本、日志、原始求解记录与分阶段摘要另存项目私有 Drive。

为检查短记录中调节项反向的问题，在评分后运行 `python matched.py`。对每场 NREM，在有前置段的候选中用线性指派最小化起点绝对时间差总和，每块最多用一次。第二次从候选剔除与任一短记录块起点差小于 40 秒的块，因而跨组既不复用目标也不复用背景。两种比较共用原始 D 的场内标准化。各场取时间差中位数，先平均同鼠日期再平均小鼠。另计算删除第一与最后一个可用块，以及删除单个交互项权重最大的块后的结果。权重比例由每块 X 的平方和乘以 D 偏离加权均值的平方并归一计算。[匹配表](results/matched.csv) · [按鼠](results/matched_animals.csv)。这些探索均在主预测冻结后进行。
