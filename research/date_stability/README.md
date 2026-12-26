# 同一只鼠的窗口效应能否跨日期预测？

[结果与图](REPORT_zh.md) · [拟合前方案](protocol.md) · [上轮 DG 增益](../gain_heterogeneity/REPORT_zh.md) · [数据源与 SHA-256](results/inputs.json)

## 复算顺序

1. 在仓库执行 `python research/gain_heterogeneity/checks.py`。按 inputs.json 逐一校验，将文件用原文件名放到 Colab CPU 同一工作目录，将旧 verified.json 改名为 old_verified.json。版本为 Python 3.13.18、NumPy 2.4.6、SciPy 1.16.3、pandas 2.2.3、h5py 3.14.0、remfile 0.1.16。原始数据来自 [DANDI 000003](https://dandiarchive.org/dandiset/000003/0.261122.2143)，版本及源文件摘要见[保留片段清单](../slow_gain/results/reserved.json)。
2. 在该目录运行 [preparelag.py](../lag_decay/preparelag.py)，通过 `cmp verified.json old_verified.json` 后运行 [sample.py](sample.py)。只保留窗口表和聚合自相关。单元掩码、采样时刻及原分期沿用上轮。使用大小为 m 的无放回单元子集的期望协方差，即单元自协方差除以 m，加不同单元平均互协方差乘以 1−1/m。每个 20 秒块内按 20、5 或 2 秒分段去均值，在块内循环算滞后，先合并协方差再归一化，乘以 1−1/总箱数。
3. 核对 348 条历史输入，复用其[原始拟合](../spatial_length/results/space_fits.csv)。新曲线按箱数与十阶自相关去重，并附 8 条历史锚点。用项目[工作流](../../.github/workflows/dynamics-atlas.yml)的 `matlab-dynamics-atlas-native-pair-dates-*` 标签提交 [repeat.json](results/repeat.json)，沿用 Sooter 代码与 MATLAB R2024b，不把原始记录送入 Actions。用[审计程序](../method_extension/audit.py)的 `verified("repeat", artifact_path, results_path)` 校验工件、版本、系数、样本时长和有效标记，与[锚点原值](../three_model/results/triad_fits.csv)比较。详见[本次回执](results/repeat_receipt.json)。
4. 传回已核验的 repeat_fits.csv 到同一 Colab 目录，运行 [evaluate.py](evaluate.py)。将小表复制到 results 后，在仓库运行 `python research/date_stability/checks.py` 复核日期隔离、斜率、权重和误差，运行 `python research/date_stability/figure.py` 作图。完整笔记本、压缩包和校验清单在项目私有 Drive 的 run_logs/date_stability。

## 如何读结果表

- [windows](results/windows.csv) 每行对应一条曲线，id 的 s 前缀指历史输入，r 指本轮输入。[effects](results/effects.csv) 汇总到每组的三个窗口，late 为 2 秒减 5 秒，total 为 2 秒减 20 秒。full 表示保留的全部 NREM 块，paired 表示时长匹配的独立片段。regular 取两区可用单元数较小值，five 统一为 5，equal 在各窗口使用同一组 20 秒方差倒数权重。这里的 power 是去均值后 40 毫秒群体计数的零滞后协方差。
- [replicates](results/replicates.csv) 的 EA、EB、LA、LB 依次是前段或后段交替分出的 A、B。S 和 D 的定义见方案。[stability](results/stability.csv) 的 full 由整段协方差拟合，four 由四次短样本的距离差取平均。sampling、epoch 和 date_residual 仅在 four 中定义，均为方差单位。[changes](results/changes.csv) 的 alignment 为对侧子集变化的归一化内积，不减去总体均值。
- [predicted](results/predicted.csv) 给出每个测试日期的真实值 y、首日校准值和四种预测。baseline、half、full、learned 表示分别使用 0、0.5、1、训练集估计的迁移系数。early_B 和 late_pair 是仅用首场记录的诊断。brief 是与 REM 时长匹配的 NREM。2 分钟取 EA 前 6 块，10 分钟取前 30 块，三个时长嵌套。
- [scores](results/scores.csv) 的 gain 是基准 MAE 减当前 MAE，正数表示改善。wins 按鼠计，min_drop 和 max_drop 仅从汇总中逐一去掉一只鼠，训练保持不变。tail 为全部指派中改善至少和真实配对一样大的比例，包含原指派。该比例只用于判断匹配的特殊程度。所有推断的独立单位均为动物。

## 看到主结果后追加的对照

在 evaluate.py 通过核验后，在同一 Colab 目录执行 [follow.py](follow.py)。它只读取已有聚合表。paired_stability 和 paired_transfer 中，reserve 指同一批配对记录的保留 NREM，NREM 和 REM 指等时长的原配对片段。前者按日期估计重复性，后者将最早配对日用作校准，baseline 和 learned 都是该鼠后来各日期的平均绝对误差。paired_minutes 仅表示配对片段的分钟数。drift 用另六只鼠、过原点的线性回归预测另一组片段的 W 前后变化，yy 和 mse 是零预测和回归的均方误差。influence 针对主分析逐对删除动物，每次重新计算重复性和训练折。
