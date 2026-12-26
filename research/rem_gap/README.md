# REM 高阶临界距离与脑区差异

[研究报告](REPORT_zh.md) · [拟合前方案](protocol.md) · [前一轮](../rem_history/README.md) · [输入校验码](results/inputs.json)

## 复算顺序

1. 在仓库执行 `python research/rem_history/checks.py`。核对 inputs.json 中的文件后，按 basename 放入同一 Colab CPU 工作目录。两项重命名分别是 rem_substates/results/distances.csv 改为 phase_distances.csv、rem_history/results/design.csv 改为 previous.csv。先放好源文件再运行分析。本轮 weights.csv、predictions.csv、components.csv 和 errors.csv 与早期归档有同名表，恢复会话时应先铺开源文件，再用本轮已校验的输出覆盖对应表。云端使用 Python 3.13.18、NumPy 2.4.6、SciPy 1.16.3、pandas 2.2.3、h5py 3.14.0、remfile 0.1.16。
2. 先运行 [dates.py](dates.py)，核验晚段 19 个动物日期的重复性和首日预报。沿用 [fields.py](../rem_substates/fields.py) 读取 [DANDI 000003](https://dandiarchive.org/dandiset/000003/0.261122.2143)。检查 recovered.csv 与 rem_history/results/recovered.csv 字节一致。运行 [pairfit.py](pairfit.py)。合成参数恢复、前一轮的 160 条自相关复算、正定性和慢频段交叉功率检验均通过后，提交 [gap.json](results/gap.json)。
3. 用以 matlab-dynamics-atlas-native-pair-remgap- 开头的标签运行[现有工作流](../../.github/workflows/dynamics-atlas.yml)。使用固定 MATLAB R2024b 和上游 f26c782，无求解器改动。只传汇总协方差。按记录长度、阶数和所需的自相关去重，对应关系见 [mapping.csv](results/mapping.csv)。5 和 10、12 和 15 各用一对阶数。取上一轮 memory.json 的前 8 对作为全阶数锚点。
4. 用 [audit.py](../method_extension/audit.py) 的 `verified("gap", artifact_path, results_path)` 核验工件，并要求 16 个锚点与上一轮相差小于 10⁻⁵。把通过核验的 gap_fits.csv 传回原 Colab 工作目录。运行 [scoregap.py](scoregap.py) 及探索性 [reference.py](reference.py)、[sequence.py](sequence.py)。在仓库执行 `python research/rem_gap/checks.py`、`python research/rem_gap/figure.py`。运行记录和求解诊断在项目私有 Drive 的 run_logs/rem_gap 下。

## 统计与分段

每场 REM 时间排序，奇数个 20 秒块时将多的一块留给前段。θ 相位回归在每段内独立交叉拟合，分箱 40 毫秒。early 与 test 分别指前后段，pooled 以块数合并两段协方差后重新求距离。每种去均值长度内保留原块的循环滞后。先算各场临界距离，再合并同一动物日期的重复记录。

W = d₂(2 秒) − d₂(5 秒)。以 CA3 的 W 减 DG 的 W 得到差值。重复性主目标先在每个动物日期内平均十、十二、十五阶差值。动物内方差 Vw 取逐鼠日期样本方差的均值。动物间分量 Vb 为动物均值的样本方差减去各鼠日期方差除以该鼠日期数后的均值。报告 Vb/(Vb+Vw)，保留负估计。按动物穷举首日标签的全部 5,040 种置换，tail 为首日预测误差小于等于真实配对误差的比例。重复性表的 low、high 是逐只删鼠范围。halves 表的 covariance 为每只动物内前后段的跨日期样本协方差再取动物平均，disagreement 为前后段均方差的一半，包含漂移。

## 双区模型

前段用上一轮的等规模群体期望自协方差。交叉项取两区全部合格单元平均信号的交叉谱实部再逆变换，以两区等规模零滞后方差的几何平均归一化。0.05–0.50 Hz 归一化交叉功率直接求和，以一侧记录循环错开半段块数作对照。交叉功率和全频归一化的交叉协方差含义不同。

20 秒条件下，每个基向量的零滞后值为 1。各区保留独立的白噪声、60 毫秒指数项和阻尼 θ 余弦。三种慢指数时间常数为 0.32、1.2、4 秒。共同项每个时间常数的权重为 h，在 CA3、DG 和交叉项分别贡献 rh、h/r 和 h。用两区 0–50 阶自协方差和 11–50 阶对称交叉协方差做非负最小二乘，交叉项平方误差权重为 2。较短的交叉滞后未入模，以降低快速活动和残留振荡的影响。评估时各区再用模型预测的零滞后归一化。

| 模型 | 共同慢成分 | 相对增益 r | 额外慢成分 |
|---|---|---|---|
| equal | 有 | 1 | 无 |
| gain | 有 | 2 的 −1 至 1 次方，每 1/8 档 | 无 |
| residual | 有 | 1 | 每区各三项 |
| joint | 有 | 固定为 gain 的最优值 | 每区各三项 |
| slow | 不联合拟合 | 不适用 | 沿用上一轮两区分别拟合 |

r 是归一化信号的相对载荷，normalized_ratio 还考虑拟合后的归一化。weights 中 profile_low 和 profile_high 表示允许两区额外慢项后，残差范数在最优值 1% 以内的网格两端。这不是置信区间。共同和区域剩余权重只在上述假设内有定义。

## 评分与独立参照

same 用当天前段参数预测后段。future 沿用每只鼠第一天前段的模型输出，直接预测以后各天后段。mean 是其他六只动物在相应目标日期集合中的实测均值，用于比较。early 直接使用前段的实测距离。预测误差先在各阶取绝对值，再平均十、十二、十五阶，区别于对跨阶均值做重复性分析。distance 等权平均两个窗口和两区。gap 是两区 W 差值的绝对误差。日内先合并记录，再按日期和动物依次等权。contrasts 的 gain 为参考模型误差减去候选误差。逐只排除只改变评分权重，保留原始预测值。模型比较和附加检验为探索性。

事后使用门区场电位 5–12 Hz 的 Hilbert 振幅，平均到 40 毫秒，取每块中间 18 秒的第 1–9 个正频率，拼接实部与虚部。用前段过原点回归，后段比较相对零预测的误差降幅和错配对照。每区按电极杆、按单元数尽量均分。另在前段为每组拟合振幅、另一脑区活动或两者，比较后段残差的余弦相似度。振幅来自同一海马记录，另一脑区也有测量误差。该检验不能识别解剖连接方向。sequence.csv 对高阶差值按首日、后续日、后续减首日及全日期分开，先在动物内平均并检查逐只排除后的范围。

matched.csv 将分杆比较限制在两区同时合格的记录。balanced.csv 以种子 501220 在每场的四个单元组中各抽取同样数量，按最小组确定数量，各组内无放回。每场重复 32 次，对侧预测变量也按这次选出的单元重新计算。若任一残差范数小于 10⁻¹² 则两区同时跳过该次，保存每场有效次数。先在场内平均，再按原日期及动物权重汇总。
