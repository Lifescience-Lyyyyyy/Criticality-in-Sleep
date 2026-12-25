# 空间相关与临界距离的复算

[中文结果](REPORT_zh.md) · [事先方案及覆盖检查后的增补](protocol.md) · [上轮分杆检验](../cortical_reference/REPORT_zh.md)

## 数据与分组

DANDI [000003，0.261122.2143](https://dandiarchive.org/dandiset/000003/0.261122.2143)，见 [Senzai 与 Buzsáki](https://doi.org/10.1016/j.neuron.2016.12.011)。沿用已公布的会话和时段选择。[首选与复测](../dg_ca3_rem/results/sessions.json)、[第三场](../feedback_modes/results/extra.json)、[不重叠 NREM](../slow_gain/results/reserved.json)。全程复用 7 只小鼠。配对 21 场每态 527 个块。原日期 4,766 个预留块和其他日期 3,651 个块只含 NREM。四组检验与旧分析一样从有门区参照的 38 场中取分杆后每组至少 2 个单元的记录，未用门区信号估计空间长度。

- [来源与摘要](results/manifest.json) 核对档案版本、发布方资产 SHA-256、实际使用的计数数组和前次拟合输入。分段读取 NWB，没有独立下载并散列整份原始文件。首选和复测另核对非环形匹配滞后，第三场和后加场核对已冻结的数组摘要。
- [单元表](results/units.csv) 保存电极杆号、模板是否可用及两套筛选结果。[筛查表](results/screening.csv) 按场、区域、杆距统计全部单元对，[候选边](results/candidates.csv) 仅列进入任一筛查的单元对。coincident 是放电重合，similar 是同杆模板相似，zero 是原注释。zero_table 为否时没有额外作者配对可用。hits 与 tested 对应筛查子集或复核过的完整较小放电列。原始筛查明细在私有归档。计数以场次内的单元记录为准。
- 同杆模板用相同顺序的 8 个触点，每触点 32 个样点。每单元取序列中部最多 96 个脉冲，排除全零波形和绝对值大于 20,000 的波形，最少 20 个，逐样点取中位数。每触点去时间均值后计算余弦。只按杆号差乘 200 µm 计横向偏移。杆内有多个接触点，零杆距不等于细胞重合。时间筛查使用整个记录，包括配对分析之外的时段。阈值、并列处理见方案。
- [按距离相关](results/correlations.csv) 分别对各单元的 5 秒率去所属块均值。gap 取每个窗的起、末 2 秒，各自减去四个位置的均值，计算双向平均相关。任一列方差为零的配对不纳入该项。先在各距离类别内按有效对数加权，再做[场内差](results/gradients.csv)，最后按鼠等权得到[汇总](results/spatial_summary.csv)。[四组检验](results/tetrads.csv) 重放先前 29 场，使用两套分杆分组及保持所选单元不变的重排。因子相乘时取不同的时间三分段。筛查前后比较限定在三套筛查共同合格的场次。[逐鼠](results/tetrad_animals.csv) · [分杆效应](results/split_effects.csv)

## 从空间结构到距离预测

只在训练鼠首选场估参。先在每场用平均单元自协方差 $U$ 减平均异单元协方差 $C$ 在零滞后的差作归一化分母。每个区域和状态从六只训练鼠的平均曲线重估[反馈模型](../feedback_modes/dynamics.py)中的时间尺度，拟合时间形状时不指定跨区慢方差。异单元曲线基函数为白噪声、拟合反馈时间常数的指数、2 秒指数和阻尼余弦。单位自项另含 40 ms 指数和拟合的私有时间常数。时间参数在三个嵌套比较中相同。对 20 秒居中投影后的矩进行非负最小二乘。每场总权重相同，场内按异单元对在各距离的占比分配。每个候选距离都单列同杆项，搜索只计跨杆损失。训练损失合并两态、两区，允许各自有不同的时间曲线和振幅。该模型只给出群体二阶矩，未声称能还原每个单元组成的联合过程。

令 $f_j$ 为该场相隔 $j$ 杆的异单元对比例，$m$ 为两区较少的单元数。预测群体均值的协方差为

$$U/m+(1-1/m)\sum_j f_j C_j.$$

模型 space 使用 $C_0=H$，$C_{j\ge1}=B+A\exp[-200(j-1)/\ell]$。step 令 $A=0$，flat 再令 $H=B$。fixed 固定 400 µm。shared 保留空间模型，改用两区相同的训练几何分布。gain 沿用前次未筛单元训练的不同增益模型，测试时匹配筛后单元数。各模型在预测前构造 Toeplitz 矩阵，左右投影扣除窗口均值，再取 20 秒块的循环对角线平均。只用预测群体协方差的前 10 阶归一化滞后，乘以 $1-1/(500n)$，$n$ 为块数。

对照 few 与 apart 共同使用两区占用杆数的较小值，至少两杆。few 等概率取单元。apart 先均匀无放回取杆，再每杆均匀取一个单元。精确期望中，自项为每杆内部平均后再跨杆平均，交叉项为每对杆内部跨单元平均后再跨杆对平均。这个设计同时改变各杆权重。raw_matched 及 clean_matched 用下一档筛后的样本数重新匹配，分别与 clean 及 strict 对比。所有距离都由期望矩拟合。

[长度剖面](results/profile.csv) · [参数与支持距离](results/spatial_fit.csv) · [逐场远近预测](results/transfer.csv) · [逐鼠远近预测](results/transfer_animals.csv) · [拟合映射](results/schedule.csv) · [逐场端点](results/endpoints.csv) · [逐鼠端点](results/animals.csv) · [误差](results/mae.csv) · [单个距离误差](results/absolute.csv) · [等数量对照](results/controls.csv) · [逐鼠对照](results/controls_by_mouse.csv)

## 复算顺序

起点 2dbe0eb，方案 e104feb，检查杆覆盖后增加的诊断 784a828，冻结输入 3473040。Colab CPU 使用 Python 3.13.18、NumPy 2.4.6、pandas 2.2.3、SciPy 1.16.3、h5py 3.14.0、remfile 0.1.16。BLAS 单线程。按以下顺序逐步通过核验。

1. 在仓库根目录运行 `python research/cortical_reference/checks.py` 和 `python research/slow_gain/checks.py`。核对 [inputs.json](results/inputs.json) 中的 SHA-256，按原文件名平铺到空白 Colab 工作目录，加入本目录脚本。依次执行 `python extract.py`、`python rest.py`、`python geometry.py`、`python spatial.py`。前两步在云端生成临时计数，不上传到 Git。最后两步检查小样本穷举、240 条历史滞后和拟合输入正定性。
2. GitHub Actions [运行 51818463318](https://github.com/Lifescience-Lyyyyyy/Criticality-in-Sleep/actions/runs/51818463318) 通过标签 `matlab-dynamics-atlas-native-pair-space-3473040` 使用 [space.json](results/space.json) 与固定 [MATLAB 入口](../criticality_dynamics_atlas/fit_native_d2.m)。依照[回执](results/space_receipt.json)检查作业、输入和原始产物摘要。新运行应替换回执中的作业 ID、提交、产物 ID 和摘要。将原始 fits 压缩包放在仓库根目录。执行以下命令核对版本、总量、AR 系数、创新方差、根和退出标志。协方差输入没有唯一残差时序。

```bash
PYTHONPATH=research/method_extension python -c "from pathlib import Path as P; from audit import verified; verified('space',P('matlab.zip'),P('research/spatial_length/results'))"
```

3. 比较八个 audit 输入两阶距离与 [历史拟合](../three_model/results/triad_fits.csv)，最大绝对误差须低于 10⁻⁵。把 [space_fits.csv](results/space_fits.csv) 传回云端，运行 `python evaluate.py`。将各步的汇总表下载到 results 目录。最后运行 `python research/spatial_length/checks.py` 与 `python research/spatial_length/figure.py`。日志、笔记本及求解器完整输出存私有 Drive。

## 补充检查

在审计通过后执行 `python balanced.py`。条件是每杆至少两个非恒定 CA3 单元。同杆对先均匀取杆再取无序单元对，跨杆对先均匀取两杆再各取一单元。脚本逐场断言每个单元的边际抽中概率在两类中相同。[逐场](results/balanced.csv) · [按组](results/balanced_summary.csv)。另外，evaluate.py 的影响检查分别删除每只鼠，或删除分杆前后偏差减少最多的两只。两项均属事后检查，不影响冻结的预测。原始回放 240 项最大滞后误差为 2.22×10⁻¹⁶。6,426 次拟合全部合格，16 项历史距离复算最大误差为 5.89×10⁻¹¹ bits/s。
