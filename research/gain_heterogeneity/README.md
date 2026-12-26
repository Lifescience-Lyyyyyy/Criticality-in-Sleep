# DG 响应增益的异质性与窗口预测

[中文报告](REPORT_zh.md) · [锁定判据](protocol.md) · [上轮快速共享模型](../fast_sharing/README.md) · [时间块和校验摘要](../lag_decay/results/verified.json)

## 重放

1. 先在仓库执行 `python research/fast_sharing/checks.py`，按 [inputs.json](results/inputs.json) 检查来源并将所列文件按 basename 放入全新 Colab CPU 目录，只有 verified.json 改名为 old_verified.json。复制本目录的四个计算脚本 unitslope.py、forecast.py、scoregain.py、sensitivity.py。环境为 Python 3.13.18、NumPy 2.4.6、SciPy 1.16.3、pandas 2.2.3、h5py 3.14.0、remfile 0.1.16。
2. 分别运行上轮使用的 [preparelag.py](../lag_decay/preparelag.py)、`cmp verified.json old_verified.json`、[unitslope.py](unitslope.py)，核对样本、单元配对和六个主检验。使用原作者分期及[单元筛查](../spatial_length/results/units.csv)。读取 [DANDI 000003](https://dandiarchive.org/dandiset/000003/0.261122.2143) 部分字段，核对版本和发布方摘要，重算提取数组摘要，未重新散列整份 NWB。第一台 CPU 实例在数据处理前断线并释放，第二台完成核验。
3. 执行 [forecast.py](forecast.py)，验证合成信号和混合核、上轮模型复现、零滞后归一化、矩正定性和全部 348 组旧输入。只把 [hetero.json](results/hetero.json) 的无原始记录矩送给项目已有的 [MATLAB 工作流](../../.github/workflows/dynamics-atlas.yml)。用 [audit.verified](../method_extension/audit.py) 核查工件、工具版本、收敛和 AR 系数。复算 8 组双阶旧锚点，容差 10⁻⁵。[运行回执](results/hetero_receipt.json) · [审计后拟合](results/hetero_fits.csv)
4. 将 hetero_fits.csv 放回 Colab，运行 [scoregain.py](scoregain.py) 和 [sensitivity.py](sensitivity.py)。小表保存至 results。在仓库中运行 `python research/gain_heterogeneity/checks.py` 核对来源和各表，再运行 `python research/gain_heterogeneity/figure.py` 绘图。保留可复算的小表和单元斜率，脉冲和场电位序列仅在远端临时使用。

## 斜率与离散度

40 ms 一箱，500 箱组成 20 秒块。X 是 CA3 各单元计数的平均，Yᵢ 是 DG 第 i 个单元的计数。每个信号块内去均值。每块在所选正频点累加 X 的功率 P 及 X 与 Yᵢ 的互谱实部 Cᵢ，傅里叶幅值除以 500，功率和互谱乘二。主频带 0.55–4 Hz，次频带 0.20–0.50 Hz。时间块子集 S 上的标准化增益为

```
bᵢ(S) = [Σ_S Cᵢ / Σ_S P] × sqrt(全部块的平均 P) / σ_DG
gᵢ(S) = bᵢ(S) − 单元间均值 b(S)
H(A,B) = Σᵢ gᵢ(A)gᵢ(B)/(N−1)
```

σ_DG 是同场、同态、同样本中对去均值计数逐箱计算单元间样本方差，再求平均后开方。N 为 DG 单元数。全部块指对应样本内部，配对和预留分开计算。A、B 为按起始时刻排序后交替抽取的块，时间没有重叠，但共享标准化因子，相邻块也可能相关。H 衡量两份数据中可复现的单元差异，允许出现负估计。hz2 将 H 乘以 (σ_DG/0.04)²，单位为每个 CA3 频带标准差所对应的 Hz²。

- stable 为 H。naive 在每份数据内先求单元间方差再平均，包含抽样噪声。contiguous 把前后半段作为两份数据。half 在两半各自交替划分后估计 H 并取等权平均。change 是早减晚的两份向量的交叉乘积，random_change 为 200 次打乱块顺序后同一统计量的平均，种子 3851。
- difference 为 NREM 减 REM 的 H，profile 使用同场单元逐个作状态差后再算交叉乘积，overlap 为交叉子集跨状态的对称协方差。profile = H_NREM + H_REM − 2 × overlap。单元仅在记录内匹配。
- strict 只用严格筛查后单元。rate 在每个状态中投影掉 DG 单元平均放电率向量的线性方向，使用对应样本的全部块。shift 将 CA3 按块循环移半程。日期在鼠内等权，动物等权。对六个预定主比较做双侧精确鼠级符号翻转和 Holm 校正。其余 P 值均作描述。

[逐单元斜率](results/loadings.csv) · [逐场](results/dispersion.csv) · [汇总](results/dispersion_summary.csv) · [逐鼠对比](results/contrasts.csv) · [检验](results/tests.csv)

## 预测与对照

沿用 [上轮联合拟合](../fast_sharing/results/components.csv) 的群体项和时间常数。整只鼠留出，NREM 用其余六鼠配对日期的预留块估参，REM 用其余六鼠的配对 REM。DG 每个频带的分配量为训练 H 的鼠均值，只有用于分配时才将负值截零。训练 CA3 群体均值的频带谱在每场归一至双边和为 1，再按日期和动物等权。每个频带用其分配量乘平均谱，两带无重叠。这里用平均增益离散度与平均谱形的乘积，忽略两者逐场的协变。

U 是单元平均自谱，C 是不同单元对的平均互谱实部。对训练目标 U − C 先减分配的频谱，再用上轮四个单元核拟合剩余部分，非负最小二乘拟合全部正频点。将剩余核的整块去均值方差归一至 1 减去分配量之和，加入分配频谱的循环协方差。此构造假定额外的单元异质性表现在 U − C 中。它固定区内异单元对谱与跨区互谱，不能代表会同时改变群体均值和单元对协方差的所有增益机制。

| 模型 | 进入 U − C 的增益离散度 |
|---|---|
| combined | 上轮联合模型，未单列增益差异 |
| fastonly | 仅 0.55–4 Hz，整段估计 |
| stationary | 两个频带，整段估计 |
| halves | 两个频带，前后半段各估计一次再取均值，主模型 |
| shifted | 同 halves，先错位 CA3 块序列 |

主模型检验分段估计的异质性对平均协方差的影响，不追踪测试鼠的实时增益。用上轮的 combined 和只调群体的 population 两个基线，另列原增益模型 gain 及其他训练鼠的实测均值 mean_train。CA3 沿用 combined。用两区各自单元数检查归一化相关的分母，base 保留快速和慢速共享，osc 另保留上轮探索性节律共享。两种预测的互谱分子均固定。

[各折分配](results/weights_dg.csv) · [同步逐鼠](results/synchrony_animals.csv) · [同步汇总](results/synchrony.csv)

距离预测中 m 取同场两区单元数的较小值。群体均值的期望协方差为异单元对项加剩余项除以 m。每 20 秒块内采用 20、5、2 秒去均值窗口，循环配对后除以零阶矩，非零阶乘 1 − 1/(500 × 块数)。使用 Sooter 固定版本、MATLAB R2024b、40 ms、β = 2、AR(5) 和 AR(10)。W = 短窗 d₂ − 长窗 d₂，G 为 NREM 的 W 在 DG 减 CA3，I 为 CA3 的 W 在 REM 减 NREM。每鼠先对日期平均有符号对比，再求鼠间平均绝对误差。wins 是相对 combined 改善的动物数，omit_min 和 omit_max 为评分时逐一去掉一鼠后的误差差值范围。

[预测映射](results/forecast_dg.csv) · [距离](results/distance.csv) · [逐鼠结果](results/animals.csv) · [评分](results/errors.csv)

## 追加诊断

检查配对差异后，在其他六鼠估计共同缩放系数 k = 平均 overlap / 平均 H_NREM。使用测试鼠自身的 NREM 响应向量解释同鼠 REM 向量，残余的交叉乘积为 H_REM + k²H_NREM − 2k × overlap。仅此诊断使用目标鼠实测 NREM 响应，不用于距离预测。另以 Hz/Hz 原斜率和去均值放电率方向后的斜率重复。时间检查里逐半段去除各自平均放电率方向，另用前后半段居中向量的两个子集均值 a、b 计算 2〈a,b〉−(〈a,a〉+〈b,b〉)/2，内积按 N−1 归一。这是相对预测零偏差向量的双向误差减少量，正值表示同单元的响应差异能跨时段迁移。

[缩放检验](results/scale_animals.csv) · [时间检验](results/time_animals.csv) · [锁定方案](https://github.com/Lifescience-Lyyyyyy/Criticality-in-Sleep/commit/db362a9) · [冻结输入](https://github.com/Lifescience-Lyyyyyy/Criticality-in-Sleep/commit/0a6034e) · [MATLAB 运行](https://github.com/Lifescience-Lyyyyyy/Criticality-in-Sleep/actions/runs/51880455230)
