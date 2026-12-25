# 较快的共同波动和剩余时间结构

[中文研究报告](REPORT_zh.md) · [预定问题和判据](protocol.md) · [追加诊断](exploratory.md) · [上轮慢时滞模型](../lag_decay/README.md)

## 输入与重放

在 [DANDI 000003](https://dandiarchive.org/dandiset/000003/0.261122.2143) 上沿用上轮的原作者分期、光刺激排除、[单元筛查](../spatial_length/results/units.csv)、[日期和时间块](../lag_decay/results/verified.json)。筛查后缺少门区参照的 YutaMouse55 首选场沿用上轮排除决定。本轮的频带统计使用脉冲序列。采样 40 ms，每段 20 秒。按 [inputs.json](results/inputs.json) 核验文件。版本和资产摘要与发布方元数据对照，重算提取数组的摘要，未重新散列整份 NWB。

1. 在仓库中执行 `python research/lag_decay/checks.py`。将 inputs.json 中的文件按 basename 平铺至干净的 Colab CPU 目录，前次 verified.json 改名为 old_verified.json。另放入本目录的 bands.py、rebalance.py、evaluate.py、rhythms.py。Python 3.13.18，NumPy 2.4.6，SciPy 1.16.3，pandas 2.2.3，h5py 3.14.0，remfile 0.1.16。运行上轮 [preparelag.py](../lag_decay/preparelag.py)，要求 `cmp verified.json old_verified.json` 通过。
2. 依次执行 [bands.py](bands.py) 和 [rebalance.py](rebalance.py)。检查 2 个状态检验和 4 个自相关偏差检验的动物数，验证合成参数、旧慢互谱、共享对照边际不变性、348 组旧输入与新矩正定性。首轮拟合曾因参数表元组按列名读取报错，改按 Series 读取后重跑，不改变模型或判据。
3. 只提交 [1,034 组去重输入和锚点](results/fast.json) 给既有 [Actions](../../.github/workflows/dynamics-atlas.yml) 的固定版 MATLAB R2024b Sooter 估计器。步长 40 ms、β = 2，阶数 5 和 10。用 [verified](../method_extension/audit.py) 核对工作流、工件摘要、版本、拟合状态和系数，并对照 [triad](../three_model/results/triad_fits.csv) 的 8 组双阶锚点，容差 10⁻⁵。[回执](results/fast_receipt.json) · [拟合](results/fast_fits.csv)
4. 审计后的 fast_fits.csv 放回 Colab。执行 [evaluate.py](evaluate.py) 和 [rhythms.py](rhythms.py)，追加诊断首次读取同一日期的配对段和预留段时索引不唯一，已将 sample 纳入唯一键后重跑。输出小表存至 results。原始序列和完整谱数组仅用于远端临时计算。在仓库中用 `python research/fast_sharing/checks.py` 复核表格，用 `python research/fast_sharing/figure.py` 重绘图。

## 波动的频率与自相关的滞后

所有单元先减去块内均值。离散傅里叶幅值除以 500。记 U 为平均自谱，C 为区内不同单元对的平均互谱实部，均除以 U − C 在零滞后的方差。跨区谱用 conj(DG) × CA3 的块均值，以两区上述方差的几何平均归一。各频带的同相功率为正频点实部之和乘二。归一化频带相关还需除以两个群体均值的频带能量几何平均。跨区群体均值使用两区各自全体合格单元。振幅预测与相关预测分别计分。

- fast 为 0.55–4 Hz，lower 为 0.55–2 Hz，upper 为 >2–4 Hz，bridge 为 0.20–0.50 Hz，rhythm 为 >4–10 Hz。块长决定了 0.05 Hz 频率间隔。shifted 在同场、同态、同样本内把 CA3 块序列循环移动半程，net = aligned − shifted。Hann 窗在去均值后施加。across 先计算各区域每根杆的群体均值，再平均两区所有不同杆组合的相关。[逐场](results/sharing.csv) · [逐鼠](results/sharing_animals.csv) · [汇总](results/sharing_summary.csv)
- 对 U − C 作逆变换得到剩余自相关。旧模型单元项按相同的整块去均值和循环配对处理，除以零滞后值。short、mid、long 分别平均第 1–2、3–10、11–50 阶。bias 是旧模型减观察值。模型过高时偏差为正。异质增益、未观测输入和不均一耦合均可留在这个差值中。[逐场](results/memory.csv) · [逐鼠](results/memory_animals.csv) · [汇总](results/memory_summary.csv)
- 先鼠内对日期等权，再对动物等权。枚举所有鼠级符号组合，双侧比较差值和的绝对值。预定 Holm 校正分别覆盖配对样本主频带的两个状态，以及 mid 的四个区域与状态组合。偏差检验以已拟合预测为条件，各折训练鼠重叠。其余检验仅作描述。

## 按动物留出的模型

固定 [原增益](../slow_gain/results/weights.csv)的快速局部衰减、单元各核与振荡参数，及[上轮](../lag_decay/results/parameters.csv)的慢衰减与时移。新参数只从其他 6 只动物的预留 NREM 或配对 REM 学习。日期内先按块平均，鼠内再按日期平均，最后对训练鼠等权。其他 18 个日期只用于 NREM 外推。估计仅用频谱，不针对距离调参。

区内不同单元对协方差由瞬时、快速指数、阻尼振荡和慢指数之和表示。快速与慢速各自拥有一对相关的随机驱动。给定区域方差 D、C，衰减因子 r、s，相对滞后 L（bin），令 j = k − L，互协方差为

```
ρ sqrt(DC) sqrt[(1−r²)(1−s²)] / (1−rs) × {s^j, j ≥ 0 或 r^(−j), j < 0}
```

两个 ρ 均限制在 [0,1]，快过程 L = 0。每个滞后乘 (500−|k|)/500² 做有限块傅里叶变换。对 250 个正频点（含 Nyquist）等权拟合，两区异单元对谱及复互谱的权重为 1、1、2。上轮使用同一批慢谱训练数据，只拟合 0.05–0.50 Hz，快速项和单元项来自更早的首选日期模型。各模型比较检验其预测，无法单独归因于参数数量。

| 表内名称 | 模型变化 |
|---|---|
| gain / lag | 原增益模型和上轮慢时移模型，直接读取已审计距离 |
| sharing | 对 lag 互谱残差作投影，只调整快速驱动的相关性，两个区域的边际协方差保持不变 |
| population | 重估两区瞬时、快速、节律及慢项的幅度和两个相关系数，保留原单元项 |
| residual | 保留 lag 的群体项，按 U − C 用非负最小二乘拟合白噪声、40 ms 指数、较慢指数、阻尼振荡的系数，令 20 秒去均值后的方差为 1 |
| combined | 同时使用 population 和 residual 的估计 |
| mean_train | 各条件分别采用其他 6 鼠配对实测距离均值 |

[各折方差与相关](results/components.csv) · [谱误差逐鼠](results/spectral_animals.csv) · [频谱汇总](results/spectral_summary.csv) · [剩余自相关](results/response_summary.csv)

频谱残差乘 1,000 后求平方，按频点、脑区（区内项）、日期和动物依次平均，再开方。cos_obs 与 cos_pred 为原尺度同相功率。距离预测采用匹配规模 m，群体均值协方差为群体项加单元项除以 m。对每个 20 秒块按 20、5 或 2 秒去均值，循环平均各阶矩并除以零阶矩，非零滞后乘 1 − 1/(500 × 块数)。窗口效应是短窗减长窗。G 表示 NREM 下 DG 减 CA3，I 表示 CA3 的 REM 减 NREM。先作同场对比，再计算鼠内有符号均值，最后报告鼠间平均绝对误差。单个距离误差则先取绝对值。单位 bits/s。[映射](results/plan.csv) · [距离](results/predictions.csv) · [逐鼠效应](results/animals.csv) · [误差](results/errors.csv) · [绝对距离](results/absolute.csv)

## 探索性节律共享

将阻尼振荡表示为复一阶过程的实部，极点 z = exp[0.04(−1/τ + 2πif)]。在上式零时移的形式下，用 DG 极点的共轭和 CA3 极点替代 r、s，创新方差使用 1−|z|²，最后取实部。只用训练集 >4–10 Hz 复互谱残差估计一个实值相关系数。验证相同极点时该核还原原振荡自谱，重放 combined 的互谱误差。保持单区预测不变。另按两区各自真实单元数计算归一化相关，使用群体项加单元项除以该区单元数的频带功率作为分母的组成项。[节律误差](results/rhythm_summary.csv) · [相关预测](results/correlation_summary.csv) · [逐鼠相关](results/correlation_animals.csv)

[方案 3edc392](https://github.com/Lifescience-Lyyyyyy/Criticality-in-Sleep/commit/3edc392) · [冻结输入 91b7074](https://github.com/Lifescience-Lyyyyyy/Criticality-in-Sleep/commit/91b7074) · [MATLAB 运行](https://github.com/Lifescience-Lyyyyyy/Criticality-in-Sleep/actions/runs/51828126655)
