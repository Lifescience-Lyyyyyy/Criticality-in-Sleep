# DG 与 CA3 共同放电、时滞与衰减的复算

[研究报告](REPORT_zh.md) · [预定方案](protocol.md) · [上轮输入与模型](../depth_gain/README.md) · [单元筛查](../spatial_length/README.md) · [原增益模型](../slow_gain/README.md)

## 样本和重现顺序

沿用 [DANDI 000003](https://dandiarchive.org/dandiset/000003/0.261122.2143) 的 7 只小鼠、原作者分期、[配对时段](../paired_regions/README.md)和 clean 单元。YutaMouse55 的首选场缺门区通道，整场不纳入。每场的 DG、CA3 使用相同时段。20 个日期的 NREM、REM 各有 505 个 20 秒块，另有这些日期的 4,583 个预留 NREM 块，其他 18 个日期有 3,651 个 NREM 块。这 18 场来自其中的 5 只动物。本轮不要求有相邻前置块。

1. 先运行上轮 [checks.py](../depth_gain/checks.py)。在新 Colab CPU 目录中按 [inputs.json](results/inputs.json) 核对 SHA-256，将表内文件及本目录的计算脚本按原文件名平铺，使用 Python 3.13.18、NumPy 2.4.6、pandas 2.2.3、SciPy 1.16.3、h5py 3.14.0、remfile 0.1.16。按顺序执行 [preparelag.py](preparelag.py)、[spectra.py](spectra.py)、[joint.py](joint.py)。核对 DANDI 版本及发布方摘要，重算所用脉冲计数和门区波形的摘要。[verified.json](results/verified.json) 记录提取内容，未下载整份 NWB 做散列。原始序列、中间频谱数组只在远程临时目录使用。
2. 在 [forecast.csv](results/forecast.csv) 中，clean、gain 来自空间筛查，fixed、vary、shift 来自深度研究，5 秒处继承原增益预测。先复现全部 348 组原增益模型的相关系数，检验新矩的正定性和合成信号恢复。用 [Actions 工作流](../../.github/workflows/dynamics-atlas.yml) 对 [lag.json](results/lag.json) 做固定版 MATLAB R2024b 拟合。40 ms 步长，β = 2，AR 阶数 5、10。用 [audit.py](../method_extension/audit.py) 的 verified 核对提交、工件摘要、工具版本、收敛和系数。再核对来自 [triad](../three_model/results/triad_fits.csv) 的 8 组双阶锚点，绝对误差须小于 10⁻⁵。[运行回执](results/lag_receipt.json) · [有效拟合](results/lag_fits.csv)
3. 将审计后的 lag_fits.csv 放回 Colab，运行 [assess.py](assess.py) 和 [fine.py](fine.py)。最后在同一环境运行 [bias.py](bias.py) 做功率诊断。结果表存放于 results。仓库内执行 `python research/lag_decay/checks.py` 核查摘要、训练分组、旧基线、拟合与分数，`python research/lag_decay/figure.py` 重绘图。

## 共同放电和时间关系

计数步长 40 ms，块长 T = 500 点。每单元块内去均值，傅里叶幅值除以 T。U 表示单元自谱均值，C 表示所有不同单元有序对互谱实部的均值，均先按块平均，再除以 U − C 对应的零时滞方差。计算 0.20–0.50 Hz 双边和时，取第 4 至 10 个正频点之和乘二。匹配规模 m 取同场两区 clean 单元数的较小值。抽取 m 个不同单元时，平均放电的期望谱为 [U + (m−1)C]/m。群体功率中的共同项占比为 (m−1)C/[U + (m−1)C]，可受负协方差影响。严格筛查只比较 C。跨杆版本只计不同杆上的单元对，有效日期取两区交集。[逐场功率](results/power.csv) · [配对汇总](results/paired_power.csv)

两区时间关系用全部筛后单元的平均序列。计算同频段内 conj(DG) × CA3，按两区频带能量几何平均归一化，乘 exp(2πifτ) 后求和取实部。正 τ 表示 CA3 较晚。主网格 ±1 秒、间隔 200 ms。半段一致率指两个时段的峰相差至多一步的日期比例，先鼠内平均。错位对照将 CA3 在同场同态块序列中循环移半程。另比较门区负对数绝对或相对慢波功率与两区放电。1,250 Hz 信号用三阶 Butterworth 双向滤波，0.5–4 Hz 和 0.5–30 Hz，每 200 ms 取均方。与放电均删两端各 2 秒、去均值、乘 Hann 窗再补零至 20 秒。[逐场时滞](results/timing.csv) · [逐鼠](results/timing_animals.csv) · [汇总](results/timing_summary.csv)

看到相关峰的不对称后，增加 10 ms 网格插值，使用相同七个频点并逐点复核原网格。对每只留出鼠，在其他六鼠的平均曲线上选峰，报告测试鼠在该点与零时滞的相关之差。插值只用于描述，不提高采样分辨率，不修改模型。±400 ms 不对称量和功率差的 P 值来自枚举鼠级双侧符号翻转，未校正，仅作描述。[插值逐鼠](results/fine_animals.csv) · [汇总](results/fine_summary.csv)

## 两区模型

对每个状态分别留整只动物。慢分量从其余六只的预留 NREM 或配对 REM 学习，训练和测试均先鼠内日期等权再鼠间等权。基线沿用先前用其他动物首选场估计的单元自身、快速群体和节律项。这里沿用其参数，筛查只用于新谱与预测目标。比较 amplitude（两区固定 2 秒、无时移）、decay（两区分别选衰减、无时移）、lag（同时选两区衰减和有符号时移）。衰减网格为 0.4、0.8、1.2、2、3.2、5 秒。

记 r = exp(−0.04/τ_DG)，s = exp(−0.04/τ_CA3)，L 为时移的 40 ms 格数。两区慢自协方差分别为 D r^|k|、C s^|k|，本节 C 指 CA3 慢方差。跨区慢协方差为

```
j = k − L
K(k) = X sqrt[(1 − r²)(1 − s²)] / (1 − rs) × { s^j if j ≥ 0, r^(−j) otherwise }
D, C ≥ 0,  0 ≤ X ≤ sqrt(DC)
```

这是两条指数滤波序列共享部分随机驱动时的协方差。X 到达上界只说明本模型的最优解用尽允许的相关性。两区自谱不含 L。只移动一条序列，不可能直接改变单区 d₂。联合拟合时 L 可改变最优 D、C 和衰减。

用 (T−|k|)/T² 加权协方差后做离散傅里叶变换，得到矩形块的期望谱。目标为两区不同单元对谱和跨区复互谱，损失权重 1、1、2。0.05–0.15 和 0.20–0.50 Hz 分配同样总权重。每一组时间参数先非负最小二乘，违反上界时在秩一边界用 0.1° 步长搜索幅值比，解析求总幅度。模型对快速共同项只设区内贡献。谱误差先将残差乘 1,000，再按频点、日期和动物平均平方后开方。[参数](results/parameters.csv) · [谱预测](results/spectral_rmse.csv) · [逐鼠误差平方](results/spectral_animals.csv)

## 临界距离和频带删除

用[原投影](../three_model/model.py)按 20、5、2 秒分窗中心化，块内循环平均各滞后，按零阶矩归一化，对非零阶乘 1 − 1/(500 × 块数)。仅替换旧慢协方差。预测使用目标的单元数量和块数，不用留出动物的场电位或放电幅值校准。对照 vary 则沿用上轮需要目标场电位的模型。mean_train 是其余六鼠配对实测距离的均值，按状态、脑区、阶数和窗口匹配。

删除诊断用实测群体谱的逆变换生成循环协方差，full 保留完整谱，remove 仅把目标频带的群体谱换成 U/m，保留所有单元自谱。两者都先对窗起点平均再估计 d₂。只比较配对数据的 5→2 秒变化。它们与固定起点的实测距离有偏差，不能把差值当作解释百分比。[删除诊断](results/deletion.csv)

[距离](results/distances.csv)以 bits/s 计。20→2 秒效应 total 为 d₂(2 s) − d₂(20 s)，等于 early（20→5 秒）加 late（5→2 秒）。G 是 NREM 下 DG 减 CA3，I 是 CA3 的 REM 减 NREM。先在同场作差，再平均每鼠的有符号差，最后求预测的鼠间平均绝对误差。单个距离的误差先取绝对值再平均。[逐场](results/endpoints.csv) · [逐鼠](results/animals.csv) · [对比误差](results/errors.csv) · [绝对距离误差](results/absolute.csv)

## 分项诊断与版本

[模型核](results/kernel_timing.csv)记录 X/√(DC) 和模型预测的频带峰。观察预测结果后，另用 [bias.py](bias.py) 对比实测和模型预测的目标频带双边功率。shared 为同区不同单元的平均互谱实部，private 为单元自谱减该互谱，cospectrum 为 DG、CA3 的同相功率。后者用两区的零时滞自减异单元方差的几何平均归一化，和按频带能量归一化的时间相关系数分开。private 是依据统计量命名，不能据此把所有剩余量解释为细胞固有机制。bias = 预测减观测。所有诊断保持拟合参数不变。[逐鼠](results/bias_animals.csv) · [汇总](results/bias.csv)

[锁定方案 6e37102](https://github.com/Lifescience-Lyyyyyy/Criticality-in-Sleep/commit/6e37102) · [冻结预测 f885bda](https://github.com/Lifescience-Lyyyyyy/Criticality-in-Sleep/commit/f885bda) · [MATLAB 云端运行](https://github.com/Lifescience-Lyyyyyy/Criticality-in-Sleep/actions/runs/51825386815)
