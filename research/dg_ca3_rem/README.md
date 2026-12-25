# DG–CA3 spectral decomposition

[中文结果](REPORT_zh.md) · [分析方案](protocol.md) · [上轮同录验证](../paired_regions/REPORT_zh.md)

## 复算

在 Colab CPU 的同一工作目录中运行。Python 3.13.18，NumPy 2.4.6，SciPy 1.16.3，h5py 3.14.0，remfile 0.1.16，pandas 2.2.3。各步只用公开源数据与仓库列出的输入。若从其他目录复制文件，保留文件名。

1. 按 [inputs.json](results/inputs.json) 准备输入。执行 `python fetch.py`。脚本从上轮锁定的 DANDI 版本获取单元、区域和放电，生成 14 个仅供当前云端计算的 5 ms 计数文件。每个窗口的时间和单元 ID 见[首选场](../paired_regions/results/sources.json)及[次选场](../paired_regions/results/repeat_sources.json)。核对了 DANDI 声明的 SHA-256 和版本，按需读取没有下载整个 NWB 重新散列。十滞后需与旧分析匹配到 $10^{-9}$ 以内。[逐场核对](results/sessions.json)
2. 执行 `python spectral.py`。先以全部小子集穷举核对协方差，再检验平谱、窄峰与方差守恒。输出 [spectra.csv](results/spectra.csv) 和 [dg.json](results/dg.json)。后者只含拟合所需的汇总量。频谱的复数幅值除以单块箱数。功率按实信号的正负频率配对，DC 与 Nyquist 只算一次。移除功率后均摊到所有非零频点，保留段均值。由逆傅里叶变换得到块内环形滞后，归一化并乘 $1-1/N$ 与原样本标准差约定一致。
3. [工作流](../../.github/workflows/dynamics-atlas.yml) 由标签 `matlab-dynamics-atlas-native-pair-dg-cd8881b` 触发。[运行 51767332119](https://github.com/Lifescience-Lyyyyyy/Criticality-in-Sleep/actions/runs/51767332119) 使用 [MATLAB 入口](../criticality_dynamics_atlas/fit_native_d2.m) 和固定版本 Sooter 代码，Yule–Walker、β=2、40 ms、阶数 5 和 10。核对 [运行记录](results/dg_receipt.json) 与 dynamics-atlas-fits 原始产物的 SHA-256。在仓库根目录执行下列命令。新运行先替换 receipt 的 id、commit、artifact_id 和 digest。

```bash
PYTHONPATH=research/method_extension python -c "from pathlib import Path as P; from audit import verified; verified('dg',P('dg.zip'),P('research/dg_ca3_rem/results'))"
```

4. 按 [score_inputs.json](results/score_inputs.json) 准备文件，在云端执行 `python score.py`。将结果放入本目录的 results，完成下方两项追加分析后再校验和绘图（绘图需要 Matplotlib）。数值校验涵盖原始时序与充分统计量入口的一致性、版本、时间、AR 系数、求解状态和解的稳定性。频谱干预没有唯一的残差时序，空白残差诊断不代表验证了高斯性。

## 字段

- `first`、`repeat` 是同一只动物的首选场和另一天的次选场，不表示时间先后。
- 三位编码依次为节律峰、慢功率、区内对齐，1 表示保留。`011` 只消除节律峰的超额功率。`narrow` 只消除 6–9 Hz 的超额功率，`uncoupled` 只白化跨区相干功率，`original` 是[上轮](../paired_regions/results/pair_fits.csv)和[跨日](../paired_regions/results/repeat_fits.csv)非环形结果。分析时要把编码当作字符串。
- `AR5`、`AR10` 表示用相应阶数估计的临界距离 $d_2$，单位 bits/s。`rebound` 为 120 ms 减 80 ms 的相关，`rho200` 是 200 ms 相关。两项相关均已去除样本标准差修正。
- [contrasts.csv](results/contrasts.csv) 的 NREM、REM 行是该态 DG 减 CA3，DG、CA3 行是该区 REM 减 NREM。D 是 REM 区域差减 NREM 区域差。[effects.csv](results/effects.csv) 的三项平均边际贡献与剩余量相加等于全开值。[controls.csv](results/controls.csv) 的 change 是全开减对照。
- [spectra.csv](results/spectra.csv) 的 theta、slow、dc 为总方差的比例。peak_hz 为 5–10 Hz 中相对背景最大的频率，即使没有可靠的峰也会返回一个频率。后缀 5ms 表示细分箱。without_C 是去掉跨单元时间对齐后在各自总方差中的占比。coherence_theta、coherence_slow 是每对脑区的统计量，两区各列一次，不能把重复行当成独立样本。

## 追加的块均值检查

先完成主分解，再按[事后方案](centering.md)运行。保留同一 Colab 目录中的分箱计数与 dg.json，执行 `python center.py`。每个 20 秒片段、每个单元分别减去本段均值，再求同一组匹配矩。168 个环形输入与解析扣除零频功率的结果核对，另有 56 个用原非环形方法重新估计的输入。

[运行 51768177679](https://github.com/Lifescience-Lyyyyyy/Criticality-in-Sleep/actions/runs/51768177679) 对应标签 `matlab-dynamics-atlas-native-pair-dg-dc-c1cbf98`。用 dc 代替步骤 3 中的 dg 批次名和压缩包名，保留目录名。校验记录见 [dc_receipt.json](results/dc_receipt.json)。按 [dc_inputs.json](results/dc_inputs.json) 在云端准备评分文件，执行 `python score_center.py`。将输出的 [centered.csv](results/centered.csv) 与 [centered_animals.csv](results/centered_animals.csv) 放入 results 后运行完整性检查。对应 linear 的前值来自上轮非环形估计，必须按当时有效拟合配对。
## 四项同时分配

在前两步验证通过后，使用 dg.json 与 dc.json 执行 `python complete.py`。利用去均值的解析恒等式复现全部 168 条已知环形输入，再生成其余 280 条输入。[运行 51768848532](https://github.com/Lifescience-Lyyyyyy/Criticality-in-Sleep/actions/runs/51768848532) 由标签 `matlab-dynamics-atlas-native-pair-dg-four-83dc70d` 触发。[校验记录](results/four_receipt.json)。以 four 为批次名校验后按 [four_inputs.json](results/four_inputs.json) 准备输入，在云端执行 `python score_four.py`。输出 [four_animals.csv](results/four_animals.csv) 和 [four_summary.csv](results/four_summary.csv)。所有表就位后执行 `python checks.py` 和 `python figure.py`。

`joint` 为同时分配区内对齐、节律峰、慢功率和段间均值差的四项分析。`centered` 为先固定每段均值为零，再分配前三项。`between` 项包括由段间平均放电水平的变异产生的统计影响。它与去掉区内对齐后的方差归一化有交互，不能将其等同于“只做中心化”所得的差值。
