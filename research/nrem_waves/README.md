# NREM 放电波动与 DG–CA3 临界距离

[中文报告](REPORT_zh.md) · [主分析方案](protocol.md) · [补充方案](followup.md) · [上轮研究](../sleep_drift/REPORT_zh.md)

## 复算步骤

数据提取、模型计算和评分均在 Colab CPU 完成，Python 3.13.18、NumPy 2.4.6、SciPy 1.16.3、pandas 2.2.3、h5py 3.14.0、remfile 0.1.16。始于提交 653ada4，分析方案提交 766a2ff 和 59a081c。脚本默认读取当前目录中的文件。所有输入路径均相对于仓库根目录。

1. 按 [inputs.json](results/inputs.json) 的哈希核对文件并以原文件名放入云端工作目录，再加入此目录的 Python 脚本。执行 `python fetch.py`，按 [DANDI 000003](https://dandiarchive.org/dandiset/000003/0.261122.2143) 锁定的资产、版本、分期、区域和单元重建 5 ms 计数。核对远端声明的 SHA-256 和既有记录，按需读取 NWB 里的列，未对每个完整 NWB 重新哈希。sessions.json 须与[上轮记录](../sleep_drift/results/sessions.json)一致。原始放电不入库。
2. 执行 `python waves.py`，重现两个窗口及短模型，输出 [waves.json](results/waves.json) 和 [power.csv](results/power.csv)。输入只含摘要矩。标签 `matlab-dynamics-atlas-native-pair-waves-a73da17` 触发[作业 51775881161](https://github.com/Lifescience-Lyyyyyy/Criticality-in-Sleep/actions/runs/51775881161)。
3. 两批都使用[现有工作流](../../.github/workflows/dynamics-atlas.yml)和 [MATLAB 固定入口](../criticality_dynamics_atlas/fit_native_d2.m)，R2024b、β=2、40 ms、五与十阶 Yule–Walker。将原始 dynamics-atlas-fits 包放在仓库根目录并命名为 waves.zip。运行下列命令。新作业需按实际运行更新 [waves_receipt.json](results/waves_receipt.json) 的 id、commit、artifact_id 和 digest。核对工具包、输入、AR 系数、根、创新方差、求解标志和两套入口。仅有期望矩时没有唯一的残差时间序列，空白字段不代表已通过残差检验。

```bash
PYTHONPATH=research/method_extension python -c "from pathlib import Path as P; from audit import verified; verified('waves',P('waves.zip'),P('research/nrem_waves/results'))"
```

4. 按 [score_inputs.json](results/score_inputs.json) 另建评分目录并执行 `python score.py`。复核 [changes.csv](results/changes.csv)、[summary.csv](results/summary.csv)、[tests.csv](results/tests.csv)。
5. 原始计数目录执行 `python held.py`，种子 20261226。读出 [readout.csv](results/readout.csv)、[timing.csv](results/timing.csv) 及 [held.json](results/held.json)。标签 `matlab-dynamics-atlas-native-pair-waves-held-927bc4e` 对应[作业 51776689176](https://github.com/Lifescience-Lyyyyyy/Criticality-in-Sleep/actions/runs/51776689176)。在第 3 步命令中将批次名换为 held，包名换为 held.zip，使用 [held_receipt.json](results/held_receipt.json)，目录不变。
6. 按 [held_inputs.json](results/held_inputs.json) 在新目录执行 `python score_held.py`。在原始计数目录执行 `python history.py`。将各阶段结果放入本目录的 results，执行 `python checks.py` 验证数值与哈希，`python figure.py` 用 Matplotlib 重绘图表。

## 如何读表

- first 和 repeat 是按覆盖选择的两个日期，未按时间顺序排列。changes 的各条件均为区域增量差 G，单位 bits/s。selfshort、own、short、full 对应单元短模型、单元完整矩、群体短模型、群体完整矩。fast 和 slow 保留所有单元自身频谱，仅允许相应频率的单元间交叉谱。alignment 是实测减 full。差值列定义见 [score.py](score.py)。
- 输入使用所有可用单元上随机匹配 m 个的期望功率。原始块去均值后，单元项取自功率之和乘 m/k，交叉项取自不同单元乘积之和乘 m(m−1)/(k(k−1))，k 为可用单元数。对每个频率独立切换，始终保留非负功率。完整矩由功率反变换得到循环协方差。短模型由 20 秒端点的十个滞后递推得到平稳 Toeplitz 协方差。两者都在矩阵左右投影去均值、按原环形配对取平均，再同样修正样本方差。完整矩先平均再拟合，与对每个起点单独拟合再取平均不同。
- 第二批用每半群的平均计数。readout 列 xx 和 xy 是预测项方差及其与目标的协方差，均除以目标方差。每只留出动物的斜率为其余六只首选场的 xy 之和除以 xx 之和，交换两半，所有拆分在动物内汇总。真实与相位对照共用斜率。shift 用不同时间块配对的全部期望积。负的解释率表示比只用块均值误差更大。
- held_animals 的 data 和 phase 是各自基线 G，drop 为基线减去剔除后的 G。extra 为真实降幅减相位对照降幅。timing 的 late_change 是每段最后与最早块两秒均值波动方差的差除以和，再按段等权。transfer 使用首选场估计另一天的 G，paired_error 为同一动物换日绝对误差，group_error 为其余六只首选场均值的绝对误差。

- history 的 recent 含过去 0.4 秒和 2 秒，history 加入 2–10 秒前的四个箱。shared 在近期基线上只加入另一半同时刻的放电，both 加入全部历史与同时刻放电。step_past 和 all 再分别加上历史台阶外推。older、older_cond、common、adaptive、adaptive_cond 为相应模型的解释率增量，乘 100 是百分点。按动物的目标均方归一化，以训练动物的平均二阶矩拟合，使用该场其他块估计各半群的平均发放基线。
