# REM 亚状态与跨日窗口预测

[中文结果](REPORT_zh.md) · [锁定方案](protocol.md) · [上轮日期分析](../date_stability/README.md) · [输入版本和哈希](results/inputs.json)

## 复算

1. 在仓库执行 `python research/date_stability/checks.py`。按 inputs.json 核对并将列出的文件以各自 basename 放在同一 Colab CPU 目录。本轮保留 verified.json 原名。使用 Python 3.13.18、NumPy 2.4.6、SciPy 1.16.3、pandas 2.2.3、h5py 3.14.0、remfile 0.1.16。
2. 按顺序在该目录运行 [fields.py](fields.py)、[detect.py](detect.py)、[contexts.py](contexts.py)。用 [DANDI 000003](https://dandiarchive.org/dandiset/000003/0.261122.2143) 的原 REM 时段、已有单元掩码和片段清单。先核对[源文件与数组](results/recovered.csv)，再核对[分型覆盖](results/occupancy.csv)。原始信号和逐箱标签留在远程临时运行时。
3. 检查 80 条原始 2 秒和 5 秒曲线，重用[历史拟合](../spatial_length/results/space_fits.csv)。[profiles.csv](results/profiles.csv) 中 s 前缀为旧结果，p 前缀为新曲线。用项目[工作流](../../.github/workflows/dynamics-atlas.yml)的 `matlab-dynamics-atlas-native-pair-remphase-*` 标签提交 [phase.json](results/phase.json)。用[现有审计](../method_extension/audit.py)的 `verified("phase", artifact_path, results_path)` 验证 MATLAB R2024b、Sooter 版本、输入、时长、系数和求解有效性。另核对 16 个[锚点](../three_model/results/triad_fits.csv)。见[回执](results/phase_receipt.json)。
4. 将 phase_fits.csv 放回同一 Colab 工作目录，运行 [transfer.py](transfer.py)。同步结果小表后，在仓库运行 `python research/rem_substates/checks.py` 和 `python research/rem_substates/figure.py`。私有 Drive 的 run_logs/rem_substates 保存两阶段日志、脚本、工件和 SHA-256 清单。

## 指标

- **first、local** 分别为锁定到该鼠首个 REM 日期的周期阈值、当次记录的周期阈值。幅度阈值均取当次记录中央有效时段的平均包络。时间占比以每块中央 18 秒为分母。以 [小鼠 EEG 算法](https://pmc.ncbi.nlm.nih.gov/articles/PMC11867001/) 为依据，改用门区场电位和固定片段，未跨间断拼接。两种阈值共用同一批记录。
- **Hz、pair、lag、synchrony** 分别为每单元平均放电率、同区不同单元计数的平均中心化乘积、群体计数相邻 40 毫秒箱的归一化乘积、DG 与 CA3 群体计数的同时归一化乘积。先按整块减去各单元均值。除放电率外，指标可能含有事件期间均值偏移的影响。两组都按该块内事件时长加权，lag 的两个箱必须同属该组。shift 是将两个掩码在中央 18 秒内同时循环平移 2 至 16 秒，步长 1 秒，取差异均值。
- **bearing、free、equal** 对应含事件、未检出事件、两组按 1∶1 混合。按 40 毫秒分箱，每个 20 秒块内分别以 2 秒和 5 秒分段去均值、计算循环自协方差，匹配两区有效单元数。先混合协方差，后按零滞后归一化，并保留原有限样本修正。random0–4 用随机标签替代真实标签，保留各组块数。
- **mean、raw、balanced、conditional** 分别只用训练鼠后续均值、使用首日原始 W 校准、使用首日等比例 W 校准、加入目标日期场电位占比。以其他六只鼠为训练集，迁移斜率限于 0–1。conditional 采用训练鼠内去均值的共同斜率，先校正训练目标与首日校准值，再恢复目标日期占比效应。该斜率以占比 0–1 为单位。各日期等权后再等权平均动物。gain 为 raw MAE 减当前 MAE。

## 附加检查

主分析完成后在同一 Colab 目录运行 [durations.py](durations.py) 和 [specific.py](specific.py)。前者每块只保留最长事件，在同块寻找最近的等长 tonic 段，分别去均值后计算归一化乘积。占比抽样方差用块间方差除以块数，同日多场按独立均值方差合并。后者用首日不同片段的 W 分别预测后续原始 W 和各分组 W，各目标固定测试集。specific.csv 中 baseline 和 mae 都是逐鼠误差。
