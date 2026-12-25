# Sleep drift · 复算记录

[中文报告](REPORT_zh.md) · [分析方案](protocol.md) · [上轮分解](../dg_ca3_rem/REPORT_zh.md)

## 环境及输入

在 Colab CPU 运行数据提取、模拟和评分，使用 Python 3.13、NumPy、SciPy、pandas、h5py、remfile 0.1.16、requests。按仓库根路径读取 [inputs.json](results/inputs.json)，把各文件按原文件名放进同一工作目录。所有窗口和解剖标签沿用[既有筛选](../paired_regions/REPORT_zh.md)。固定 DANDI 版本和资产，核对仓库锁定的 SHA-256 与 DANDI 声明值。只按需读取远端列和压缩块，没有下载每个完整 NWB 文件重新计算全文件哈希。

1. 把本目录各 Python 脚本也放进上述工作目录。执行 `python annotations.py`、`python fetch.py`，获得[原作者分期与入选块](results/annotations.json)及 [14 场计数核对](results/sessions.json)。脚本在临时计算环境保存每场 5 ms 计数。执行 `python lfp.py`，只读覆盖目标时段的门区参考电极数据，核对 Range、解压和采样点数量。以 4 秒 Welch 窗、50% 重叠计算相对功率。[LFP 特征](results/lfp.json)
2. 补充 [dg.json](../dg_ca3_rem/results/dg.json) 与 [dc.json](../dg_ca3_rem/results/dc.json)，执行 `python scales.py`。先验证解析 AR(1) 结果，再比对整态与 20 秒去均值的原始输入，生成 [drift.json](results/drift.json)、[均值方差](results/variance.csv) 和 [模拟核对](results/simulation.csv)。整态与 20 秒基准使用上轮通过审计的 MATLAB 结果，其余输入由本轮运行估计。
3. [工作流](../../.github/workflows/dynamics-atlas.yml) 由 `matlab-dynamics-atlas-native-pair-drift-eeb9265` 触发。[Actions 51772310812](https://github.com/Lifescience-Lyyyyyy/Criticality-in-Sleep/actions/runs/51772310812) 用 MATLAB R2024b 及 [Sooter 的固定入口](../criticality_dynamics_atlas/fit_native_d2.m) 计算 40 ms、β=2、五阶和十阶的 Yule–Walker 估计。使用 [receipt](results/drift_receipt.json) 对应的 dynamics-atlas-fits 原包，放到仓库根目录下并命名为 drift.zip。新作业先用新的 id、commit、artifact_id 和 digest 更新 receipt。核对版本、哈希、AR 系数、求解标志、根与创新方差。模型矩没有唯一残差时序，空白残差字段不表示通过高斯性检验。

```bash
PYTHONPATH=research/method_extension python -c "from pathlib import Path as P; from audit import verified; verified('drift',P('drift.zip'),P('research/sleep_drift/results'))"
```

4. 在 Colab 按[评分清单](results/score_inputs.json)准备文件。运行 `python summarize.py` 得到[分组结果](results/summary.csv)、[逐动物结果](results/animals.csv)、[配对比较](results/comparisons.csv)、[方差拆分](results/parts.csv)。在原计数目录加入 [events.py](../off_memory/events.py) 和 [verify.py](../off_memory/verify.py)，执行 `python micro.py` 与 `python arousals.py`。[微结构汇总](results/micro.csv) · [逐动物结果](results/micro_animals.csv) · [覆盖率](results/coverage.csv) · [外部微觉醒](results/arousals.csv)
5. 依照[补充方案](followup.md)在同一计数目录先执行 `python dense.py`，再执行 `python detail.py`，生成[连续片段索引](results/continuous.json)、[事件对照](results/event_rates.csv)和 [detail.json](results/detail.json)。标签 `matlab-dynamics-atlas-native-pair-drift-detail-99dcd6b` 对应[补充运行 51773297317](https://github.com/Lifescience-Lyyyyyy/Criticality-in-Sleep/actions/runs/51773297317)。用 detail 代替第 3 步的 drift 批次名及压缩包名，目录名不变。[校验记录](results/detail_receipt.json)
6. 依照 [detail_inputs.json](results/detail_inputs.json) 准备文件并执行 `python score_detail.py`。将 dc_fits.csv、drift_fits.csv 和 detail_fits.csv 放在同一工作目录运行 `python locate.py`，复算[四格增量](results/window_changes.csv)。将正式和补充输出放入此目录 results，运行 `python checks.py`，执行 `python figure.py` 用 Matplotlib 重绘。

## 字段

- first 与 repeat 表示同一动物按覆盖选出的两个不同日期，不代表记录先后。每只动物对每态有相同数量的 20 秒块。每一块两区同录。部分块在原时间轴上相隔较远。
- state 表示整态统一减均值，bout 表示同一作者分期段内减均值，数字为去均值的时间范围（秒）。ar5 与 ar8 的快过程系数分别为 0.5 和 0.8，base5 与 base8 无额外偏移。order 单独指定估计阶数。模型行的 D 为各区态的理论期望矩分别经过非线性拟合后得到的对比，不是对模拟重复的拟合均值。
- NREM、REM 两列是 DG 减 CA3，DG、CA3 两列是 REM 减 NREM，D 为两个区域差的变化。comparisons 用前项减后项。variance 的 removed 是减均值移除的方差占整态方差的比例。parts 的 between_fraction 表示在 20 秒块间变异中，可由不同分期段的均值差异表示的比例。
- 微结构相关先在动物、日期、状态、脑区内计算，再对动物等权平均。rate 是与片段平均放电水平的相关，deviation 是与该均值偏离其状态平均值的平方的相关。wake 和 edge 对距离取负，数值更大表示更靠近边界。off 的 relative 为留出半群在候选事件中的总放电量，除以在各自片段内均匀随机移位的期望。恒定特征不计算相关，实际有效数见表。
- detail 表中的 dense 是补取的连续两分钟记录，stationary 是固定模型的期望。window_changes 的 DG、CA3 为各区 2 秒减 20 秒的距离变化，gap 为前者减后者。文中逐一留出后的最小平均降幅为七只降幅之和减去最大降幅，再除以六。

## 解析对照与边界

每块 $L=500$ 个时间箱。若平稳 AR(1) 系数为 $a$，则单位方差下第 $k$ 阶环形滞后期望为 $r_k=((L-k)a^k+ka^{L-k})/L$。块均值方差 $v$ 是 $r_0$ 至 $r_{L-1}$ 的均值。整态有 $n$ 个块，中心化后它们的均值自然保留 $(1-1/n)v$ 方差。对实测块均值方差占比 $b$，加上 $\max(0,b(1-v)/(1-b)-(1-1/n)v)$ 的额外方差。模拟只验证矩的期望，距离经 MATLAB 非线性拟合，不能交换求平均与拟合的顺序。

短窗平稳对照固定每个区态自身的 AR(10) 模型。由上轮 20 秒中心化后的十滞后解 Yule–Walker 方程并检验稳定性，再递推构造 500 阶 Toeplitz 协方差。对协方差两侧施加同一局部减均值投影。对各环形滞后求均值并做原样本标准差修正。由此可检验在没有额外状态切换的模型内，仅改变分析范围能造成多大变化。

事件分析将峰前后 100 ms 内的时间箱剔除，每块内错位平移 32 次作为等量对照。不同掩码下使用有效箱的均值和每一阶实际可用的配对数，排除缺失箱，不接续缺口。先对错位协方差求均值，再拟合。D_change 为事件剔除后的 D 减错位剔除后的 D，只改变 NREM 一侧。对照之间有相同的每块剔除量，这并不控制其他与尖波共同发生的事件。
