# DG 与 CA3 复算说明

[研究结果](REPORT_zh.md) · [方案](protocol.md) · [上轮历史模型](../nrem_waves/history.py)

分析在 Colab CPU 运行。Python 3.13.18，NumPy 2.4.6，SciPy 1.16.3，pandas 2.2.3，h5py 3.14.0，remfile 0.1.16，requests。基线 8582876。筛选方案 d5ebd4d，新增独立样本规则 0181ee2。本轮目标是事件对齐和放电预测，没有新增临界距离拟合。原始放电和 LFP 只在临时计算环境按需读取。

## 操作顺序

在仓库根目录核对 [inputs.json](results/inputs.json) 中的 SHA-256。按该清单把输入文件平铺到空的云端目录，并加入本目录的 Python 脚本。输出应用单独的工作副本，避免覆盖历史结果。

1. 在云端工作目录依次执行 `python fetch.py` 和 `python history.py`。比较 sessions.json 和 history.csv，须与[上轮场次](../sleep_drift/results/sessions.json)及[原预测](../nrem_waves/results/history.csv)字节一致。
2. 执行 `python inventory.py`、`python external.py` 和 `python plan.py`。依次得到[原记录及大鼠分期](results/inventory.json)、[外部小鼠结构](results/external.json)、[选择方案](results/plan.json)。外部小鼠文件以 NWB 元数据核对区域字段和分期。001880 先抽查结构，再逐个读取全部文件。
3. 在干净的临时目录中保留上面生成的文件并执行 `python extract.py`。使用 DANDI 固定版本和资产 ID，保存并核对发布者给出的 SHA-256，未重新下载每个完整 NWB 计算全文件校验和。单元 ID、入选时间、数组摘要和被刺激排除的块数见 [selected.json](results/selected.json)。同一工作目录只用于一次锁定的样本，重新选择样本时从空目录开始。DG 数据重排为每块 500 个 40 ms 箱。参考电极只读所需的压缩块，核对字节范围、采样率、时间长度及削顶。CA3 保留 5 ms 计数以复用原算法。
4. 执行 `python steps.py`，先验证 OFF 检测等价、独立错位后两秒计数不变、对照块不含目标块。边界方向由 A 组定义，放电完全平坦的块不定方向。B 组平均差为正且超过半数动物同向后，执行 `python analyze.py`，输出[逐场](results/dg_sessions.csv)、[逐动物](results/dg_animals.csv)、[分组汇总](results/dg_summary.csv)及[检验](results/tests.csv)。
5. 在同一目录执行 `python transfer.py`。先复查原始 NREM 结果与训练拆分，输出[逐场](results/ca_sessions.csv)和[逐动物](results/ca_animals.csv)表。未根据新动物重新估计权重。按[补充方案](followup.md)依次执行 `python sensitivity.py`、`python region.py` 和 `python summary.py`。保留 DG、CA3 的云端计数直到全部完成。
6. 只把本研究的 JSON、CSV 结果放入本目录下 results。用 `python checks.py` 复核选择和统计，再用 `python figure.py` 重绘。

## 数值约定

- DG 分界时间在 4–16 秒，以正交归一的阶跃对比绝对值最大为准。上升和下降分开后，所有方向仍按低放电侧减高放电侧报告 OFF 和 LFP，放电率取反。每个拆分的错时对照保持分界位置和方向，只换成同一个 120 秒段内的其余五块。每次拆分先算差，场内对有效候选等权，随后按日期、动物汇总。固定随机种子为资产 ID 前八位十六进制数加 2501。
- OFF 需要至少两个且至多十个连续零计数箱，两端各有两个连续活跃箱。off 为时间占比差，jitter 为逐单元在每个两秒格内独立循环错位 16 次的期望差，excess 为前两项之差，单位百分点。held 是 OFF 期间 B 组的总放电与按各自 2 秒格等时长随机抽样的期望比。occupancy 为检测组的总体候选占比。rate 为 Hz/单元。带 raw 后缀的列未扣除错时对照。near 表示边界前后各 1 秒。
- 4 秒段用 Hann 窗、Welch 功率谱。delta 和 theta 分别为 0.5–4 和 5–10 Hz 功率在 0.5–30 Hz 中的占比差（上限不含），单位百分点。logdelta 为绝对慢波功率自然对数之差。结果不能视为皮层 EEG 或独立全脑睡眠深度。
- CA3 采用原模型相对目标二阶矩的解释率。older 对比加入历史前后，conditional 同时控制另一半单元当下放电。main 沿用其余块的基准放电水平，early 仅用前半场标定基准并评估后半场，five 将每半群缩至 5 个单元。shuffled 取所有跨块错配的期望二阶矩，近期特征、目标和模型权重保持不变。每场拆分种子为资产 ID 前八位十六进制数。各列为小数，乘 100 后为百分数或百分点。
- sensitivity 的 relaxed 无前后各两箱活跃的要求，long 超过 400 ms。两者允许观察到的零放电段延伸到块边缘，但不跨块拼接。各列先做错时对照。此表带 raw 后缀代表尚未扣除逐单元错位，与 dg_sessions 的 raw 含义有别。nonoverlap 限定整个两分钟段都未与此前稀疏取样重合。long_checks 另取五个随机单元检测长静默，其余所有单元读出，按两秒内时间占比计算期望，各动物合计后算观测与期望之比。
- control_sessions 中 ordered 为原始增益，reverse 把过去 2–10 秒四个箱反转，flat 将每箱替换为这四箱的均值，trained_mean 只在原训练数据把四个特征缩为一个均值重估权重。ca3 和 ca1 采用相同权重、相同样本时刻和相等单元数。此表和 control_animals 使用小数，ca_summary 以百分数或百分点报告。
