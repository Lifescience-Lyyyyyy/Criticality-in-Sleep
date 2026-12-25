# 共享慢速率分析复算说明

[中文报告](REPORT_zh.md) · [主方案](protocol.md) · [同步分析方案](synchronous.md) · [追加分析](additional.md)

基线 a585ca7。通道核验和主方案 eac01be，同步分析和主模型 aeb9674，前两项结果 174e404，独立皮层标注与读出 eed3312，同区控制及更远历史方案 68c9ee6。计算使用 Colab CPU、Python 3.13.18、NumPy 2.4.6、SciPy 1.16.3、pandas 2.2.3、h5py 3.14.0、remfile 0.1.16。单线程 BLAS。复用上轮作者分期、刺激排除和采样规则，主样本没有重新筛选。大数组仅在临时云端环境中生成，实际取得的计数以 SHA-256 锁定。

## 复算顺序

1. 在仓库根目录检查 [inputs.json](results/inputs.json) 中的文件摘要。按照清单把文件以原文件名平铺到独立的云端空目录中，加入本目录的 Python 脚本。保留上轮的 selected.json、control_sessions.csv 和 sensitivity.csv，勿覆盖旧结果。
2. 在云端目录运行 `python channels.py` 和 `python pairs.py`。前者核对同步通道。后者按固定 DANDI 版本取单元列，并核对资产元数据和抽取计数的摘要。001880 的版本为 0.261007.1849，其余版本见 [survey.py](../paired_regions/survey.py)。没有下载每个完整 NWB 重新计算全文件摘要。仅对上轮独立校验过的原始计数做主分析。另提取的 DG 同场 CA3、RSC 和未分期数据记录在 [pairs.json](results/pairs.json)。全新重跑用空目录。
3. 通过计数和样本校验后运行 `python lag.py`，再运行 `python mapping.py` 核查皮层单元定位、LFP 列及 DG–CA3 样本附加的光刺激事件。查看 [mapping.json](results/mapping.json) 末项。DG 与 CA3 同录的 13 场中，有额外光刺激时间戳的两场均未与取样窗口重合。
4. 运行 `python bridge.py`，须逐场重现上轮原始及错位校正长静默差。随后运行 `python markers.py`，仅以皮层放电标记波谷并固定掩码。留出皮层单元平均放电在每只动物上都下降后再运行 `python locked.py`。保存掩码摘要，不保留原始记录或二进制掩码。
5. 探索性检查依次运行 `python within.py`、`python calibrate.py`、`python distance.py`。calibrate.py 使用 bridge_sessions.csv。本轮首次校准时云端连接中断，在同一实例重新运行完整的校准，校验通过。
6. 仅将本轮生成的 CSV 和 JSON 存入本目录 results。回到仓库根目录执行 `python research/shared_rate/checks.py` 和 `python research/shared_rate/figure.py`。前者复核来源、分组、对照、检验与效应恒等式，后者只读取结果表。使用 Matplotlib 绘图。

## 模型和单位

- [滞后模型](lag.py) 以 40 ms 为基本箱，20 秒块后五个 2 秒箱依次作目标。每场 CA3 半群大小上限 10，按资产 ID 前八位十六进制数设种子，拆分 12 次并互换。外区主分析使用全部标注单元。前半场的 2 秒均值及标准差用于标定。各场特征与目标的二阶矩除以本场目标二阶矩。对其余鼠先按鼠平均，再等权拟合无截距线性模型。评分为 100 × (1 − 平均平方误差 / 目标二阶矩)。输出表已转为百分比或百分点。用其他块居中的复核仍保留前半场尺度。错配仅改变两个脑区之间的交叉矩，取同场所有不同块配对的期望。
- [逐场预测](results/lag_sessions.csv) 中 own 为控制外区前的历史增益，left 为控制外区后，reduction 为两者之差。other_unique 衡量已知自身历史后，外区提供的增益。other_old_unique 仅衡量外区较早历史的附加增益。每个模型均单独拟合。一个回归对照带来的下降不能直接解释为生理贡献百分比。负增益表示样本外预测变差。训练集重叠及动物数较少限制了推断。
- [皮层标注](markers.py) 对 25 Hz 群体放电应用三阶 Butterworth 0.5–4 Hz 零相移带通。每段分别检测，峰深至少一倍标准差，谷间隔至少 400 ms，边缘 1 秒不用。未分期样本用连续 120 秒段，RSC 用 20 秒 NREM 块。对照是距中心 ±12、±17、±22 个 40 ms 箱的六个同宽窗口。皮层半群验证种子为资产前缀加 498，拆分 12 次后交换。全体皮层单元确定时间，未使用任何海马反应作筛选。区域放电用 Hz/单元，ratio 表示波谷与对照的放电比。
- [DG 同步分析](bridge.py) 复用 [旧版拆分与检测](../dg_steps/sensitivity.py)，拆分种子为资产前缀加 2501，逐单元在每个 2 秒格独立循环错位 16 次。整场五档由场内秩确定，中心化后在目标鼠外训练。校准对照用前半场每档的绝对期望或前半场总体平均加外鼠学习的偏移。逐格评分基准分别为全场均值和前半场均值。皮层对齐时固定抽 5 个 DG 单元，种子为资产前缀加 7700。每个 20 秒块独立计算零放电段，不拼接跨块事件。
