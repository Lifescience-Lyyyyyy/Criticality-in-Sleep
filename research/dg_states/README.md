# 三态下齿状回的剩余慢波动

[研究报告](REPORT_zh.md) · [预先方案](protocol.md) · [输入摘要](results/inputs.json) · [上轮 REM 对照](../rem_gap/README.md)

## 复算

1. 先在仓库执行 `python research/rem_gap/checks.py`，再按 inputs.json 核对文件 SHA-256。按 basename 放入同一 Colab CPU 工作目录。环境为 Python 3.13.18、NumPy 2.4.6、SciPy 1.16.3、pandas 2.2.3、h5py 3.14.0、remfile 0.1.16。
2. 按顺序运行 [recoverstates.py](recoverstates.py)、[markers.py](markers.py) 和 [outsides.py](outsides.py)。前者使用已固定的 DANDI 版本和清单，保留数据源的解剖标签与作者分期。中间计数和场电位只在 Colab 上使用。对照睡眠阵列逐场校验，核对 [sessions.json](results/sessions.json)。其中 WAKE 使用 awake 标签，排除 quiet、transit 和刺激周围 5 秒。前两批沿用旧时段，新增日期按时间均匀取样，与同一场 NREM 和 REM 时长相同。清醒可以包含任务。54 号动物 2016 年 7 月 2 日的一场只有 14 个合格清醒块，两种睡眠状态各从完整核验过的 29 块中等距取 14 块。同日另一场不变。先核对其他 19 场的 REM 分杆结果。
3. 旧 REM 数值、分期和参考信号审核通过后，用 [工作流](../../.github/workflows/dynamics-atlas.yml) 的 matlab-dynamics-atlas-native-pair-dgstates- 标签提交 [states.json](results/states.json)，只传已汇总的协方差。保持固定的 Sooter 版本 f26c782 和 MATLAB R2024b。五和十阶、十二和十五阶成对提交。用 [audit.py](../method_extension/audit.py) 中的 `verified("states", artifact_path, results_path)` 检查，并要求上轮 memory.json 前八个输入的 16 次拟合与历史结果相差小于 10⁻⁵。
4. 在 Colab 把通过核验的 states_fits.csv 放回同一目录，执行 [scorestate.py](scorestate.py)。依次运行探索性 [thinning.py](thinning.py)、[repeatstate.py](repeatstate.py)、[specific.py](specific.py) 和 [influence.py](influence.py)。核对上轮 18 个未改动日期的 144 个 REM 距离值。仓库内运行 `python research/dg_states/checks.py` 与 `python research/dg_states/figure.py`。研究日志、求解器记录存档在项目私有 Drive 的 run_logs/dg_states。

## 读出

按时间对半分，奇数个块时前段多一块。沿用 [去锁相方法](../rem_theta/partition.py) 在各半段内部交替拟合并扣除可由 5–12 Hz 海马场电位相位预测的放电量。沿用 [分杆方法](../rem_gap/reference.py) 平衡单元数。按 40 毫秒分箱，每块丢弃头尾各一秒，取第 1–9 个正频率的实、虚坐标，即约 0.056–0.5 Hz。每组放电按单元取平均。两组向量内积除以两者范数之积得到慢波动相似度。

[states.csv](results/states.csv) 中 raw 为去相位锁定后、回归慢参照前的相似度。amp、peer、both 分别扣除同场门区 θ 振幅包络、另一区放电、两者。用前段拟合无截距线性回归，在后段计算残差相似度。shift 为把一组后段残差错开半数块，net 为 both 减 shift。unfiltered_both、unfiltered_peer 直接用原始放电计数。matchedstates.csv 另将两个脑区共四个电极杆组每组等量取样，每场每状态抽 32 次，种子 501220，舍弃任一残差范数小于 10⁻¹² 的配对抽样。去掉缩短场次的检验见 without_short.csv。

外部检验沿用 DANDI 001695 的 40 毫秒计数，不推断该组睡眠状态。每场 DG 随机拆成两个不重叠单元组 32 次，种子 2705。每次依次比较未控制、控制 CA3、再加 CA1 或皮层、同时加入，以及错配新增参照。残差余弦值可能受分母影响，同时报告用原始两组均方根归一化的残差交叉乘积和预测误差降幅。先平均重复抽样、动物内场次，再平均动物。

## 预测

在前段内部重新按奇偶块交叉拟合两项慢参照，所得两组残差的相似度为 marker。它与用后段评估的 both 不能混用。主要距离为 5 秒去均值的 d₂，同时记录 2 秒结果和 W = d₂(2 秒) − d₂(5 秒)。保持统一有效群体大小和块内循环协方差，先按场次拟合，合并同一天的重复记录，再平均十、十二和十五阶。另列五阶和各高阶。计算每只鼠的绝对误差，再在鼠间等权平均。

mean 为训练动物各态均值。base 用前段每单元平均放电率对数、合格单元数对数、0.05–0.5 Hz 功率占非直流功率比例、两项慢参照对两组的交叉预测误差降幅。plus 另加 marker，raw 改加回归前的相似度，only 只加入 marker。每折完全留出一只动物，状态截距不惩罚。特征在训练动物内按状态中心化，再按训练集尺度标准化，岭惩罚为平均平方损失的 0.1。只用一个跨状态的斜率向量。gains.csv 的增益为参照误差减去 plus 误差，逐只删鼠检查评分影响，保留原有折的预测。

## 探索性验证

在每场每个时间半段内，把每个 DG 单元的放电数精确配到三态最少值。保留原始分箱位置，不放回抽样 32 次，种子 51227，重新扣相位锁定及两路参照。该检验不能用于前段预报后段。对前后段一致性的独立检验只在后段内部重新交叉拟合慢参照，比较前段指标与其在同一日期的误差。跨日计算后段独立指标的首日到后续日误差，基准为其他鼠的后续日平均，穷举首日身份置换。最后分别在每态和同日期 NREM 减清醒的变化量上重估留一动物预测，变化量模型去掉不变的单元数。变化量的单指标模型另做逐鼠剔除后重新训练，见 [influence.csv](results/influence.csv)。其中 base 是其他动物的变化量均值，error 是单指标模型的误差。训练集重叠，预测损失的符号翻转结果仅供描述。
