# REM 中 240–400 毫秒的剩余相关

[中文报告](REPORT_zh.md) · [拟合前方案](protocol.md) · [上轮 θ 对照](../rem_theta/REPORT_zh.md) · [文件摘要](results/inputs.json)

## 云端复算

1. 先运行 `python research/rem_theta/checks.py`。核对 inputs.json 的 SHA-256，把列出的文件用 basename 放在同一 Colab CPU 工作目录，将 rem_substates/results/distances.csv 命名为 phase_distances.csv。使用 Python 3.13.18、NumPy 2.4.6、SciPy 1.16.3、pandas 2.2.3、remfile 0.1.16、h5py 3.14.0。
2. 运行 [fields.py](../rem_substates/fields.py) 读取 [DANDI 000003](https://dandiarchive.org/dandiset/000003/0.261122.2143) 已锁定的 REM 块，要求 [recovered.csv](results/recovered.csv) 与上一轮逐字节一致。运行 [segments.py](segments.py)。80 条旧输入、样本量和复现门槛通过后运行 [jointlag.py](jointlag.py)。远程临时目录保留原始数组及每半段协方差，版本库仅保存聚合表。
3. 用[现有工作流](../../.github/workflows/dynamics-atlas.yml)的 `matlab-dynamics-atlas-native-pair-remlag-*` 标签传入 [memory.json](results/memory.json)。复用固定 Sooter 工具包，在 [fit_native_d2.m](../criticality_dynamics_atlas/fit_native_d2.m) 中把原始序列与协方差两条路径的一致性检查扩展到输入所用的所有阶数。原算法和求解器未改动。5、10 一对，12、15 一对。相同输入按箱数、阶数和对应自相关去重，索引见 [design.csv](results/design.csv)。
4. [审计程序](../method_extension/audit.py) 按每行真实阶数校验，执行 `verified("memory", artifact_path, results_path)`。核对日志、版本、时长、自回归系数、稳定性、创新方差、状态和历史锚点。把已验证的 memory_fits.csv 传回 Colab 后执行 [scorelag.py](scorelag.py)。最后运行探索性 [heldout.py](heldout.py) 和 [regional.py](regional.py)。在仓库执行 `python research/rem_history/checks.py` 和 `python research/rem_history/figure.py` 复核并制图。日志在项目私有 Drive 的 run_logs/rem_history。

## 估计量

时间戳排序后，每场前段取上取整的一半，余下为后段。各段内部独立训练上一轮的 5–12 Hz 相位回归并交叉扣除，保留单元均值。另做按块交替分段、未经相位回归的时间分段。仍采用 40 毫秒计数、两区统一的有效单元数和块内循环自协方差。每个片段内按 20、5、2 秒分段减去均值。先平均协方差，后以零滞后归一化并乘以 1−1/总箱数。

对每个半段，以归一化自相关的第 1–5 个滞后解 Yule–Walker 方程，再递推后 5 个滞后。实测减递推值得到五维向量 A、B，单位为无量纲相关。signal 为 A·B/5，noise 为 ‖A−B‖²/10，二者相加为每段均方幅度的均值。跨段同向可来自共同的去均值效应，不能直接称为长时记忆。animal_shape 从两段分别减去对应的组平均曲线后，计算动物间的匹配交叉乘积。事后将两段的动物对应关系穷举 5,040 次，identity.csv 的 tail 是右尾比例。

[replication.csv](results/replication.csv) 的 none 为原始剩余相关，jack 用逐块留一法校正非线性估计偏差。expected 为 20 秒协方差拟合的短记忆 AR(5) 过程经过同一分段去均值算子后的理论剩余。centred 扣去理论剩余，simulation 扣去模拟均值，jack_centred 同时进行逐块校正和理论扣除。AR(5) 高斯对照在各半段按真实块数生成 100 组独立轨迹，取平稳初态。它近似有效群体而非逐单元点过程。bias.csv 的 centering_ms、finite_ms、jack_ms 分别为理论去均值剩余、模拟均值相对理论的偏移、逐块校正量的均方，ms 在此表示 mean square。finite_ms 还含有限次模拟的误差。探索性 [null_draws.csv](results/null_draws.csv) 重放同一随机种子 501117，逐场核验短记忆乘积均值后，按每次模拟分别汇总 7 只鼠。raw 保留去均值效应，adjusted 在两半段分别减去理论曲线。两列的分位数描述这些固定参数下的模拟分布。

## 两种关于反馈的检验

**局部预测。** 按单元序号奇偶划分不重叠群体。基线含目标和同区另一群体第 1–5 个滞后、另一个脑区的同步值与第 1–15 个滞后、三组过去 15 和 50 箱的均值。扩展模型增加同区另一群体第 6–10 个滞后。对训练集标准化后用岭回归，按样本数归一的惩罚 0.01。跨时间和跨群体两个方向平均。local 为 1−扩展误差/基线误差，shift 将测试时新增的五列错开一块。探索性对照按电极杆完全分组，另将慢均值改成仅来自第 11–50 个滞后。该分析为条件预测，同步项和整块去均值不支持因果解释。

**协方差模型。** 短模型含白噪声、60 毫秒指数衰减和 6、8、10 Hz 的阻尼余弦（衰减 160 毫秒）。慢分量添加 0.32、1.2、4 秒单调指数。延迟反馈只作用于白噪声与快速指数项，传递函数为 1 / (1 − g Σ exp(−iωk)/5)，k 从 6 到 10，g 为 −0.6 至 0.6 每 0.1 一档。每个成分在 500 箱周期网上投影到实际去均值算子。用前段 20 秒条件第 0–50 个滞后拟合非负权重，按和归一化。四模型为 short、slow、feedback、both。所有阶数共用一套模型预测协方差，参数在每场每区单独估计。组合模型允许反馈取零。探索性对照将第 6–10 个滞后完全排除在训练损失外。

## 评分

所有模型用前段数据预测后段。报告两个去均值窗口的 d₂ 平均绝对误差和 W = d₂(2 秒) − d₂(5 秒) 的绝对误差。先合并同一日期的重复记录，再按动物内日期、动物等权平均。mean 取其余六只鼠的对应测试结果均值，不参与机制模型拟合。increment 表示同一 W 在两阶之间的变化。*_contrasts 表内正增益表示误差减少，interaction 表示加入慢分量之后与之前的反馈收益之差。主复现检验在两区、两窗口共四项中进行 Holm 校正，其他检验均为探索性。region_gap 先按匹配的动物日期对 CA3 减 DG，再计算不同模型对差值的预测误差。influence 在各动物内先平均四个阶数的误差收益，再逐一排除评分动物，保留原有的留一动物基准。
