# 复算慢输入模型

[中文结果](REPORT_zh.md) · [检验方案](protocol.md) · [前次模型](../feedback_modes/README.md)

起点 bd755c0，方案 d648b0c，训练和冻结预测 ed41e38。模拟检查、取数、参数估计及评分用 Colab CPU，Python 3.13.18、NumPy 2.4.6、SciPy 1.16.3、pandas 2.2.3、h5py 3.14.0、remfile 0.1.16。本轮没有随机抽取窗口。

## 观测量与拟合

沿用 [DANDI 000003](https://dandiarchive.org/dandiset/000003/0.261122.2143) 的三态合格清单。每个 20 秒块包含 500 个 40 ms 箱。训练只用首选场，留出整只动物的全部日期。新预留块见 [清单](results/reserved.json)。两区使用同一组起止时间。从原日期去掉前次窗口实验已使用的块，余下的均匀取样，最多 240 块。其他日期只要求不在原有 21 场中。保留来源版本、作者标注、时间边界、光脉冲排除和区域标签。原始数据只读取必要字段，核对 DANDI 元数据 SHA-256 及所用数组摘要，未重新下载整份 NWB 校验。

令 $P$ 表示先构造 Toeplitz 协方差，双侧投影扣除窗口均值，再沿整个 20 秒块的循环对角线取平均。投影方法和子群匹配见 [三参数模型](../three_model/README.md)。对某区，平均单元自协方差减平均异单元协方差为 $A$，以 $A(0)$ 归一该区所有矩。用两个尺度的几何均值归一跨区双向平均协方差。取第 16 到第 64 阶共 49 个滞后，组成 DG 异单元、跨区、CA3 异单元三条曲线。将训练鼠曲线等权平均。核函数为

$$b=P_{20s}\left[\exp(-0.04 |k|/T)\right]_{16:64},\quad T=2\,\mathrm{s}.$$

每条曲线 $y$ 对核做一元投影 $b^Ty/(b^Tb)$，得到 $D,X,C$。这些是有符号的投影系数，不是直接测得的方差。模型约束施加在预测上。

| 假设 | 预测的 D、X、C | 估计方式 |
|---|---|---|
| equal，旧基准 | $v,v,v$ | 只用 X 的正部估计 v |
| gain，不同增益 | $g_D^2,g_Dg_C,g_C^2$ | 最接近的非负秩一矩阵 |
| local，DG 额外过程 | $v+L,v,v$ | 非负最小二乘 |

表中 $g_D$ 和 $g_C$ 分别为 DG 和 CA3 的增益。两竞争模型拟合共同目标，即三条曲线的平方误差加权和，权重为 1、2、1。对 gain，跨区项为负时最优值落在坐标轴上，否则取最大特征值的非负部分及对应非负方向。对 local，v 和 L 非负，表示两区等增益的共享输入与 DG 附加独立过程的方差。独立指模型创新独立，协方差不能验证真实独立性。两种假设都限定同时响应、同一衰减核。没有独立的全脑参照信号。

冻结 [上轮训练参数](../feedback_modes/results/coefficients.csv) 中的单元私有过程、阻尼振荡频率和包络。以 D 或 C 的模型预测替代旧慢方差，重估每区瞬时方差、快反馈方差与时间常数、局部共有振荡方差。[新权重](results/weights.csv) 中 global_var 是该区**总慢方差**，local 的 DG 行包含额外过程。完整慢矩约束见 [slow.csv](results/slow.csv)。两态各自估参，预测时只给区域、状态、单元数和时长。

## 验证

- 对每场留出数据，计算每条曲线的逐滞后预测误差。联合误差是三条曲线均方误差以 1、2、1 加权后除以 4。先在鼠内跨场平均，再对鼠平均，再开方。表中慢矩误差乘 1,000 便于阅读。保留 [曲线](results/moments.csv)、[每场](results/tests.csv)、[逐鼠](results/slow_animals.csv)、[汇总](results/comparison.csv)。1 秒与 4 秒核仅用于慢矩敏感性检查。
- blind 列只从训练区内矩预测 X。gain 用 D、C 正部的几何平均。local 在 D≥C 时用 C 的正部，在 D<C 时将两区合并到同一非负值。没有给该对照额外使用目标动物数据。
- 事后 [半场诊断](results/halves.csv) 采用按时间排列的相等前、后半段，奇数块舍弃中间块。以一半的两条区内曲线校准，预测另一半的 X 曲线，再交换两半，最后平均。零预测与直接转移本场另一半 X 投影正部作为对照。这里只检验同场预测，不重新选择慢模型或修正距离。见 [逐鼠结果](results/halves_animals.csv)。

## 复算顺序

1. 先在项目根目录运行 `python research/feedback_modes/checks.py`，核验 [输入清单](results/inputs.json) 所列 SHA-256。把文件平铺到 Colab 干净目录。把 sessions.json、extra.json 分别改名为 expected.json、expected_extra.json。加入本目录的 reserve.py、compare.py、cloud.py、within.py、assess.py。用 `python fetch.py` 和 `python extra.py` 重建配对数据，生成的两个 JSON 须与对应预期文件字节一致。
2. 依次运行 `python reserve.py`、`python compare.py`。脚本测试已知两种生成模型、边界及相等情形，校验所用数组。原始数据仅在云端暂存。核对时间划分后运行 `python cloud.py`，将 [映射表](results/plan.csv) 及 [拟合输入](results/gain.json) 存到 results。核对前次 420 条模型曲线，精确相同的输入复用 ID。source 为 triad 或 modes 的为前次已审计值。另运行 `python within.py` 得到半场诊断。
3. [Actions 51805957060](https://github.com/Lifescience-Lyyyyyy/Criticality-in-Sleep/actions/runs/51805957060) 由 [工作流](../../.github/workflows/dynamics-atlas.yml) 标签 `matlab-dynamics-atlas-native-pair-gain-ed41e38` 触发。沿用 [固定工具包](https://github.com/sam-sooter/prox_crit_toolkit/tree/f26c782dca3b1c9ab18cc92c6449591c44e0d507) 和 [矩入口](../criticality_dynamics_atlas/fit_native_d2.m)。β = 2，Yule–Walker 五阶和十阶。将原始 dynamics-atlas-fits 包放在仓库根目录的 matlab.zip。新作业按 [拟合回执](results/gain_receipt.json) 更新 id、commit、artifact_id、digest。审计版本、输入、系数、稳定性、创新方差和求解退出状态。残差序列不能由协方差唯一确定。

```bash
PYTHONPATH=research/method_extension python -c "from pathlib import Path as P; from audit import verified; verified('gain',P('matlab.zip'),P('research/slow_gain/results'))"
```

4. 核对 [新拟合表](results/gain_fits.csv) 中 8 个锚点的两个阶数与三参数模型已核验的原始距离一致（容差 10⁻⁵）。将该表和回执传回云端运行 `python assess.py`。复用前次 evaluate.py 的逐鼠定义。输出 [预测表](results/forecast.csv)、[汇总表](results/effects.csv)、[CA3 状态交互](results/ca3.csv)、[CA3 误差](results/ca3_mae.csv)、[绝对距离误差](results/distance.csv)。新的 18 场只计算 NREM，不含最早的三参数预测。将结果表置于本目录 results，运行 `python research/slow_gain/checks.py` 和 `python research/slow_gain/figure.py`。
5. 按观测、模型分别先在动物内平均同队列各场距离，再计算差值，按鼠等权汇总。shift 表示 2 秒减 20 秒，early 表示 5 秒减 20 秒，late 表示 2 秒减 5 秒，interaction 表示 REM 减 NREM，gap 表示 DG 减 CA3。mean 指同条件训练鼠平均距离，old 指三参数模型。fixedREM 只更新 NREM，沿用上轮 REM 距离。单区组使用此前的 [数据来源和纳入标准](../three_model/README.md)。
