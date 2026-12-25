# 模型、验证和复算

[中文报告](REPORT_zh.md) · [冻结方案](protocol.md) · [三参数模型](../three_model/README.md)

起点 82df0c4。训练矩检查和方案 49e75b6，模型与预测 697172e。使用 Colab CPU（Python 3.13.18，NumPy 2.4.6，SciPy 1.16.3，pandas 2.2.3，h5py 3.14.0，remfile 0.1.16）和 [MATLAB R2024b 云端拟合](https://github.com/Lifescience-Lyyyyyy/Criticality-in-Sleep/actions/runs/51803099948)。随机数只用于递推核验，种子 1429。

## 从局部递推到放电相关

模型针对标准化放电波动的二阶矩。令 $h=0.04$ 秒，$E_\tau(k)=\exp(-|k|h/\tau)$，$D(k)$ 为零滞后指示量。单位方差的局部集体模态按下式更新。

$$L_t=\rho L_{t-1}+\sqrt{1-\rho^2}\,\epsilon_t,\qquad \rho=\exp(-h/\tau).$$

每个单元接收 $\sqrt{B}L_t$。$B$ 是该过程在观测中的方差，$\tau$ 决定反馈持续时间。创新方差随保留率调整使这两个量可以独立改变。这里的反馈强度是**局部集体波动的输出增益**。仅凭二阶矩无法区分一个递归群体和具有相同自相关的局部外源输入。

节律模态是每步旋转 $2\pi f h$、振幅衰减 $\exp(-h/\lambda)$ 的二维随机递推，创新各向同性，保持单位方差。取第一坐标，其协方差为 $O(k)=E_\lambda(k)\cos(2\pi fkh)$。同一脑区及睡眠状态下私有和局部节律使用相同频率与包络，各自方差独立，噪声独立。依次写出私有、不同单元共有、抽取 $m$ 个单元平均值的协方差。

$$A=w D+u E_{0.04}+s E_{\tau_p}+q_p O$$

$$C=j D+B E_\tau+q_c O+v E_2,\qquad C_m=A/m+C.$$

$v$ 是两区共享的等负荷慢输入方差。模型没有给两区之间的节律设置相位关系。相同波形的局部节律项可能含跨区共同驱动，不能定位来源。新模型也放宽了单元自身时间结构，因此新旧预测差不能全归给局部反馈或节律。

## 估参和投影

1. 沿用 [训练矩计算](../three_model/triad.py) 得到每只首选场的单元平均自协方差减平均异单元协方差、平均异单元协方差和对称的跨区协方差。分别以第一项的零滞后值或两区零滞后值的几何平均数归一。训练动物等权。每次排除目标鼠的所有日期。外部组使用全七只训练。
2. 对 500 个箱的 Toeplitz 矩阵双侧投影，扣除每个非重叠 500、125 或 50 箱片段的均值，按完整 500 箱块平均循环对角线。拟合用 20 秒投影。在第 16 至 64 阶交叉矩上估计非负的 $v$。在方案指定的 17 个滞后（含零）上分别拟合 $A$ 和 $C$。私有过程确定节律频率与衰减，四个频率初值。再固定节律波形和 $v$ 拟合局部项，三个持续时间初值。取各自残差平方和最小的收敛解。固定的滤波尺度、非负方差和范围属于假设。每区每态 11 个量，另有每态一个两区共用的 $v$。参数较多，外推表现和边界解比样本内残差更值得关注。
3. 预测只使用脑区、状态、匹配单元数 $m$ 和块数 $n$。将投影后的 $c_k$ 按 $(1-1/(500n))c_k/c_0$ 归一。用同一 [Sooter 工具包](https://github.com/sam-sooter/prox_crit_toolkit/tree/f26c782dca3b1c9ab18cc92c6449591c44e0d507) 的 [矩入口](../criticality_dynamics_atlas/fit_native_d2.m) 求五阶和十阶距离，β 为 2。计算只依赖协方差，不能检验残差分布。
4. 先在每鼠内平均同类场次，再作差。表中 shift 是 2 秒减 20 秒，early 是 5 秒减 20 秒，late 是 2 秒减 5 秒，interaction 是 REM 减 NREM，gap 是 DG 减 CA3。mean 是同区同态同窗口训练鼠距离均值。主距离误差只含 20 与 2 秒，5 秒另列。方向和误差均在动物层面计算。交叉验证训练集重叠，不做独立折显著性推断。
5. 在固定 $m=20,n=30$ 条件下切换参数。掩码 1、2、4、8 分别表示将 B、τ、节律四项、其余参数由 NREM 换成 REM。所有 24 个顺序的边际变化取平均，总和等于模型的状态交互。背景含单元非节律各项、局部瞬时项和共享慢项。aperiodic 把频率置零、保留包络和方差。另两个探索性对照 private_flat 与 local_flat 分别把对应振荡功率挪到白噪声，保留零滞后方差。这两个对照同时改变持续性，不能作为纯频率效应。

## 运行

1. 先在仓库根目录运行 `python research/three_model/checks.py`，并核对 [输入清单](results/inputs.json) 的 SHA-256。将清单文件平铺到干净的云端工作目录，把 sessions.json 改名为 expected.json。另放入本目录的 pilot.py、extra.py、dynamics.py、predict.py、evaluate.py。执行 `python fetch.py` 并核对 sessions.json 与 expected.json 字节一致。运行 `python pilot.py` 后依照方案运行 `python extra.py`。按 [DANDI 000003](https://dandiarchive.org/dandiset/000003/0.261122.2143) 绑定的版本和资产摘要读取必要字段，不对整份远程 NWB 重新求摘要。见 [新记录及数组摘要](results/extra.json)。单区复用上一轮的 [样本与版本](../three_model/results/external.json)。
2. 运行 `python dynamics.py` 检查模拟、真值恢复和三种投影，再运行 `python predict.py`。保留 [参数](results/coefficients.csv)、[映射表](results/index.csv) 及 [去重后输入](results/modes.json)。复用旧拟合的行由 source=triad 标识，其余为 modes。[预测工作流](../../.github/workflows/dynamics-atlas.yml) 由标签 `matlab-dynamics-atlas-native-pair-modes-697172e` 触发。输入不含原始放电。
3. 把 dynamics-atlas-fits 原包保存为仓库根目录的 matlab.zip。新作业按 [回执](results/modes_receipt.json) 格式写入 id、commit、artifact_id 和 digest。审计拟合之前禁止评分。校验包、输入、求解状态、版本、系数、根及创新方差。8 个锚点的两个阶数都需复现旧值（容差 10⁻⁵）。

```bash
PYTHONPATH=research/method_extension python -c "from pathlib import Path as P; from audit import verified; verified('modes',P('matlab.zip'),P('research/feedback_modes/results'))"
```

4. 将 [拟合表](results/modes_fits.csv) 和回执置于原 Colab 目录。运行 `python evaluate.py`，下载 [逐鼠预测](results/forecast.csv)、[汇总](results/effects.csv)、[误差明细](results/errors.csv)、[平均误差](results/mae.csv)、[替换实验](results/masks.csv) 和 [机制分解](results/mechanism.csv) 到 results。运行 `python research/feedback_modes/checks.py` 复核动物划分、距离和分解，用 `python research/feedback_modes/figure.py` 绘图。

## 评分后的误差定位

另在同一云端目录运行 `python residual.py`，保存 [逐动物方差差值](results/loss.csv) 和 [分组表](results/loss_summary.csv)，再运行上述检查与绘图。未重新调参。检验 20 到 5 秒的 NREM 脑区差是否在实际放电的二阶矩中也被低估。对给定窗口，单元均值的方差可拆成单元自身方差平均值除以 $m$，加上不同单元对的平均协方差乘 $(1-1/m)$。对模型分别为 $(A+C)/m$ 和 $(1-1/m)C$ 的投影零阶值。两部分各自取长窗口减短窗口，除以本场、本区、本态 20 秒的总方差。模型用自身的总方差。最后作 DG 减 CA3。这里 own 和 pair 是数学分项，不能与模型的私有和局部过程一一对应。窗口对比也不等价于理想带通滤波。
