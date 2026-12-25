# 三参数群体模型的复算说明

[结果与解释](REPORT_zh.md) · [检验方案](protocol.md) · [逐鼠读数](results/animals.csv) · [分项误差](results/errors.csv)

方案 af3e1c2，冻结预测 38e43ca。Colab CPU，Python 3.13.18，NumPy 2.4.6，SciPy 1.16.3，pandas 2.2.3，h5py 3.14.0，remfile 0.1.16。模拟检查的随机种子为 2106。参数和预测由解析矩确定。

## 假设及算法

每一步 40 ms，假定每区有 $N=64$ 个可交换的单元。$z_{it}$ 是方差为 1、系数为 $a$ 的独立 AR(1) 过程。$g_t$ 为两区共享的独立单位方差 AR(1)，系数 $\phi=\exp(-0.04/2)$。给定 $r=\exp(-0.04/0.12)$，

$$u_t=r u_{t-1}+(1-r)\bar y_{t-1},\quad y_{it}=z_{it}+J u_t,\quad x_{it}=y_{it}+\sqrt{v}g_t.$$

$x$ 是标准化放电波动，允许负值。局部反馈作用于 $y$，全局信号加到观测端。模型没有让全局信号通过局部环路放大，也没有显式的振荡项。$J$ 同时改变局部集体模态的振幅和时间常数。单元数与两个滤波时间是固定假设，不能从这次结果推断它们的生理值。

对 $\sqrt N(\bar z_t,u_t)^T$，转移矩阵 $F$ 的两行为 $(a,0)$ 和 $(1-r,r+(1-r)J)$。平稳协方差 $S$ 由离散 Lyapunov 方程求得，创新协方差为 $\mathrm{diag}(1-a^2,0)$。令 $h=(1,J)$，$P_k=h F^k S h^T$。其余正交方向保留单元自记忆。随机抽取 $m$ 个单元的平均信号的期望协方差为

$$C_m(k)=a^k/m+(P_k-a^k)/N+v\phi^k.$$

按每个 20 秒块构造 $C_m$ 的 Toeplitz 矩阵。令 $H_w$ 分别扣除不重叠的 500 或 50 个箱的均值。对 $H_w C_m H_w$ 的循环对角线取均值给出 $c_w$，保留原 20 秒块内首尾环接。向 MATLAB 传 $\gamma_k=(1-1/(500n))c_w(k)/c_w(0)$，$n$ 是块数。沿用原研究的期望子集矩及方差归一。原始样本以 FFT 得到单元自协方差与不同单元间协方差，推算任意 $m$ 的期望。灵活对照对这些标准化矩做训练动物平均，允许使用两个窗口。它按目标 $m$ 外推，可能超过个别训练场的单元数，送入的每个十阶矩阵均检查正定性。

按方案用首选场的 20 秒矩估计参数。全局方差由滞后交叉协方差的非负最小二乘给出，区内正交方向估计单元记忆，再拟合区内异单元项。全局项依赖两区等负荷、无其他区际通路的假设。改变假设可以改变参数解释。把两个脑区的训练矩合并再估参得到 tie_area，把两个状态的训练矩合并再估参得到 tie_state。noG、noJ、noA 逐项清零，其他值保持不变。

## 复算顺序

1. 在仓库根目录检查 [输入清单](results/inputs.json) 的 SHA-256。将这些文件按文件名平铺到 Colab 空目录，sessions.json 改名为 expected.json，再放入本目录的五个云端脚本。运行 `python fetch.py` 后用 `cmp expected.json sessions.json` 对照。运行 `python external.py`。原始数据来自 [000003](https://dandiarchive.org/dandiset/000003/0.261122.2143)、[001695](https://dandiarchive.org/dandiset/001695/0.260319.2023)、[001880](https://dandiarchive.org/dandiset/001880/0.261007.1849)。核对 DANDI 提供的版本和资产摘要后仅读取所需字段，不对整份 NWB 重新求哈希。见 [单区清单与计数摘要](results/external.json)。
2. 运行 `python model.py`，用模拟对照两种投影，核对已知参数恢复。通过后运行 `python triad.py`。保存 [参数](results/params.csv)、[设计表](results/design.csv) 和 [去重的协方差](results/triad.json)。重复的拟合输入复用同一个 ID，分析单元仍由设计表指定。只有训练均值基准使用训练鼠距离，其余预测都在读出本次距离之前固定。保存的旧拟合表只供回放核查。
3. 按 [工作流](../../.github/workflows/dynamics-atlas.yml) 的标签 `matlab-dynamics-atlas-native-pair-triad-38e43ca` 触发 [Actions 51799790801](https://github.com/Lifescience-Lyyyyyy/Criticality-in-Sleep/actions/runs/51799790801)。复用 [矩入口](../criticality_dynamics_atlas/fit_native_d2.m) 和 [Sooter 工具包](https://github.com/sam-sooter/prox_crit_toolkit/tree/f26c782dca3b1c9ab18cc92c6449591c44e0d507)。R2024b，β = 2，五阶和十阶 Yule–Walker。核对时间序列入口与矩入口的一致性。将拟合产物保存为仓库根目录的 matlab.zip。新作业须在 [回执](results/triad_receipt.json) 更新 id、commit、artifact_id 和 digest。审计时校验文件摘要、MATLAB 版本、工具包提交、系数、稳定性、创新方差和优化退出状态。矩不能唯一确定残差序列，残差栏为空。

```bash
PYTHONPATH=research/method_extension python -c "from pathlib import Path as P; from audit import verified; verified('triad',P('matlab.zip'),P('research/three_model/results'))"
```

4. 核对 [拟合表](results/triad_fits.csv) 中的 224 个旧端点距离与 dg_ca3_rem 的 111、sleep_drift 的 2 一致（容差 10⁻⁵）。把核验后的回执、拟合表传回 Colab，运行 `python score.py`。取回 animals、[effects](results/effects.csv)、errors、[lags](results/lags.csv) 四张 CSV 到 results。另运行 `python diagnose.py`，取回 [interaction.csv](results/interaction.csv)，它按动物列出状态与窗口的交互和放电相关曲线的回升。在仓库运行 `python research/three_model/checks.py` 与 `python research/three_model/figure.py`，核对留出关系、旧端点、预测、基准和汇总，生成图表。

每只鼠先在同一队列、同一脑区、同一状态和同一窗口内平均各场距离，再计算变化和误差。距离误差对状态、窗口及可用脑区等权。窗口误差和状态误差分别在另一维与可用脑区上等权。最后对动物等权。表中 state 一行表示 REM 减 NREM，shift 表示 2 秒减 20 秒，gap 表示 DG 减 CA3。gain 是训练均值基准 MAE 减相应模型 MAE，wins 是误差更低的动物数。lags 是十阶输入曲线的动物均值，rebound 为第 3、4 阶平均值减第 2 阶，只用于描述曲线形状。
