# Shared and within-unit timescales

[中文研究报告](REPORT_zh.md) · [留出方案与判断规则](protocol.md) · [上一轮同步与持续性](../synchrony_persistence/REPORT_zh.md)

## 重建评分与图

在仓库根目录使用 Python 3.12 或 3.13。评分需要 NumPy，画图增加 Matplotlib。单元检查复用上轮的加载器，还要安装 SciPy、h5py、remfile。无需原始放电文件。

```bash
A=research/shared_timescales
python "$A/checks.py"
python "$A/score.py"
python "$A/pairing.py"
python "$A/figure.py"
```

[评分输入摘要](results/score_inputs.json)包含脚本和来自三轮实验的输入路径及 SHA-256。前轮原始群体距离见 [off_fits.csv](../off_memory/results/off_fits.csv)。源距离或训练参数有更新时，须对应更新本轮收据。

## 重建云端流程

1. **Colab 复原。** 依照[前轮复现说明](../synchrony_persistence/README.md)的第二批准备扁平工作目录。需要本目录 extract.py，前轮 transfer.py、results/transfer.json，[off_memory](../off_memory/) 的 verify.py、events.py、extend.py、results/off.json 和 results/v1_sources.json，[小鼠清单](../../manifests/mouse-preparation.json)，[V1 的](../neuron_rnn_criticality/results/) v1_counts.json.gz 与 v1check_counts.json.gz，[图谱](../criticality_dynamics_atlas/)的 metrics.py、colab_extract.py 及 results 中两个 *-unit-windows-receipt.json.gz，另需 [prepare.py](../method_extension/prepare.py)。保留一份 v1_sources.json。运行 `python verify.py` 后与保留的版本逐字节比较。运行 `python extract.py`。数据文件仅进入云端临时区，产出[三项汇总](results/components.json)。这次复原使用 Python 3.13.18、NumPy 2.4.6、SciPy 1.16.3、h5py 3.14.0、remfile 0.1.16。
2. **Colab 留出预测。** 用 forecast.py、components.json、prepare.py 和 metrics.py，运行 `python forecast.py`。预测时无需距离。核对输入摘要和 Toeplitz 正定性后，将 [parts.json](results/parts.json) 放入本目录的 results。18 条无校准记录分别来自三个区域、三个状态和两种模型。360 条清醒校准记录来自 30 个单位、两个睡眠状态和六个模型。
3. **GitHub Actions 求解。** [工作流](../../.github/workflows/dynamics-atlas.yml) 接受 `matlab-dynamics-atlas-native-parts-<后缀>` 标签。固定 [MATLAB 入口](../criticality_dynamics_atlas/fit_native_d2.m)和工具箱提交 `f26c782dca3b1c9ab18cc92c6449591c44e0d507`。Yule–Walker、β=2、40 ms、AR(5/10)。保留 [拟合表](results/parts_fits.csv)与[收据](results/parts_receipt.json)。首个任务拉取仓库等待较久，精简拉取后重试，两个任务使用相同输入。用精简拉取的产物评分，首次运行仅用于[逐项核对](results/repeat.json)。
4. **评分与核验。** 以仓库相对路径将 score_inputs.json 列出的九个文件放入 Colab。运行 `python research/shared_timescales/score.py` 和同目录的 `pairing.py` 后保存生成的八张表。云端执行笔记本、阶段输入压缩包、原始求解产物、校验清单和日志存入项目私有 Drive。图形使用核验后的评分表生成。

| 任务 | 提交 | 输入 SHA-256 |
|---|---|---|
| [首次运行 51757571348](https://github.com/Lifescience-Lyyyyyy/Criticality-in-Sleep/actions/runs/51757571348) | `284c9c2` | `ea8b098134a1206deffce98c5039f9d9cf7b60f077b79adf73e51f8dd49cdaaf` |
| [精简拉取 51758271645](https://github.com/Lifescience-Lyyyyyy/Criticality-in-Sleep/actions/runs/51758271645) | `d13cdaf` | 同上 |

用私有存档中未经重新打包的第二个 Actions 文件可以重建拟合表。以下命令核对版本、输入、产物、AR 系数、模型稳定性和求解状态。

```bash
PYTHONPATH=research/method_extension python - <<'PY'
from pathlib import Path
from audit import verified
_, values = verified("parts", Path("parts.zip"), Path("research/shared_timescales/results"))
assert len(values) == 756 and all(v is not None for v in values.values())
PY
```

## 输出索引

- [逐区域与状态评分](results/state_scores.csv)的 obs 与 pred 为距离均值。mae 对逐个单位的绝对误差取均值。lag_mae 对十个滞后逐一取绝对误差后求平均，bias200 是组均预测减实测。只有距离均值的基线不预测相关，相关项留空。
- [跨区评分](results/scores.csv)的 three 为三态，sleep 仅对两种睡眠评分。direction 和 within25 统计[六个主要状态差](results/contrasts.csv)，无校准模型均用预测 Wake，校准模型用实测 Wake。所有结果均为整区留出。
- [配对误差](results/paired.csv)按名称顺序做前者减后者，负值表示前者误差较低。factorized 与 template 在全部三态的比较只出现一次，split 各项对照都用睡眠子集。
- [时间分解](results/diagnostics.csv)中 own 为同单元，cross 为跨单元，between 为片段间。gain 是分项清醒校正权重。mean200 为相对总方差的贡献，normalized200 以该项的零滞后作分母。B 对每个滞后相同。
- [200 ms 状态差分解](results/contributions.csv)给出同批记录的配对差和探索性区间。sum 是三项之和，cross_minus_own 是跨单元贡献变化减同单元贡献变化。
- [清醒记录配对对照](results/pairing.csv)在区域和分期内，对比该单位自己的清醒校正与逐一换入同区其他单位的清醒校正。报告所有错配的平均误差，不视作额外独立样本。
- [敏感性分析](results/sensitivity.csv) 在三种清醒校准方案的测试记录中同步排除首次求解标记异常的一只动物，未重新估计参数。
