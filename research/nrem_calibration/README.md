# NREM calibration across recordings

[中文研究报告](REPORT_zh.md) · [事先写定的方案](protocol.md) · [上一轮共同波动分解](../shared_timescales/REPORT_zh.md)

## 复现

数据来自已有等时比较，无需重新下载原始放电。输入代码在 `907f087`，环境为 Colab CPU、Python 3.13.18、NumPy 2.4.6 和 SciPy 1.16.3。绘图另需 Matplotlib。评分脚本使用平铺的输入目录，避免向 Colab 传输整个仓库。

1. 准备空目录。放入本目录的 calibrate.py 和 checks.py、[components.json](../shared_timescales/results/components.json) 与 [off.json](../off_memory/results/off.json)。前者取队列、记录 ID 和分期，后者取非环形相关输入。运行 `python checks.py` 和 `python calibrate.py`，核对 [ncal.json](results/ncal.json) 的 SHA-256。此时不读实测距离。
2. 用该文件作为 [MATLAB 入口](../criticality_dynamics_atlas/fit_native_d2.m) 的输入。现有[工作流](../../.github/workflows/dynamics-atlas.yml) 用 `matlab-dynamics-atlas-native-ncal-<后缀>` 标签触发。固定工具箱提交 `f26c782dca3b1c9ab18cc92c6449591c44e0d507`。本次 [GitHub Actions 51760627902](https://github.com/Lifescience-Lyyyyyy/Criticality-in-Sleep/actions/runs/51760627902) 对应[收据](results/ncal_receipt.json)和[逐项拟合](results/ncal_fits.csv)。若使用同一份未经重打包的原始产物，在仓库根目录运行以下核验。新运行需写入自己的收据。

```bash
PYTHONPATH=research/method_extension python - <<'PY'
from pathlib import Path
from audit import verified
rows,values=verified("ncal",Path("ncal.zip"),Path("research/nrem_calibration/results"))
print(len(rows),len(values),[k for k,v in values.items() if v is None])
PY
```

3. 评分输入路径及摘要见 [score_inputs.json](results/score_inputs.json)。将清单中的七个文件用原文件名放入同一目录，在该目录执行 `python score.py`。六张输出表复制到本目录的 results。直接使用仓库中的评分表作图时在仓库根目录运行 `python research/nrem_calibration/figure.py`。

## 输出说明

- [覆盖率](results/coverage.csv)的 planned 和 valid 为计划组合数和全部对照均可用的组合数。tests 是测试单位与其可用校准组合的配对数，不作为独立样本量。拟合表中空白残差属于模型矩输入，没有与之配对的模拟时序。
- [逐单位](results/subjects.csv)、[分区](results/regional.csv)和[区域等权汇总](results/scores.csv)先在每个单位的各次预测中计算绝对误差，再逐级平均。因此 mae 通常不同于预测均值与实测均值之差的绝对值。change 是相对 base 的误差差，负值为改善。reduction_pct 是误差下降百分比，正值为改善。drop_min、drop_max 表示轮流删掉一个目标区单位后，三区等权平均误差差的最小值和最大值，固定其他两个区域的原始折。lag_mae 是十个相关的逐点平均绝对误差，max_bias200 是最差区域的 200 ms 组均绝对偏差。
- base 表示无校准模板。nrem 只用 NREM。rem 表示同态 REM 信息对照，其 NREM−REM 差值两侧分别用相应状态校准。source_d2 与 local_d2 为直接距离参照，分别用两个训练区的同状态等权均值与校准单位的同状态均值。local_d2 针对 REM 时使用了校准者 REM，不能充当 NREM 迁移结果。
- [解释性指标](results/features.csv)报告短时相关、200 ms 相关及 120 ms 相对 80 ms 的回升。[区域差异](results/geometry.csv)是按十个滞后归一的区域对内积。p 与 holm 对应三个等权汇总统计量的单侧置换检验，未对每个区域对单独检验。
