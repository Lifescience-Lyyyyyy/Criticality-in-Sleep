# Paired regional dynamics

[中文报告](REPORT_zh.md) · [主方案](protocol.md) · [跨日补充方案](repeat.md)

## 复现路径

使用仓库根目录起算的路径。数据准备与评分在 Colab CPU 运行，MATLAB 在 GitHub Actions 运行。只需网络读取公开 NWB 的索引、分期、单元与放电列，不向 Git 或 Actions 上传原始放电。下载字节由 DANDI 版本、资产 ID 与元数据声明的 SHA-256 标识。分段读取没有对整份 NWB 重算哈希。代码与汇总文件的 SHA-256 在本地和云端核对。

1. 在单独的 Colab 工作目录放入本目录的 Python 脚本、[metrics.py](../criticality_dynamics_atlas/metrics.py)、[小鼠解剖审计](../../results/phase10/audit/000056.json) 和[大鼠窗口清单](../criticality_dynamics_atlas/results/phase8-unit-windows-receipt.json.gz)。后两项保留原文件名。环境为 Python 3.13.18，NumPy 2.4.6，SciPy 1.16.3，h5py 3.14.0，remfile 0.1.16。评分另需 pandas。[准备输入摘要](results/inputs.json)
2. 执行 `python screen.py`，或复制 [screen.json](results/screen.json) 复用已核查的版本与筛选。再执行 `python prepare.py`。脚本验证期望协方差与穷举子集的结果一致，检查配对、正定性和模型分解，生成 [sources.json](results/sources.json) 及 [pair.json](results/pair.json)。前者给出每只动物的文件、区域单元 ID 及三态块起点，后者为 MATLAB 输入。`survey.py` 可选，探索性抽查要在另一个目录运行，以免与旧审计文件同名。
3. 使用[既有工作流](../../.github/workflows/dynamics-atlas.yml)和 [MATLAB 入口](../criticality_dynamics_atlas/fit_native_d2.m)。主分析标签 `matlab-dynamics-atlas-native-pair-24b9b3e` 对应 [Actions 51763901531](https://github.com/Lifescience-Lyyyyyy/Criticality-in-Sleep/actions/runs/51763901531)。下载 dynamics-atlas-fits 产物原包，核对 [receipt](results/pair_receipt.json) 中的运行、提交和 SHA-256。在仓库根目录运行下列校验。新运行先将新作业的 id、commit、artifact_id、digest 写到对应 receipt。项目私有归档另存原包与求解器记录。

```bash
PYTHONPATH=research/method_extension python -c "from pathlib import Path as P; from audit import verified; verified('pair',P('pair.zip'),P('research/paired_regions/results'))"
```

4. 将 [MATLAB 估计值](results/pair_fits.csv) 放回包含 pair.json 和 score.py 的 Colab 目录，执行 `python score.py`。程序按动物重新构建训练集，逐个核对预测，输出 features、components、effects、tests、errors 与 scores 六张 CSV。[评分输入摘要](results/score_inputs.json)
5. 跨日复核使用相同的准备目录，执行 `python repeat.py`。只估计另一天的两态观测，沿用原有预测。[跨日运行 51764882439](https://github.com/Lifescience-Lyyyyyy/Criticality-in-Sleep/actions/runs/51764882439) 使用标签 `matlab-dynamics-atlas-native-pair-repeat-3e121d3`。[跨日校验记录](results/repeat_receipt.json) 与[输入清单](results/repeat_score_inputs.json)。以 repeat 代替上一步校验中的 pair 文件前缀。在评分目录加入 repeat.json、repeat_fits.csv 并执行 `python score_repeat.py`。
6. 将结果放在本目录的 results 下，执行 `python checks.py` 验证，执行 `python figure.py` 重绘。绘图需要 Matplotlib。

## 表中字段

- `matched` 为等单元数的期望协方差估计，`full` 使用全部单元，`half` 在匹配基础上取第 1、3、5…块。真实窗口输入乘以 $(1-1/N)$ 模拟样本标准差，评分时还原总体矩。模型曲线的 bins 为 0，只表示没有对应的实测时长。期望矩没有唯一残差时间序列，未将缺少残差诊断解释为通过高斯性检验。
- `d5` 和 `d10` 都是 $d_2$，分别使用 AR(5)、AR(10)，单位 bits/s。`rho40` 到 `rho400` 是各滞后群体计数相关，`rebound` 为 120 ms 减 80 ms 的相关。
- `shared` 是每态共享模板，`stable` 加入跨态区域项，`interaction` 再加入交互。`nrem_only` 与 `split` 是目标区等时间预算的两种选择。训练动物参考区的资料不计入目标区预算。`sleep` 等权平均两态误差，`change` 衡量 REM−NREM 差值的误差。`curve` 是十个滞后的平均绝对误差。
- [分解](results/components.csv) 给出队列平均参数，[对比](results/effects.csv) 给出每只动物的两种对比。每个配对名的前区减后区，稳定差等于前区偏移的两倍，交互差等于前区 REM 交互项的四倍。
