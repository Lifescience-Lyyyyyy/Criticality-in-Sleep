# OFF memory | 独立单元检验

[研究结果与局限](REPORT_zh.md) · [运行方案](protocol.md) · [汇总表](results/summary.csv) · [逐记录与动物](results/subjects.csv)

主要分析在 Colab CPU 运行。MATLAB 输入只含分段群体计数的相关统计和诊断。GitHub Actions 使用 [R2024b 固定工具箱流程](../../.github/workflows/dynamics-atlas.yml) 的 [运行 51751775921](https://github.com/Lifescience-Lyyyyyy/Criticality-in-Sleep/actions/runs/51751775921)，输入提交 `5edd570`。原始录音、逐单元矩阵和匹配事件时间表均不写入 Git 或 Actions 产物。

## 从已发表格复查

从仓库根目录运行。用 Python 3.12、NumPy、SciPy 和 Matplotlib。复算不需要远程运行时。

```bash
A=research/off_memory
PYTHONPATH="$A" python -c 'import events; events.check()'
python "$A/summarize_off.py"
python "$A/plot.py"
```

若有 [MATLAB 收据](results/off_receipt.json) 对应的原始 `dynamics-atlas-fits` 下载包，可先执行 `python research/off_memory/summarize_off.py /path/to/off.zip`。脚本复用[已有核验逻辑](../method_extension/audit.py)，检查原始包 SHA-256、输入摘要、提交、运行号、MATLAB 和工具箱版本、时长、两阶系数、求解状态，并回放可重叠的历史 d₂。使用新标签运行时，另存新运行收据。原始包经重新压缩会改变摘要。

## 从源数据复现

在 Colab CPU 的同一工作目录内放入本目录的 Python 脚本及以下依赖。主分析使用 Python 3.13、NumPy 2.4.6、SciPy 1.16.3，NWB 读取还需 h5py 和 remfile 0.1.16。每一步通过协议中的核验才进入下一步。

1. 复制 [V1 清单](../../manifests/mouse-preparation.json) 和 [上轮结果目录](../neuron_rnn_criticality/results/) 中的 `v1_counts.json.gz` 和 `v1check_counts.json.gz`。执行 `python verify.py` 获取并核对原始单元数据，接着 `python events.py`。保留 `matched.npz` 在私有工作目录中。每行按种子、方向、段号、前计数、事后计数、对照事后计数、事件内计数、对照内计数、持续箱数、事件起点、对照起点排列。
2. 复制[图谱目录](../criticality_dynamics_atlas/)的 `colab_extract.py`、`metrics.py`、`native_d2_input.json` 和其 results 下的两个 `*-unit-windows-receipt.json.gz`。执行 `python replay.py`。仅取固定 NWB 单元列，核对档案摘要、总放电数及每份单元矩阵的 SHA-256。输入清单逐项保留 DANDI 版本、资产 ID、单元集合和时间区间。输出的 `verified.zip` 只做私有存档。
3. 补充双态队列取自已固定的历史输入。使用 `git show 56952e69678cbc732b438c463cee25eaf40f570d:data/fixtures/phase10/phase10_input.mat > extra.mat` 获取文件并放进工作目录，脚本检查摘要。执行 `python extend.py`。重放历史 40 ms 输入时，用源数据集、区域、动物、场次、上下文及状态联合索引。相同动物的 PRE 和 POST 不作为两只动物。
4. 复制 [method_extension](../method_extension/) 的 `prepare.py`、`model.py`。运行 `python calibrate.py` 检查固定事件的延迟读出与模拟校准。固定事件要求两侧所有延迟均在片段内。模型中群体计数按 0.5 的概率拆分，两路在给定强度时独立。
5. 将 `off.json` 和对应小型汇总 JSON 放回本目录的 results 下。输入形如 `matlab-dynamics-atlas-native-off-<唯一标识>` 的标签推送后触发[原生矩流程](../criticality_dynamics_atlas/fit_native_d2.m)。原始 Yule–Walker 时序入口与统计量入口在同一任务中先做等价性核对。新输入保留了全局均值和样本方差，滞后只使用同段内的样本对。图表的 ρ 则在每个连续段内单独去均值。
6. 状态扩展后，执行 `python alignment.py`。脚本会先核对 90 条原始状态的静默率和 200 ms 相关，再计算独立循环移位。把 `alignment.json` 放回 results，按上节重建表图。

## 读表

- `primary.json`、`states.json` 保留每一技术方向及其可测性。per_min 是检测组事件数除以总分钟数，包含未能找到对照的事件。ratio 是测量组事件内部总计数除以对应对照内部总计数。
- `subjects.csv` 先在同一场次和上下文内配对，之后汇总到动物。V1 的 subject 只是场次标识。summary 中面板 three 与 two 的样本有重合，不独立相加。缺失的事件相关没有被填成零。
- 汇总结果中的 d5 与 d10 分别是同一个 d₂ 在两个 AR 阶数下的值，单位均为 bits/s。状态差按表中标注先后顺序相减。delta 表示跨事件与对照的相关差。模型模拟的 n 仅指蒙特卡洛重复。
