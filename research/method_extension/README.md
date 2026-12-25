# Gaussian AR distance under sleep-like dynamics

[中文研究报告](REPORT_zh.md) · [分阶段协议与参数](protocol.md) · [上游 V1 和 Bugnon 记录来源](../neuron_rnn_criticality/REPORT_zh.md)

研究使用 Colab CPU 生成控制过程与群体计数，在 GitHub Actions 上由 R2024b 求解，在 WSL 中核验、配对及绘图。仅复算表图需要 Python 3.12、NumPy、SciPy、Matplotlib。所有命令从仓库根目录运行。

## 快速复查

```bash
python research/method_extension/plot.py
```

图与模型汇总从已提交的相关向量、逐条拟合和低活动段统计量重建，不需要 MATLAB 即可查看。完整核验还需使用以下三个原始 Actions 压缩包。每个收据包含运行提交、文件摘要、MATLAB 版本、工具箱提交和最大 AR 系数误差。

| 阶段 | 输入数 | Actions 运行 | 运行标签 | 核验收据 |
|---|---:|---|---|---|
| method | 823 | [51725523250](https://github.com/Lifescience-Lyyyyyy/Criticality-in-Sleep/actions/runs/51725523250) | `matlab-dynamics-atlas-native-method-2e9005c` | [JSON](results/method_receipt.json) |
| model | 360 | [51726716482](https://github.com/Lifescience-Lyyyyyy/Criticality-in-Sleep/actions/runs/51726716482) | `matlab-dynamics-atlas-native-model-0b02191` | [JSON](results/model_receipt.json) |
| partial | 80 | [51727492301](https://github.com/Lifescience-Lyyyyyy/Criticality-in-Sleep/actions/runs/51727492301) | `matlab-dynamics-atlas-native-partial-9ef70f9` | [JSON](results/partial_receipt.json) |

```bash
A=research/method_extension
python "$A/audit.py" method /path/to/method.zip
python "$A/audit.py" model /path/to/model.zip
python "$A/audit.py" partial /path/to/partial.zip
python "$A/plot.py"
```

这里的三个 zip 是相应运行的原始 `dynamics-atlas-fits` 下载件，分别改名以便区分。Drive 的每个私有归档在 `run/` 下包含对应下载件。摘要按原始字节核验，不能把解压后重新打包的文件当成同一个下载件。重新发起独立运行时使用新的运行号、提交、artifact_id 和带 sha256 前缀的 digest 创建独立收据，保留原收据。

## 上游重建

每阶段单独运行，先核验当前阶段再进入下一阶段。将下列依赖复制到同一 Colab 工作目录，使用 NumPy 与 SciPy。

- 来自本目录的 `prepare.py`、`model.py`、`partial.py`，以及 [metrics.py](../criticality_dynamics_atlas/metrics.py)。
- 已核验的 [v1_counts.json.gz](../neuron_rnn_criticality/results/v1_counts.json.gz) 和 [v1check_counts.json.gz](../neuron_rnn_criticality/results/v1check_counts.json.gz)，均为上游已整理的群体计数。输入 SHA-256 固定在 `prepare.SOURCES`。

| 脚本 | 放回本目录 results/ 的输出 | 做什么 |
|---|---|---|
| `python prepare.py` | method.json | 540 个经验或已有模型变换、280 个合成序列、3 个精确相关目标 |
| `python model.py` | model.json、flanks.json | 首轮消融与低计数段两侧相关 |
| `python partial.py` | partial.json、split.json | 一次探索性时长对照及按长短分组的相关 |

各脚本打印生成文件的 SHA-256。Colab 环境会更新，浮点或库版本差异可能改变最后几位。保存的输入文件是本次拟合的权威版本。若要重新运行 MATLAB，在有权限的项目或分支仓库将对应提交标记为 `matlab-dynamics-atlas-native-<阶段>-<唯一后缀>` 并推送该标签。普通手动调度走原图谱流程。参见[工作流](../../.github/workflows/dynamics-atlas.yml)。

[MATLAB 入口](../criticality_dynamics_atlas/fit_native_d2.m) 使用固定版本 Yule–Walker 的归一化约定。对单段 N 箱数据传入的相关为按有效对数归一化的样本自相关乘 (N−1)/N，理论目标直接传入解析相关。目标函数与求解器沿用原版，运行内先与原始时序入口比较 1、5、10 阶结果。拟合产物只含汇总参数和诊断。核验还会比较输入摘要、运行号、工具箱、AR 系数和时长，方法阶段另对照上轮 120 个原始距离。

## 读表

- `*_fits.csv` 的 id 对应同名 JSON 的 id，另按阶数区分。有效拟合和残差警告可以同时出现。理论目标不含残差。
- `controls.csv` 里 level 是平均距离，clean_target 是理论参考值。时间常数对照用各自的解析目标，添加慢输入和滤波用未扰动快过程作目标。mae 和 p90 是针对该目标的绝对误差均值与第 90 百分位。mean 是相对同长度高斯 240 ms 对照的配对差，与 mae 含义不同。
- `paired.csv` 先在单个状态内平均相位重复，`contrasts.csv` 再按会话或抽样汇总。Bugnon 三次抽样使用 median，不作动物推断。
- `dynamics.csv` 的 capped_share 是积分到 2 s 前尚未遇到非正相关的比例。模型对照见 `model_contrasts.csv` 与 `partial_contrasts.csv`。后者的基线统一为同批次 wake。区间针对配对差均值。
- `split_summary.csv` 的 overall 用全部合格窗口。short 和 long 限于两类均合格的窗口。median_difference 是先逐窗相减再取中位数。
