# 门区慢波参照与跨神经元群体验证

[结果与解释](REPORT_zh.md) · [主方案](protocol.md) · [查看结果后追加的时间对齐检查](alignment.md) · [论文进度](../../reports/32_manuscript_status.md)

## 复算顺序

主分析锁定于 0b5a575，分段控制方案见 fa67efa，独立分段场电位方案见 1feb076。全量数据经云端 CPU 流式读取，仅保存摘要和小型统计表。无需 GPU，无新 MATLAB 估计。对照上轮 d₂ 的模型结果时使用[原有 R2024b 结果](../slow_gain/README.md)。

1. 在仓库根目录用已配置好的 Python 运行 `python research/slow_gain/checks.py`，核验预留时段和模型锚点。按 [inputs.json](results/inputs.json) 的仓库相对路径及 SHA-256 核验上游文件，将这些文件及本目录的 extractref.py、response.py、score.py、aligned.py、fields.py 按文件名放入一个新的 Colab 工作目录。上游固定清单保留了 NWB 资产版本、摘要、时间及计数摘要。运行环境为 Python 3.13.18、NumPy 2.4.6、SciPy 1.16.3、pandas 2.2.3、h5py 3.14.0、remfile 0.1.16。访问公开的 DANDI 数据需要网络。
2. 在该临时目录按下列顺序执行，每步检查成功后再继续。首次提取按作者通道读取约 12.4 GB 压缩数据块，末步再读一次，用首次波形摘要检查。中断可在原运行时内复用完成的场次。不得将其他版本的缓存混入工作目录。

```bash
export OPENBLAS_NUM_THREADS=1
python extractref.py
python response.py
python score.py
python aligned.py
python fields.py
```

3. 取回 reference.json 和以下统计表。将小文件放到本目录 results 下，运行 `python checks.py` 和 `python figure.py` 核对并制图。原始数据、按单元放电计数、分段波形及中间数组不进入 Git。分阶段日志、输入和结果摘要、运行笔记本与哈希回执存项目私有 Drive 的 run_logs/slow_reference。

## 数据字典

- [reference.json](results/reference.json) 有逐场状态、阵列杆号、参考通道和原始 20 秒信号摘要。时间和放电数组摘要见 [reserved.json](../slow_gain/results/reserved.json) 与 [pairs.json](../shared_rate/results/pairs.json)。
- [sessions.csv](results/sessions.csv)、[animals.csv](results/animals.csv)、[summary.csv](results/summary.csv) 分别按场次、动物与组汇总。reserve 表示原日期预留段，other 表示同鼠的其他日期，combined 表示每只动物所有合格场次等权，unstaged 只列无分期记录。原始与复核的动物有交叠。
- subset 列的 all、off_shank、separate 依次为全体、去参考杆、分杆分群。每个区用全部入选单元计算增益，用 per_group 个单元组成每个分群。separate 条件的增益仍用入选场次整区单元。
- reference 列的 relative 为相对慢波功率取负，absolute 为对数绝对慢波功率，opposite 为另一个脑区的群体率，joint 为主参照和另一区的联合模型。未分期组以 cortex 为主参照，联合模型还包括 CA1。hz 和 scaled 是第一列协变量的原始与归一化斜率，多变量模型中为偏斜率。r2 与 wrong_r2 是直接和错开参照的留出解释率。raw 无拟合，增益和解释率留空。
- r、null、net 为同窗相关、错配相关及两者之差。gap、gap_null、gap_net 为隔 1 秒读出。pos 是正向动物数，min 和 max 为留一鼠均值范围，p 为双侧符号翻转的描述性结果。原始记录不以单元、窗或随机分群为推断单位。
- [gains.csv](results/gains.csv) 比较每只鼠的归一化斜率，列出组平均之比与逐一去鼠范围。[aligned_sessions.csv](results/aligned_sessions.csv) 和 [aligned_animals.csv](results/aligned_animals.csv) 的 original 对应主检验 gap_net，segmented 仅控制另一脑区的分段群体率，joint 再加 5 秒主参照，both 再加 5 秒对数绝对功率，both_full 为这些特征对应的完整 5 秒读出。gap0 至 gap3 为两个 1 秒窗的间隔秒数，仅控制分段对侧区。
- [fields_sessions.csv](results/fields_sessions.csv) 与 [fields_animals.csv](results/fields_animals.csv) 每列都控制了同步 2 秒的另一脑区，relative、absolute 和 both 还控制相应的同步 2 秒场电位特征。读出均为相关减去错配。
