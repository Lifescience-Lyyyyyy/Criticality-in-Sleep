# 皮层参照与 DG 单源模型复核

[中文结果](REPORT_zh.md) · [预定问题](protocol.md) · [上轮参照检验](../slow_reference/REPORT_zh.md)

## 顺序与环境

本轮起点 52ea56e。84b11cd 锁定主分析，f7397c9 增补按电极杆分群复核。计算在 Colab CPU 执行。Python 3.13.18，NumPy 2.4.6，SciPy 1.16.3，pandas 2.2.3，h5py 3.14.0，remfile 0.1.16。读公开补充表另用 openpyxl。沿用前期 MATLAB R2024b 的距离结果，这里没有新拟合 $d_2$。

1. 从仓库根目录运行 `python research/slow_reference/checks.py`。核对 [inputs.json](results/inputs.json) 后，把其中的文件及本目录 Python 脚本按文件名置于全新的临时目录。保持单线程 BLAS，使用下方顺序。前期同名 results 子目录不能直接覆盖。
2. 执行 `catalog.py`、`catalogmeta.py`、`audit.py`、`sites.py`、`elife.py` 可重新检索在线资料。前两步的检索结果会随 DANDI 更新。按本轮冻结数据复算时直接使用 [audit.json](results/audit.json) 和 [sites.json](results/sites.json)。000213、000003 和 001695 的版本由 [survey.py](../paired_regions/survey.py) 锁定。CRCNS 和 Oxford 的外部说明见报告。
3. 在云端工作目录运行下列命令。各步核对成功再启动下一步，私有原始数据不进入仓库。公开 NWB 按列或压缩块读取，网络中断后相同运行时可以复用已完成的场次。禁止混用其他版本缓存。

```bash
export OPENBLAS_NUM_THREADS=1
python populations.py
python cingulate.py
python single.py
python controls.py
```

4. 取回 [counts.json](results/counts.json)、[contacts.json](results/contacts.json) 和本轮新增 CSV。按本目录结构归位，运行 `python checks.py` 再执行 `python figure.py`。实验脚本、诊断、版本、SHA-256 和复算日志归入项目私有 Drive 的 run_logs/cortical_reference。

## 数据与计算

- `counts.json` 记录资产、区域、单元数、时间块数、来源及计数数组摘要。000003 沿用 [reserved.json](../slow_gain/results/reserved.json) 中的时间，以 [reference.json](../slow_reference/results/reference.json) 为入组清单。001695 复用 [pairs.json](../shared_rate/results/pairs.json) 的同步时段与摘要。000213 的原始 NREM 块起点和皮层位置见 sites.json，另用同规则 Wake 块核对分期与慢波功率方向。
- 20 秒内依次分四个 5 秒窗，去掉各信号块均值。间隔检验取各窗起始和末尾 2 秒，分别在四个位置去均值。参照与目标严格同段。跨群相关以留出数据实配减去每个测试折内错开半折的值。相比之下，wrong 条件是把参照按场错开一半块数。两种错配用途不同。
- [control_sessions.csv](results/control_sessions.csv) 和 [control_animals.csv](results/control_animals.csv) 按场和动物记录。r2 是相对块内零偏差的群体率留出解释率。same 和 gap 是上述两种跨群相关差。每场目标随机分半 32 次。ref1 与 ref2 是两皮层参照对相应特征的实配相关，null 后缀是错配。前扣带依次取相对和对数绝对功率，皮层单元依次取群体率及对数变换后的慢波频带功率。皮层单元使用固定随机划分的两半，both 从全体重算特征。组间样本不合并。
- [single_sessions.csv](results/single_sessions.csv) 给出 DG 两组与 CA3 两组的统计量，使用同一原始分组读出，不从带噪 CA3 估计量反推局部方差。给四组分别记 D1、D2、C1、C2，r 表示按场尺度归一的共同波动。within 为 r(D1,D2) 与 r(C1,C2) 之积。between 为 r(D1,C1) × r(D2,C2) 和 r(D1,C2) × r(D2,C1) 两个乘积的平均。delta 为前者减后者。每个乘积取三段中不同段的六个有序组合再平均。pooled 为同场直接乘积的差。间隔版本先平均两个时间方向，以前后段方差的平均定尺度。anchor 复现上一轮仅控制 CA3 的跨群相关，不参与乘积。
- [single_animals.csv](results/single_animals.csv)、[single.csv](results/single.csv) 分别为动物和组评分。[site_animals.csv](results/site_animals.csv) 给出分杆复核。lo 与 hi 是逐一去鼠均值范围。p 由穷举动物符号翻转计算。主结果只有同窗 5 秒单源检验，日期子组有重叠，附加指标用于诊断。
- 事后在同一批单元上运行 `python matched.py`、`python contribution.py`，复核按杆分群与同时控制更多参照的增量。结果见 [matched_sessions.csv](results/matched_sessions.csv)、[localization.csv](results/localization.csv) 和 [added.csv](results/added.csv)。后两步在 checks.py 之前执行。
