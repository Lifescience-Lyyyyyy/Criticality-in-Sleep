# 复算方法与文件说明

[中文研究报告](REPORT_zh.md) · [拟合前方案](protocol.md) · [原始配对选择](../paired_regions/REPORT_zh.md) · [之前的预测实验](../shared_rate/REPORT_zh.md)

起点 3575af1，方案与输入路由 b92fdcc，协方差代码及输入 25a13b5。计算环境为 Colab CPU，Python 3.13.18，NumPy 2.4.6，SciPy 1.16.3，pandas 2.2.3，h5py 3.14.0，remfile 0.1.16。用现有 GitHub Actions 和固定工具包完成拟合。脚本无随机抽样步骤。

## 操作顺序

1. 在仓库根目录核对 [inputs.json](results/inputs.json) 所列 SHA-256。按清单将输入平铺到云端的干净工作目录，把 sessions.json 重命名为 expected.json。加入本目录的 components.py 和 score.py。
2. 云端先运行 `python fetch.py`。读取 [DANDI 000003](https://dandiarchive.org/dandiset/000003/0.261122.2143) 的指定字段，核对发布的资产摘要、单元 ID 和旧协方差。这里没有重新下载完整 NWB 计算文件摘要。比对生成的 sessions.json 与 expected.json 须字节一致。然后运行 `python components.py`。它先枚举小样本检查解析错位和重排，再校验 112 个端点、组合闭合及十阶 Toeplitz 正定性。保存 [components.json](results/components.json) 和 [moments.csv](results/moments.csv)。原始计数不进 Git 或 Actions。
3. [工作流](../../.github/workflows/dynamics-atlas.yml) 的标签 `matlab-dynamics-atlas-native-pair-rateparts-25a13b5` 触发 [Actions 51795890913](https://github.com/Lifescience-Lyyyyyy/Criticality-in-Sleep/actions/runs/51795890913)。沿用 [fit_native_d2.m](../criticality_dynamics_atlas/fit_native_d2.m) 和 [Sooter 固定提交](https://github.com/sam-sooter/prox_crit_toolkit/tree/f26c782dca3b1c9ab18cc92c6449591c44e0d507)。R2024b，40 ms，β = 2，五阶和十阶 Yule–Walker。每个输入算两个阶数。原时间序列入口与矩入口在同一作业内核对。
4. 将原始 dynamics-atlas-fits 包保存在仓库根目录下的 matlab.zip。新作业先在 [回执](results/components_receipt.json) 更新 id、commit、artifact_id 和 digest。用下列命令校验并生成 [components_fits.csv](results/components_fits.csv)。审计包括包、输入、版本、系数、根、创新方差和优化器退出状态。模型矩不确定唯一的残差序列，残差字段为空不表示通过了高斯性或白噪声检验。

```bash
PYTHONPATH=research/method_extension python -c "from pathlib import Path as P; from audit import verified; verified('components',P('matlab.zip'),P('research/rate_parts/results'))"
```

5. 将通过校验的拟合表及回执置于第 2 步的云端目录。运行 `python score.py`。先逐个重放原始端点的 224 个距离，再使用两区的配对差值。取回结果表到 results。在仓库根目录运行 `python research/rate_parts/checks.py` 和 `python research/rate_parts/figure.py` 即可复核并绘图。

## 协方差层的对照

每个 20 秒块为 T = 500 个箱，每个 2 秒格有 L = 50 个箱。先逐单元在块内居中。在可用的 K 个单元上匹配 m 个单元的期望二阶矩，自项乘 m/K，异单元项乘 m(m−1)/[K(K−1)]。以下均在同一块内环形配对，最后对每个标准化滞后乘 1−1/(500n)，n 为该场每态块数。

**跨区项。** 每只测试鼠每个状态仅用其余 6 只首选场的平均跨区相关作为斜率。外区每个 2 秒格的群体均值乘斜率与目标区对外区的标准差比，同样减到每个目标单元。标准差取自当前场，未用目标鼠估计斜率。这是同时刻的投影。错配对照保持斜率和外区波形，在同场所有不同块配对上对协方差取期望。2 秒去均值把每格常量消掉，因此这一端点保持不变。两区间的传递延迟、单元增益不均和不在该投影上的共同输入都会留在残差中。

**格内重排。** 令 V 为总方差，B 为 2 秒均值的二阶矩，D 为相邻两格均值的平均乘积，包括最后一格和第一格。对每格内所有神经元使用相同的随机排列，各格排列互相独立。对滞后 k = 1,…,10，有

$$
M_k=(1-k/L)\left[B-\frac{V-B}{L-1}\right]+(k/L)D .
$$

第一项来自同格无放回配对，第二项来自跨格配对。对已做 2 秒去均值的端点，标准化后直接得到 −(1−k/L)/(L−1)。20 秒内完全可交换的标准化参照为 −1/(T−1)。参照在两区相同，差值为零。这里对矩取期望后拟合，不能等同于每次重排后拟合再取平均。

**超出短模型的慢分量。** 去除跨区投影后，分别对群体和匹配的单元自协方差用前 10 个滞后续推平稳 AR(10)，对 500 × 500 理论协方差左右做块居中投影，再把平均方差调回观测值。由理论矩阵求 B 和 D，再计算同样的 M。两种实测 M 减各自的理论 M，均除以去跨区后群体总方差。单元自项给出单元慢分量，群体超额减单元超额给出同区交叉慢分量。后者是差分定义，未单独拟合交叉项。AR 模型从短滞后估计，可能连带吸收更慢的相关。两项都不等于直接测得的神经元驱动。

**时间项。** 20 秒端点取去跨区后实测相关减可交换参照，再减两种超额慢分量。它包括短模型所能产生的部分及保留时间顺序带来的差别。2 秒端点取实测相关减格内重排参照。这样在相关层严格闭合。单独打乱格内顺序的对照可以检查上述定义对结果的影响。

## 结果字段

- m00 至 m15 用十进制掩码。1 为跨区共享项 shared，2 为单元自身慢项 unit，4 为同区交叉慢项 local，8 为时间项 time。m15 和 two 分别是原始 20 秒和 2 秒端点。20 秒有 16 种组合，2 秒端点只取决于时间项开关。每个组合只拟合一次，按 24 种加入顺序平均边际变化，不重复计入交互。
- shuffle2 和 intact_shuffle 为 2 秒格内重排后的两个端点。shuffle20 在重排前先减跨区项，wrong 为错配外区，short_only 取短模型格内重排，order_only 在 20 秒可交换参照上只加去跨区后的实测格内顺序效应。
- [逐区端点](results/endpoints.csv) 和 [区域均值](results/regions.csv) 的 d20、d2 分别指去均值范围 20 秒和 2 秒下的距离。对应 [逐鼠差值](results/animals.csv) 及 [差值均值](results/summary.csv) 中相同列为 DG 减 CA3。observed 表示 d2 − d20。twenty_ 和 two_ 前缀分别对应该窗口的平均归因，未加前缀表示两窗口归因之差。without_ 是单独去掉一项的结果，drop_ 是实测减该结果。两类归因不必同号。no_slow 只留时间项，no_extra 保留跨区和时间项。[检验及留一范围](results/stats.csv) 中留一仅移除最终动物值，不重训其他折。

## 追加的半群复核

见[追加方案](recheck.md)。在第 2 步原云端环境按 [recheck_inputs.json](results/recheck_inputs.json) 补充原始程序和记录，执行 `python peercheck.py`。复用原拆分及相位对照的随机数消耗，确保每次抽中的单元完全相同。每次用互不重叠的两半群体交换职责，按 12 次拆分和两种角色对矩取平均。检查原 [held.py](../nrem_waves/held.py) 的 56 个半群端点，然后用相同工作流和标签 `matlab-dynamics-atlas-native-pair-rateparts-peer-34a677e` 运行 [Actions 51797291081](https://github.com/Lifescience-Lyyyyyy/Criticality-in-Sleep/actions/runs/51797291081)。按第 4 步将批次名换成 peercheck，另用该次的包及[回执](results/peercheck_receipt.json)。将审计表和回执送回云端后运行 `python peer_score.py`。每轮只在上一轮重放和求解均通过后继续。

本轮 local 表示以同区独立半群拟合，other 用全部外区，joint 联合拟合。matched 和 equal 分别表示等量外区和两组等量联合预测。将 joint 相对 other 的增量整体换到其他块，同样对错配取期望，形成 wrong。R² 在每场全部拆分上按两秒偏差的均方误差求出。每场先归一化，再用其余六只首选场平均二阶矩求最小二乘系数。联合模型重新估计两项系数。不能用这些拟合区分共同外源驱动和脑区内相互作用。

[功能测试](synthetic.py) 用固定种子 47220 向白噪声分别加入同步外区、独立单元、同区及短时 AR(1) 成分。四个单因素例子在十个滞后的欧氏范数上均由预期项主导。测试允许交叉影响，仅校验计算路径，不验证神经机制。原始输出见 [synthetic.csv](results/synthetic.csv)。
