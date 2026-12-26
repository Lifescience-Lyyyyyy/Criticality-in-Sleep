# REM θ 分离与模型阶数

[结果与图](REPORT_zh.md) · [贡献和文献边界](CONTRIBUTIONS_zh.md) · [拟合前方案](protocol.md) · [上轮 REM 分型](../rem_substates/REPORT_zh.md) · [来源与校验码](results/inputs.json)

## 复算

1. 在仓库执行 `python research/rem_substates/checks.py`，按 inputs.json 复核并将输入以 basename 放入同一 Colab CPU 工作目录。将 rem_substates/results/distances.csv 单独改名为 phase_distances.csv，以免与 lag_decay 的同名文件冲突。环境为 Python 3.13.18、NumPy 2.4.6、SciPy 1.16.3、pandas 2.2.3、h5py 3.14.0 和 remfile 0.1.16。
2. 在该目录依次运行 [fields.py](../rem_substates/fields.py)、[detect.py](../rem_substates/detect.py)。核对 recovered.csv 和 occupancy.csv 与上轮完全一致。数据来自 [DANDI 000003](https://dandiarchive.org/dandiset/000003/0.261122.2143)，复用固定的时段、单元筛查和场电位通道。
3. 执行 [partition.py](partition.py)。[输入设计](results/windows_theta.csv)中 s、p 前缀分别复用 [space](../spatial_length/results/space_fits.csv) 和 [phase](../rem_substates/results/phase_fits.csv) 的原拟合。新曲线 t 加 8 条锚点构成 [theta.json](results/theta.json)。工作流 [.github/workflows/dynamics-atlas.yml](../../.github/workflows/dynamics-atlas.yml) 使用标签 `matlab-dynamics-atlas-native-pair-remtheta-*`，仅传入聚合自相关。固定 Sooter 工具包和 MATLAB R2024b，未更改求解器。
4. 以[原审计函数](../method_extension/audit.py)的 `verified("theta", artifact_path, results_path)` 核对工件、版本、时长、系数和有效性，另与 [16 个历史锚点](../three_model/results/triad_fits.csv) 对照。将 [theta_fits.csv](results/theta_fits.csv) 放回 Colab，执行 [scoretheta.py](scoretheta.py) 并保存结果。运行 `python research/rem_theta/checks.py` 和 `python research/rem_theta/figure.py` 复核和制图。完整日志及校验清单在私有 Drive 的 run_logs/rem_theta。

## 处理方法

- **raw** 为原始计数。**residual** 在每块内把 1,250 Hz 门区场电位用 5–12 Hz 四阶零相位滤波器处理。取 Hilbert 解析信号的单位相位向量，每 50 点平均到 40 毫秒。以实部、虚部作回归自变量，时间排序后在奇数块学系数、偶数块扣除预测，再交换。单元截距保留。**sham** 在每块上独立旋转相位后重做，随机种子 61704。**peak** 在匹配单元数下计算整场群体功率谱，按 0.35 Hz 标准差高斯平滑，在 4–5 和 10–11.5 Hz 肩区之间作对数功率线性插值。仅在 5–10 Hz 衰减高于该基线的部分，所有单元共享频点幅度系数。残差是连续值，不作裁零或取整。
- **locked** 为合并块后向原始相位基底回归的投影功率，是处理诊断。相邻训练折的误差可能相消。**band** 为群体 5–10 Hz 功率。**low** 为 0–5 Hz 开区间功率。**observed** 表示每块等权，**equal** 表示先把含事件与无检出块的协方差各取一半，再归一化。所有变换沿用原分组。每组至少 3 块，首日均有资格，55 号鼠第二日无 equal，仍可预测其整段结果。
- **measured** 使用实测滞后。**continued** 保留第 1–5 阶滞后，按五阶 Yule–Walker 递推第 6–10 阶。对于同一 W，embedding 为延拓十阶减五阶，additional 为实测十阶减延拓十阶。两项有符号差相加严格等于总差，绝对值不满足这条关系。extra_rms 是实测与延拓后五个归一化自协方差差异的均方根。
- **same** 以相同处理的后续 W 为预测目标。**original** 在目标日始终使用原始 W，仅首日特征变换。按另六只鼠的目标均值拟合截断到 0–1 的迁移系数。gain 为首日全块校准 MAE 减去首日等比例校准 MAE。日期先在动物内平均，动物等权。逐鼠剔除范围用于检查个别鼠影响。符号翻转检验为探索性描述。
- **合成对照** 使用总方差 1 的背景，白噪声占 60%，时间常数 0.16 和 1.8 秒的指数协方差分别占 25% 和 15%。另加相对背景 0%、5% 或 15% 的阻尼余弦协方差，频率 6、8、10 Hz，衰减时间 0.10、0.50 秒。对 500 箱协方差矩阵分别作 5 秒和 2 秒分段去均值，按 20 个 20 秒块的箱数校正。不使用动物数据拟合合成参数。

## 事后检查

主分析完成后在同一 Colab 目录运行 [exchange.py](exchange.py)。对 CA3 的原始和去锁相信号，分别交叉替换首日校准和目标端的阶数。按动物逐一删除后重新训练其余全部折。[swaps.csv](results/swaps.csv) 的 omit 为 none 表示未删鼠。该检查在看到主结果后追加，不作为独立验证。
