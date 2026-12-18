# Phase 7 复核与复现

## 目录与入口

研究基点为 `73ed4ba90bbb8a8e29783c764f40c194e11b6ce1`。训练环境和数据路径沿用 Phase 6，仓库根目录为 `/mnt/sda/ubuntu/lkx/papers/paper_fre1`。复核包按仓库相对路径排列，保留相关历史验证、测试及诊断记录。无需训练或读取原始特征就能复算各表。主脚本在 `scripts/`，配置在 `configs/convergence/phase7/G07.json`，本目录的 `reproduction/` 留有代码和配置副本。

从原始仓库根目录执行以下环境设置。离线复算也可在解压后的根目录执行，前提是具备相同 Python 环境。模型训练与前向依赖原服务器的硬编码数据路径、本地 BERT 缓存及原权重。

```bash
export PATH=/mnt/sda/ubuntu/anaconda3/envs/lkx_torch2.1/bin:$PATH
export HF_HOME="$PWD/data/hf_cache" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMPY_MADVISE_HUGEPAGE=0
q=results/convergence/phase7
sha256sum --quiet -c "$q/SHA256SUMS"
```

### 离线复算

下列命令从原始预测生成逐种子结果，重建汇总并独立核对，再生成图与报告。部分命令会写入同名文件，建议在复核包的独立副本中执行。定性解释保存在报告和假设表中。

```bash
python scripts/diagnose_phase7.py
python scripts/summarize_phase7.py
python scripts/phase7_spread.py
python scripts/verify_phase7.py
python scripts/phase7_figure.py
python scripts/report_phase7.py
```

### 原始训练和冻结流程

以下记录生产流程。只在原始基点配好历史数据和全部旧权重、Phase 7 结果目录为空时从头运行。已完成的远端实验只需离线复算。无需另行启动旧模型训练。

```bash
mkdir -p "$q"/{logs,checkpoints,val_runs,test_runs,predictions}
python scripts/check_phase7_inputs.py
CUDA_VISIBLE_DEVICES=0 python -u scripts/preflight_phase7.py
python -u scripts/run_phase7_train.py
bash scripts/evaluate_phase7.sh
```

1. `input_inventory.csv` 列出基点文件，`inputs.json` 记录三库数据校验、旧配置和原始记录哈希。Phase 6 清单的全量校验需要服务器上的基线目录。
2. `preflight.json` 包括真实批次的梯度、损失分解、前向与权重核验，并对 1111–1113 的第 1、23、45 轮检查缺失输入和打乱随机数状态。前向与梯度在每库 1111 的首批训练数据验证。训练器直接复用 `exp_code/train_minimal.py`。训练日志沿用 P5B 前缀。数据文件为一个打包的 pickle，原加载器会反序列化三个划分，然后训练器立即移除 test，训练与选择均不使用测试样本。
3. `ledger.csv`、`logs/G07_*.log`、`val_runs/`、`checkpoints/` 分别保存账本、进度、验证诊断、全部六个选定权重。训练调度器遇到既存不完整文件时退出，防止重复训练。检查点选择以 0、0.2、0.5、0.8 四档验证 MAE 为准，训练种子也是该阶段的掩码种子。第 5 轮起比较 EMA 与原权重。重载后用 2026、2027 两个掩码种子计算十档验证指标。
4. `scripts/evaluate_phase7.sh` 检查六组均完成才生成 `freeze.json`。四路执行 `eval_phase7_locked.py --confirm_frozen`，G07 只在官方评估函数的前向回调保存预测。额外四组非对称缺失用于冻结重组。已有 G02、G03、G06 重放分支预测，官方成绩始终取自 Phase 6。G02_fixedvar 仅复用正式指标。运行清单 `run_manifest.csv` 包含配置对应文件、种子、选中轮次及 SHA-256。复核包不含检查点、特征或 BERT 缓存。
5. `test_runs/` 仅含新增的六份正式记录。历史结果的相对路径见运行清单。`prediction_replay.csv` 给出各条件的复算误差。`p3_replay_check.csv` 核对 Phase 6 全部 504 行分支和 240 行融合诊断。

## 逐样本记录

每个 `predictions/{模型}_{数据集}_s{种子}.npz` 可用 NumPy 直接加载。下例获取 MOSI 的缺失文本场景，行号为未打乱测试划分中的零起点位置，`id_sha256` 是原 ID 的哈希。所有预测保留截断前的模型数值。

```python
import numpy as np
with np.load('results/convergence/phase7/predictions/G07_mosi_s1111.npz', allow_pickle=False) as a:
    i = a['condition'].tolist().index('drop_L')
    rows = np.column_stack([a['row'], a['y'], a['uni_mu'][i],
                            a['sentiment_preds'][i], a['sample_std'][i]])
    print(rows[:3])  # row, y, L, A, V, joint, within-sample population SD
```

- `condition` 为实际存放顺序。每份都含 0.0 至 0.9 及 drop_L/A/V、only_L/A/V，G02、G03、G07 另含四个 asym 条件，G07 另含 noise_C。请按名称索引。
- `uni_mu` 与 `comp` 维度均为条件 × 样本 × 3，依次为文本、音频、视觉。后者为恢复前的可见比例。G02、G06 有 `uni_var`。G07、G03 没有此字段，A/B/C 计算不依赖方差。
- `sentiment_preds` 和 `sample_std` 维度均为条件 × 样本，分别为实际联合输出与三个预测值的总体标准差。`y` 是数据集联合标签，所有分支均针对同一联合标签评价。文件内还存有模型、训练种子、数据集、检查点及冻结清单哈希。

## 汇总口径

- `paired3` 只覆盖 MOSI、CH-SIMS 的共同三种子。`G02_all5` 独立覆盖三个数据集的五种子。两种口径共享前三个种子。每个种子内先平均条件，再对种子等权计算均值和总体标准差。正式 all10 与 whole6 使用原评估器的四位小数平均值，分支诊断使用逐条件分数，故联合指标末位可能不同。
- `all10` 含完整输入。low、medium、high 依次表示 0.1–0.3、0.4–0.6、0.7–0.9。drop3、only3、whole6 是三种删除、三种仅保留与二者合计。noise_C 为 0.5 缺失并给可见音视频叠加标准差 0.5 的噪声。asym4 与 Phase 6 完全一致。
- `paired_*.csv` 中差值方向为 contrast 左侧减右侧。negative 和 positive 是严格负、正的配对数。MAE 降低为好，其余主指标升高为好。分类分数按百分数，差值按百分点。英语采用 Has0，另附 Non0。CH-SIMS 采用原协议截断到 ±1 的 MAE 和 Corr，F1 为以真实类支持度加权的 F1。Acc7_or_3 分别对应英语七分类和中文三分类。
- Pearson 基于原始分支预测，状态 constant 表示标准差不超过 1e-12，near_constant 表示大于该值且小于 0.001。任一相关分支在这两类中时，该对留空。三对必须全部有效才计算三对均值。汇总要求所有条件和所有种子均有效，另附有效种子数。Corr_protocol 保留原管线对常数返回 0 等行为，只供核对。`invalid_correlations.csv` 保留受影响的原始行。
- 融合 A 仅平均完整率大于 1e-6 的分支，B 平均全部三头，C 按完整率归一化。全空时 A、C 回退等权。D 使用 G02 的逆方差。ABC_MAE_range 先在每个种子和条件内计算三策略未舍入 MAE 的极差，随后平均。ABC_prediction_range 是逐样本预测极差的均值。B_vs_X_mae_diff 取 B 减 X，改进与变差的逐样本容差为 1e-5。zero_subset 限定高随机缺失时一空一非空且至少十个样本，按条件报告实际有效种子。

## 导出检查与补充诊断

首次导出把 GPU 的 FP32 平均与 CPU NumPy 平均按位比较，写盘前在四组首次推理中止。原始代码与日志在 `initial/`，原清单未更改。修订记录 `export_fix.json` 保存前后哈希和完整差异。原进程加载旧代码后，磁盘文件曾更新，因此旧 MOSEI 堆栈显示的第 136 行源码可能指向更新后的语句，应以 initial 版本为准。复跑使用相同的掩码、检查点与指标，仅校验允许 5×10⁻⁷ 的最大浮点绝对差，正式结果继续使用原始 GPU 联合预测。

`branch_spread.csv` 对未截断预测分解了头间分歧。按条件计算样本内三头总体方差的均值，并按总体均值差和随样本变化的部分拆开。该项只解释现象，未影响训练、冻结和主指标。报告中的趋势图来自 `paired_changes_by_seed.csv` 与 `paired_consistency_by_seed.csv`。复现原始生产流程时，在脚本结束后从 `phase7_spread.py` 继续执行离线部分，再运行 `python scripts/bundle_phase7.py` 即可打包。
