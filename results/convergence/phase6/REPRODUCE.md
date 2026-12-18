# Phase 6 复现说明

原始仓库位于 `/mnt/sda/ubuntu/lkx/papers/paper_fre1`，Git 基点为 `6d4cd64eded657993cf465e0f97e6651af107ec8`。Phase 6 的工作区改动与该基点一起使用。训练环境为 `/mnt/sda/ubuntu/anaconda3/envs/lkx_torch2.1/bin/python`，实际软件版本见 `runtime.json`。下列命令从服务器原始仓库根目录执行。无需重新测试已有权重。

## 离线汇总

```bash
export PATH=/mnt/sda/ubuntu/anaconda3/envs/lkx_torch2.1/bin:$PATH
export NUMPY_MADVISE_HUGEPAGE=0
python scripts/check_phase6_inputs.py --verify-data
python scripts/summarize_phase6.py
python scripts/report_phase6.py
```

`check_phase6_inputs.py` 计算真实文件哈希并复查 Phase 5 的表格。汇总程序读取测试、验证和 P3 逐种子 JSON。它会核验数据集、配置、种子、选中轮次、掩码、逐档均值、六个模态条件及初版 P3 记录。缺件时退出。需要查看中间状态可用 `python scripts/finalize_phase6.py --preview`，输出只在 `logs/preview` 下。

## 训练和冻结

- 核心模型和训练器分别是 `exp_code/care_minimal.py` 和 `exp_code/train_minimal.py`。G01–G05 配置在 `configs/convergence/phase5/`，G06、固定方差及 MOSEI 在 `configs/convergence/phase6/`。子目录 `reproduction/` 另存本轮代码与配置快照。
- 原始两波实验由 `scripts/preflight_phase6.py` 和 `scripts/run_phase6_train.py` 完成。前者包含小规模重载、泄露和梯度检查，后者以 `--wave group1` 和 `--wave group2` 运行验证训练。MOSI 与 CH-SIMS 的 G01–G05 先复用 Phase 5 的 1111 和 1112。G02 的 1113–1115、G01/G03/G04/G05 的 1113、G06 及固定方差的 1111–1113 保存到 Phase 6。MOSEI 首批为 G02 的 1111–1113。
- 正式评估器 `scripts/eval_phase6_locked.py` 需要 `--confirm_frozen`，用 `CAREMSA_Minimal` 严格加载，并跳过已经完成的输出。两套小数据的 G02 用五个种子，其余六项消融用前三种子。MOSEI 追加的 1114 和 1115 由 `scripts/extend_phase6_mosei.py` 读取冻结清单、等待显存、按相同配置训练并完成验证后才调用评估器。
- `scripts/audit_phase6_p3.py` 是最初的诊断实现，初版数组在 `p3_initial/` 及 `phase6_p3_full.json`。逐种子补录使用 `scripts/phase6_p3_detail.py --confirm_frozen`，只跳过已有的种子文件。附加参数 `--additional` 只处理 MOSEI 1114 和 1115。补录复用相同指标、掩码和干预，未将干预用于模型选择。
- P3 的每一条记录来自一次固定参数推理。A 使用预测前完整率大于 10⁻⁶ 的分支，D 使用未经额外拟合的逆方差。条件内先按样本计算，再按种子等权。REGIME_MEAN 按条件等权。零分支子集仅对高随机缺失且一空一非空、单档不少于 10 样本的组合报告。原始补录早期留下的部分非对称小子集不纳入统计。A_C_equivalent_all 用逐样本最大预测差小于 10⁻⁶ 判断，避免仅凭名义缺失率假定相等。

## 基线与续跑

RECAP-MSA、LNLN、ALMT 的上游版本和本地实现分别见 `runtime.json` 和 `input_inventory.csv`。对应上游项目为 [RECAP](https://github.com/Taylor-HHT/RECAP-MSA)、[LNLN](https://github.com/Haoyu-ha/LNLN)、[ALMT](https://github.com/Haoyu-ha/ALMT)。当前实现使用本地已有的 BERT 权重和数据。历史原始 RECAP、LNLN 使用 `scripts/run_baselines.py`，历史 Baseline-MMT 来自 `exp_code/care_star.py`。本轮统一使用 `scripts/run_phase6_baselines.py`，具体输出路径见 `run_manifest.csv`。

```bash
python scripts/check_phase6_recovery.py
python -u scripts/phase6_queue.py
```

恢复队列针对六项中断任务和另外三组配对 MMT，已有 JSON 会核验后跳过。每组运行锁防止并发重复。恢复时仅对本轮启动的进程设置 NumPy 内存分配选项。MOSEI RECAP 在未开启 AMP 的路径中运行，只有长度至少 128 的上游 Attention 改用 SDPA。LNLN 与 ALMT 补跑使用 BF16 前向。RECAP、LNLN、ALMT 的阶段断点包含模型、优化器、调度器、最佳参数和随机数状态，长训练每 10 轮或短训练每 2 轮以及阶段终点写入。短 MMT 以种子为恢复单位。日志目录下的中断记录保留了失败和数据加载阶段的重启信息，最终状态以经过校验的 JSON 为准。

`run_manifest.csv` 的相对路径以原始仓库为根。轻量副本排除权重、原始特征和 BERT 缓存。配套压缩包按原始相对路径保留被引用的历史 JSON、配置、结果和脚本。无需复制训练数据即可查阅数值与报告。

