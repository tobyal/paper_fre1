"""Build the Chinese Phase 6 report from the strict, offline summary."""
import csv, json, statistics as st
from finalize_phase6 import PH, DS, read, RATES, WHOLE

def table(header,rows):
    def fmt(row):return '| '+' | '.join(str(z) for z in row)+' |'
    return '\n'.join([fmt(header),fmt(['---']*len(header))]+[fmt(row) for row in rows])
def get(f):
    with (PH/(f+'.csv')).open(encoding='utf8') as fp:return list(csv.DictReader(fp))
def num(row,k):return float(row[k])
def dot(x):return f'{float(x):.4f}'
def pm(row,k='MAE'):return dot(row[k+'_mean'])+' ± '+dot(row[k+'_std'])
names=dict(mosi='MOSI',sims='CH-SIMS',mosei='MOSEI')
regimes={'complete_drop':'缺一种','single_modality':'仅剩一种','asymmetric_random':'非对称','high_random':'高缺失','high_random_zero_subset':'高缺失且有空分支'}
overall={(r['dataset'],r['method']):r for r in get('overall_performance')}
matched={(r['dataset'],r['method']):r for r in get('paired_comparisons')}
core={(r['dataset'],r['method']):r for r in get('core_ablation')}
valid={(r['dataset'],r['method']):r for r in get('validation')}
prep={r['method']:r for r in get('preprocessing_control')}
per={(r['dataset'],r['method'],r['missing_rate']):r for r in get('per_missing_rate')}
stress={(r['dataset'],r['method'],r['condition']):r for r in get('whole_modality')}
branches={(r['dataset'],r['model'],r['condition'],r['branch']):r for r in get('p3_branches_summary') if r['cohort']=='paired3'}
inter={(r['dataset'],r['model'],r['dropped_target'],r['intervention']):r for r in get('cross_modal_intervention')}
strategies={(r['dataset'],r['regime'],r['case']):r for r in get('missing_branch_contribution')}
mainM=['G02','G02-paired3','RECAP','LNLN','ALMT','Baseline-MMT','C000','C111','CARE-Lite','P2A-plain']
mmt=['MMT-RawMatched','MMT+RobustNorm','C000','G02']
L=[]
def say(s):L.append(s.strip())
def make(header,rows):say(table(header,rows))
say("""# Phase 6 最终性能验证与机制确认

**建议 A，可以开始写作。** 最有力的结论是，在 G02 的三分支架构中，跨模态信息交互让空分支对样本产生有区分度的响应，并降低了联合预测的误差。单独在聚合时保留这些分支，边际收益小且因场景而异。建议将这两项结论一起报告。

G02 已在三个数据集各完成 5 个种子。以下所有方法选择都沿用验证阶段冻结的方案。复核时发现历史汇总脚本会静默跳过失败种子，因此本次逐项核对原始文件，缺项会中止发布。没有用测试集挑选变体或重设超参数。""")
make(['数据集','验证 MAE','测试 MAE','测试 Corr','高缺失 MAE','整模态 MAE'],(
    [names[d],pm(valid[d,'G02']),pm(overall[d,'G02']),pm(overall[d,'G02'],'Corr'),pm(overall[d,'G02'],'High_MAE'),pm(overall[d,'G02'],'B_MAE')] for d in DS))
say("""## 一、总体性能

### 评估范围

下表为仓库内统一测试协议的结果。A 对 0.0 至 0.9 十档缺失率等权平均。高缺失取最后三档。B 对三种整模态缺失和三种仅单模态可用场景等权平均。C 在 0.5 随机缺失后给可用音视频原始特征叠加标准差 0.5 的高斯噪声。不同数据集的标签和噪声量纲不同，不跨数据集直接平均 MAE。

同一训练种子先在条件内平均，再对种子报告均值 ± 总体标准差（ddof=0，与仓库历史一致）。十档均值沿用原记录中四位小数的汇总值。5 种子为 1111–1115，3 种子为 1111–1113。G02-paired3 单列前三个种子，只用于配对。不同方法的训练预算、预处理和训练期掩码不同。""")
for d in DS:
    say('### '+names[d])
    rows=[]
    for m in mainM:
        if (d,m) not in overall: continue
        r=overall[d,m]
        a,f=('Acc2_mean','Weighted_F1_mean') if d=='sims' else ('Acc2_Has0_mean','F1_Has0_mean')
        rows.append([m,r['n_seeds'],pm(r),dot(r['Corr_mean']),f'{num(r,a):.2f} / {num(r,f):.2f}',dot(r['High_MAE_mean']),dot(r['B_MAE_mean']),dot(r['C_MAE_mean'])])
    make(['模型','n','A MAE','Corr','Acc-2 / F1 (%)','高缺失','B','C'],rows)
    if d=='mosi':
        say("""G02 五种子 MAE 低于 MMT 和 C000，但高于 C111 的 1.0466。整模态缺失略优于 C111，高随机缺失、Corr 和噪声条件仍落后。前三种子的 1.0389 好于五种子的 1.0530，说明只报前三种子会乐观。与 RECAP 的配对优势主要体现在总体误差，五种子高缺失均值与三种子 RECAP 接近。""")
    if d=='sims':
        say("""G02 的 MAE、Corr 和整模态鲁棒性均优于 C000 与 C111。历史 P2A-plain 的平均 MAE 为 0.4170，略低于 G02 的 0.4184，而高缺失、B 和 C 上 G02 更稳。与原始外部方法相比，优势有相当一部分来自基础处理，见下文配对实验。""")
    if d=='mosei':
        r=overall[d,'G02']
        say(f"""首批 3 种子 MAE 为 {pm(overall[d,'G02-paired3'])}，补齐后为 {pm(r)}。与同种子的 C000、C111 和 CARE-Lite 比较，应使用前三种子。G02 相对 C000 降低约 0.0019，相对 C111 增加约 0.0020，处于相近水平。G02 没有在高缺失或噪声场景超过 C111。外部方法需结合逐种子结果判断，ALMT 和 LNLN 都出现过弱种子，完整保留在汇总中。""")
say("""[总体表](overall_performance.csv) 与 [逐档表](per_missing_rate.csv) 收录所有分类指标及跨种子标准差。英语数据集同时报告含零（真值和预测 ≥0 归正类）及排零（剔除零标签，>0 归正类）两种 Acc-2 和 Weighted F1，正文采用含零口径。Acc-7、Acc-5 分别截断到 ±3、±2 后四舍五入。CH-SIMS 在 ±1 截断后计算 MAE、Corr、Acc-5/3/2 和按真值支持度加权的 F1。历史交换参数的 F1_legacy 不进入表格。""")
say('### MOSEI 的逐种子差异')
manifest=get('run_manifest')
by_id={(r['dataset'],r['method'],int(r['seed'])):r for r in manifest}
make(['方法','1111','1112','1113','1114','1115'],(
    [m]+[dot(by_id['mosei',m,s]['test_MAE']) if ('mosei',m,s) in by_id else '—' for s in range(1111,1116)]
    for m in ['G02','RECAP','LNLN','ALMT','Baseline-MMT','C000','C111']))
say('破折号表示该方法只做了三个种子。对每种外部基线，三个种子都纳入均值。RECAP 在仓库 MOSEI 配置中只训练 15+15 轮，上游 YAML 为 200+200 轮，批量也从 64 改为 32。其部分种子明显落后于论文水平。ALMT 和 LNLN 同样有弱种子，不能把这些差额全部归因于架构。更接近的对照是 Baseline-MMT，G02 在配对的 MOSEI 三种子上将 MAE 降低约 0.0142。')
say('### 同种子比较')
make(['数据集','对照','共同种子数','对照 − G02 MAE','G02 胜数','双侧精确 p'],(
 [names[d],m,r['n_seeds'],f"{num(r,'A_delta_vs_G02'):+.5f}",r['A_worse_than_G02'],r['A_p_signflip_2s']]
 for d in DS for m in ['RECAP','LNLN','ALMT','Baseline-MMT','C000','C111'] for r in [matched[d,m]]))
say("""差值为正代表 G02 误差更低。每个种子的训练和测试掩码都随种子变化，配对单位是二者的组合。双侧符号翻转检验枚举全部符号组合，仅作描述，未做多重校正。三个和五个配对的最小可达 p 分别为 0.25 和 0.0625。不能把十档缺失率当作独立重复，也不能据此宣称达到 0.05 显著性。详见 [配对表](paired_comparisons.csv)。""")
say('### 文献参照与可复现性')
say("""公开结果单列表述。以下为论文或作者项目发布的十档平均 MAE，不混入仓库复现统计，也不据此做显著性检验。""")
make(['公开方法','MOSI','CH-SIMS','MOSEI'],[
 ['[RECAP](https://ojs.aaai.org/index.php/AAAI/article/view/39349)','1.030','0.499','0.659'],
 ['[TF-Mamba](https://aclanthology.org/2025.findings-emnlp.602.pdf)','1.035','0.512','0.673'],
 ['[SemMSA](https://github.com/peacelwh/SemMSA#main-results)','1.011','0.474','0.648']])
say("""本轮增加了 [ALMT](https://github.com/Haoyu-ha/ALMT) 作为公开融合模型对照，并在相同评价管线下补齐 [RECAP](https://github.com/Taylor-HHT/RECAP-MSA) 与 [LNLN](https://github.com/Haoyu-ha/LNLN)。ALMT 在这里使用缺失增强的训练输入。核查 [TF-Mamba 代码](https://github.com/codemous/TF-Mamba) 时，当前环境缺少 mamba_ssm 与 causal_conv1d。SemMSA 还依赖 Qwen3-1.7B 及其配套输入处理，未在本轮按仓库协议复现。MOSI 上 G02 的 MAE 高于这三项公开参照，CH-SIMS 和 MOSEI 上有竞争力。实验支持开展论文写作，尚不支持宣称三库全面领先。""")
say('### CH-SIMS 预处理贡献')
make(['前三种子','MAE','Corr','高缺失','s1111','s1112','s1113'],(
  [m,pm(r),dot(r['Corr_mean']),dot(r['High_MAE_mean']),*[dot(r['MAE_s'+str(s)]) for s in range(1111,1114)]]
  for m in ['Baseline-MMT',*mmt,'RECAP','RECAP+RobustNorm'] for r in [prep[m]]))
raw,norm,foundation,model=[num(prep[m],'MAE_mean') for m in mmt]
diff=raw-norm
wins=sum(num(prep[mmt[0]],'MAE_s'+str(s))>num(prep[mmt[1]],'MAE_s'+str(s)) for s in range(1111,1114))
say(f"""**能单独归因的部分。** MMT-RawMatched 和 MMT+RobustNorm 用相同 CAREStar 预设、输入掩码、批量 64、50 轮、余弦调度及验证规则，仅改变 use_input_norm。归一化使 MAE 从 {raw:.5f} 变为 {norm:.5f}，降低 {diff:.5f}，共 {wins}/3 个种子改善。它占这组原始 MMT 到 G02 的 MAE 差额约 {100*diff/(raw-model):.1f}%。该比例是沿这一对照路径的算术分解，不能外推成 G02 自身的模块贡献率。

**剩余差额。** 同一组三种子中，归一化 MMT 到 G02 还相差 {norm-model:.5f}。C000 到 G02 的差额为 {foundation-model:.5f}。C000 与 G02 共享归一化、掩码感知编码器、多层 BERT、时序统计、完整模态丢弃增强和 EMA，预测结构及辅助监督仍有多项差异。历史原始 MMT 用另一数据类和带预热的学习率调度，不能替代 RawMatched。

**RECAP 敏感性。** 加入归一化后，相对历史 RECAP 的 MAE 变化为 {num(prep['RECAP+RobustNorm'],'MAE_mean')-num(prep['RECAP'],'MAE_mean'):+.5f}，Corr 变化为 {num(prep['RECAP+RobustNorm'],'Corr_mean')-num(prep['RECAP'],'Corr_mean'):+.5f}。原版按 200+200 轮、批量 64 训练，归一化版为 100+100 轮、批量 32。该观察包含预算差异。高缺失 MAE 从 0.5380 升至 0.5514，改善没有覆盖所有缺失率。归一化 RECAP 在缓存中先处理特征，协议 C 的噪声因此也处于不同尺度。""")
say("""## 二、核心消融

配对仅使用 1111–1113。Δ 是该行减去 G02 的 MAE，正数表示该行较差。胜数指 G02 在验证 / 测试中胜出的种子数。所有消融判断先看验证，再检查冻结测试是否同向。""")
for d in ['mosi','sims']:
    say('### '+names[d])
    make(['模型','验证 MAE','验证 Δ','测试 MAE','测试 Δ','胜数','Corr','高缺失','B'],(
        [m,pm(r,'val_MAE'),f"{num(r,'val_delta_vs_G02'):+.4f}",pm(r),f"{num(r,'test_delta_vs_G02'):+.4f}",
         r['val_worse_than_G02']+' / '+r['test_worse_than_G02'],dot(r['Corr_mean']),dot(r['High_MAE_mean']),dot(r['B_MAE_mean'])]
        for m in ['G02','G01','G03','G02_fixedvar','G04','G05','G06'] for r in [core[d,m]]))
say("""### 跨模态交互

G06 保留两层恢复 Transformer、三个预测头、Beta-NLL、完整输入路径、重建和等权聚合。G02 对 24 个潜在 token 联合做注意力，G06 将三个模态折入批维，每组只处理自己的 8 个 token。两条路径共享这个限制，最后仍做等权求和。MOSI 预检中初始权重最大差为 0，训练活跃非 BERT 参数同为 1,633,421，打乱其他模态时目标头和潜变量最大变化为 0。不同的张量形状仍可能影响训练中的 dropout 随机序列。

G06 在验证的六个配对和测试的六个配对中 MAE 均更高。MOSI 测试 MAE 从 1.0389 升到 1.0926，Corr 从 0.5392 降到 0.5311，Acc-2 / F1 从 72.02 / 71.93 降到 71.48 / 71.30。CH-SIMS 的 MAE 从 0.4219 升到 0.4454，Corr 仅从 0.5842 变到 0.5839，Acc-2 / F1 从 77.74 / 77.88 降到 76.89 / 76.52。交互对绝对误差的作用比对相关性的作用更稳定。""")
make(['缺失率','MOSI G02','G06','Δ','CH-SIMS G02','G06','Δ'],(
    [rate]+[x for d in DS[:2] for a,b in [(num(per[d,'G02-paired3',rate],'MAE_mean'),num(per[d,'G06',rate],'MAE_mean'))]
    for x in [dot(a),dot(b),f'{b-a:+.4f}']] for rate in RATES))
make(['B 条件','MOSI G02','G06','Δ','CH-SIMS G02','G06','Δ'],(
    [case]+[x for d in DS[:2] for a,b in [(num(stress[d,'G02-paired3',case],'MAE_mean'),num(stress[d,'G06',case],'MAE_mean'))]
    for x in [dot(a),dot(b),f'{b-a:+.4f}']] for case in WHOLE))
say("""两个数据集各十档和六个整模态场景的平均 MAE 均同向。在 MOSI，优势在完整输入最大，随随机缺失升高而明显缩小。交互还改进了观测分支间的联合表示，因此不能把 G02 相对 G06 的全部收益都归到保留空分支上。CH-SIMS 在 0.8 的差距约 0.033，高于完整输入的约 0.014。""")
say("""### 其他机制

- **Beta-NLL 有条件地有效。** G03 同时移除方差输出和 Beta-NLL，保留分支 SmoothL1。MOSI 验证与测试的 G03 均差约 0.011，但 CH-SIMS 验证差 0.0014，测试反而好 0.0028。将方差固定为 1 后，MOSI 验证优于学习方差，测试差 0.0081，CH-SIMS 测试近乎打平。固定方差保留原系数和 β=0.5，改变了实际梯度尺度。样本级异方差建模的独立优势尚未确立。
- **联合预测可以简化。** G01 同时恢复方差路由、完整率偏置、先验和排序监督。两库验证 MAE 均提高，MOSI 测试提高 0.0202，CH-SIMS 提高 0.0019。这个对照无法单独归因于某一种推理权重。下一节用固定参数的 D 策略隔离推理效应。
- **完整输入引导属于辅助策略。** G04 只去局部重建，G05 再移除完整输入监督。MOSI 上完整方案的验证优势约 0.001，测试和 B 均未复现。CH-SIMS 上 G05 验证均值还略好于 G02，B 略差。可以保留冻结训练配方，但不宜把局部重建或完整分支宣称为独立必要条件。
- **无需增加模块。** Phase 5 的 G02 已从 C111 的两层恢复加两层融合减至两层恢复。MOSI 推理有效非 BERT 参数由 1,931,545 降至 1,633,034。这是有效路径统计，保存的检查点仍包含停用参数，代码也会计算未参与等权决策的方差输出。""")
say("""## 三、核心研究洞察

### 空分支是否获得了判别能力

L、A、V 依次表示文本、音频、视觉。drop 表示删除该模态，only 表示只保留该模态。下表只对比共同的三个种子，报告被删除分支自己的结果。全部六种条件、三个分支与 Joint 见 [分支表](branch_predictability.csv)。""")
make(['数据集','被删分支','G02 MAE','G06 MAE','G02 Corr','G06 Corr','G02 Acc-2 / F1','G06 Acc-2 / F1'],(
 [names[d],mod,dot(a['MAE_mean']),dot(b['MAE_mean']),dot(a['Corr_mean']),dot(b['Corr_mean']),
  f"{num(a,'Acc2_mean'):.2f} / {num(a,'F1_mean'):.2f}",f"{num(b,'Acc2_mean'):.2f} / {num(b,'F1_mean'):.2f}"]
 for d in DS[:2] for mod in 'LAV' for a,b in [(branches[d,'G02','drop_'+mod,mod],branches[d,'G06','drop_'+mod,mod])]))
say("""在阻断交互时，空分支从固定缺失 token 出发，只能给出常数或近常数。常数输出的 Pearson 相关系数没有定义，仓库在预测标准差很小时记 0。CH-SIMS 极小的非零相关需结合逐种子预测标准差和唯一值数解读。G02 在文本可用时能更好地支持缺失音视频分支，MOSI 在文本被移除后得到的信号较弱。MOSI 的 G06 在每个种子的空分支上都只输出一个值。CH-SIMS 的 G06 在这三种删除条件下，单个种子的输出只有一至两个不同取值，平均预测标准差均低于 0.0002。分支能预测情感标签，不能证明恢复了不可观测模态的原始内容。""")
say("""### 情感信息来自哪里

干预仅作用在目标模态完全缺失时的其余模态。Shuffle 对其余模态使用同一跨样本排列，连同有效掩码一起移动。Drop 令其余音视频归零，文本内容置为 100。Perturb 仅对有效观测音视频叠加按训练尺度缩放的噪声，在可见位置从池中随机替换文本 token。表中报告全部五种子的 G02 结果，Δ 为相对正常条件的变化。""")
make(['数据集','空分支','正常 Corr','打乱 Corr','再删除 Corr','扰动 Corr','打乱 ΔMAE','打乱联合 ΔMAE','联合预测平均绝对变化'],(
 [names[d],mod,*[dot(inter[d,'G02',mod,k]['branch_Corr']) for k in ('Normal','Other-Shuffle','Other-Drop','Other-Perturb')],
  dot(r['branch_MAE_delta']),dot(r['joint_MAE_delta']),dot(r['joint_mad'])]
 for d in DS for mod in 'LAV' for r in [inter[d,'G02',mod,'Other-Shuffle']]))
max_g06=max(num(r,'mu_sens') for r in inter.values() if r['model']=='G06')
say(f"""打乱后目标分支的相关性接近零。删除其余模态后预测失去有效变化。保持掩码但扰动内容的效果取决于被干预的信息源，音视频噪声不一定能完全破坏语义。G06 在全部干预下目标头平均绝对变化的最大值为 {max_g06:.6f}，即使联合输出可以随其他分支改变。数据管线保留文本首尾标记，把被遮内容编码为 [UNK] 100，模型内部映射成 [MASK] 103。音视频由有效长度和非零值共同确定观测状态。保留原始 Shuffle 算法，随机排列偶有同索引，逐种子 fixed_points 列记载数量。详见 [干预表](cross_modal_intervention.csv)。""")
say("""### 保留空分支会改善最终预测吗

在相同冻结输出上比较 A 仅平均有观测的分支，B 三分支等权，C 按各分支原始观测完整率加权，D 按截断至 0.05–10 的预测方差倒数归一化加权。无任何观测时 A、C 回退至 B。仅在逐样本核对相同时合并 A 和 C。CH-SIMS 的 drop_A、drop_V 中二者虽在四位小数上接近，仍存在个别样本差异，五个种子的单样本最大差约 0.0020。非对称缺失的 L/A/V 概率依次为 0.8/0.2/0.2、0.2/0.8/0.2、0.2/0.2/0.8、0.9/0.1/0.5。

下表均为 MAE。Δ 为 B 减 A，负数有利于保留空分支。改善、恶化、持平是单样本绝对误差的变化比例，容差 10⁻⁵，按种子和场景等权平均。高缺失且有空分支是 0.7–0.9 中至少一空且至少一支有观测的子集，单种子单档少于 10 条时不计。""")
make(['数据集','情形','A','B','C','D','B−A','改善 / 恶化 / 持平 (%)','B 胜种子数'],(
 [names[d],title,dot(r['A_obs_only_MAE']),dot(r['B_uniform_all_MAE']),'同 A' if r['A_C_equivalent_all']=='True' else dot(r['C_comp_weighted_MAE']),
  dot(r['D_unc_weighted_MAE']),f"{num(r,'B_vs_A_mae_diff'):+.5f}",' / '.join(f"{num(r,'B_vs_A_'+k+'_pct'):.1f}" for k in ['imp','deg','tie']),r['B_vs_A_wins']+'/'+r['n_seeds']]
 for d in DS for reg,title in regimes.items() for r in [strategies[d,reg,'REGIME_MEAN']]))
say('### 哪些样本值得保留空分支')
for d in DS:
    rs=[strategies[d,'complete_drop' if case.startswith('drop') else 'single_modality',case] for case in WHOLE]
    best=min(rs,key=lambda r:num(r,'B_vs_A_mae_diff'))
    worst=max(rs,key=lambda r:num(r,'B_vs_A_mae_diff'))
    say(f"**{names[d]}** 的六种整模态条件中，保留空分支在 {sum(num(r,'B_vs_A_mae_diff')<0 for r in rs)}/6 个条件降低了平均误差。最有利的是 {best['case']}（{num(best,'B_vs_A_mae_diff'):+.5f}），最不利的是 {worst['case']}（{num(worst,'B_vs_A_mae_diff'):+.5f}）。")
say("""MOSI 的等权联合有小幅平均收益。CH-SIMS 仅单模态可用时，保留空分支反而提高 MAE。非对称和高比例随机缺失时，如果三个分支都还有观测，A 与 B 便相同，应重点比较 B、C、D。C 或 D 在部分条件下更好，平均差总体较小，完整率和逆方差都没有表现出跨条件必胜的规律。MOSEI 只有一种模态时，B 在五个种子上平均都优于 A，但主要来自 only_L（约 −0.0075），only_A 和 only_V 略差。MOSEI 的非对称组以 C 的平均 MAE 最低，高缺失组则以 D 略低。CH-SIMS 高随机缺失下 B 在全部五个种子的总体均值都未胜过 A。只取有空分支的子集时方向可能反转，因为每档都给等权，而各档空分支占比差异较大。不能把子集均值当成全样本的加权效果。

**充分支持**的是输入完整性和输出判别力可以分离，空分支的信号主要来自其他可用模态。**部分支持**的是保留空分支有边际预测价值、训练期不确定性监督有帮助。**不符合数据**的是所有缺失场景都应保留空分支，或者动态加权必然更好。更合理的解释是多个头在共享证据上做出相近但存在偏差的估计。等权平均足够简洁，可能抵消一些偏差，也可能重复或放大同一信息源的误差。G02/G06 检验了交互的整体价值，A/B 只度量空分支输出的边际价值，两者不能互相替代。""")
say("""## 复核记录与使用说明

### 数据和训练协议""")
splits={d:read(PH/'p3_seed'/f'{d}_split.json') for d in DS}
make(['数据','训练','验证','测试','训练 ∩ 验证 ID','训练 ∩ 测试 ID','验证 ∩ 测试 ID'],(
 [names[d],*[sp[k]['n'] for k in ('train','valid','test')],sp['train_valid_overlap'],sp['train_test_overlap'],sp['valid_test_overlap']]
 for d,sp in splits.items()))
say("""三份原始 pickle 的 SHA-1 均与仓库登记值一致。按样本 ID 检查，三个划分两两无交集。这不等同于另外核验说话人划分。测试复用同一划分、特征长度和 eval_harness，训练种子同时作为测试掩码种子。掩码按位置生成，L/A/V 分别从相同随机种子开始，不能假设模态间独立，尤其是 MOSEI 等长的音视频。原生 [UNK] 和真实全零帧也可能被模型判断为缺失。

| 模型 | 输入和训练掩码 | 学习与选择 |
|---|---|---|
| RECAP | 原始特征，各模态半数干净，半数随机。对照在训练统计下预处理音视频 | 第一阶段按训练损失选生成器，第二阶段冻结生成器，按验证 MAE 选模型。MOSEI 15+15 轮，批量 32 |
| Baseline-MMT | CAREStar，原始版无归一化。配对版用同一 hybrid 采样器，不做额外整模态丢弃 | CH-SIMS 配对控制固定 50 轮、批量 64、无 EMA |
| C000 | RobustNorm、多层 BERT、时序统计、额外 10% 整模态丢弃 | 共享基础训练，使用融合头，无显式恢复 |
| G02 / G06 | 与 C000 的基础输入处理一致。分支预测头还可见自己的完整率嵌入 | 两库 45 轮，MOSEI 的 G02 为 10 轮，批量 64，验证比较 raw 和 EMA |
| LNLN / ALMT | 原始特征，逐轮动态掩码 | MOSEI 20 / 15 轮。LNLN 1111 为历史配置，后两次为批量 32 和 BF16，不能将全部波动解释为种子噪声 |

RobustNorm 在训练集有效音视频帧上按维估计，先按 0.5% 和 99.5% 分位截尾，再用中位数和 IQR/1.349 标准化，退化维度回退到经验标准差，最小尺度 0.001。结果截断到 ±10，缺失位置保持 0。MOSEI 统计按训练样本步进抽取。G02 使用独立的初始化、训练掩码和数据顺序随机流，配对消融沿用相同种子。外部算法各自的优化器、训练掩码与批量不完全相同。

### 与历史结果的关系

[此前的冻结测试](../FINAL_EVALUATION_REPORT.md) 已显示 C111 在 MOSI 和 MOSEI 具有较强竞争力，CH-SIMS 的 P2A-plain 也很强。因此本轮保留这两个参照。[Phase 5](../phase5/PHASE5_CONVERGENCE_REPORT.md) 在双种子验证中观察到等权聚合损失很小，且删除局部重建后性能有所下降。本轮加入第三种子、固定方差和 G06，前者在推理简化上得到支持，而后者未稳定推广到冻结测试。Phase 5 的分支相关性与梯度诊断提供线索，本轮用同参阻断、来源干预和固定权重重组分别检验三种效应。

### 冻结、恢复与边界

1. Phase 5 的 20 份筛选记录与原汇总核对。Phase 6 原 29 组和追加 2 组验证训练共提供 51 个冻结权重。验证选轮取 0、0.2、0.5、0.8，架构评估取同一验证集十档和 2026、2027 两个掩码种子。这两个步骤不构成独立留出集。G02 按 Phase 5 决策冻结，新增种子没有改换模型。
2. 原 49 份测试记录全部复用。新增 1114、1115 使用相同配置，先核验哈希和验证集重载结果，再执行一次冻结测试。逐份确认 CAREMSA_Minimal、训练与掩码种子、选中轮次、权重类型、路径以及配置相符。预检还包括 G06 完整与不完整双路径隔离、固定方差输出行零梯度及 MOSEI 烟雾测试。
3. 中断时缺 RECAP MOSEI 三组、LNLN 和 ALMT MOSEI 各一组、RECAP+RobustNorm CH-SIMS 一组。保留原错误日志。RECAP 采用 FP32 路径，允许 TF32，避开 BCE 与自动混合精度冲突。仅 MOSEI RECAP 的长序列注意力改用 PyTorch SDPA，保留投影、尺度与输出 dropout。合成 FP32 输入验证最大输出差小于 5×10⁻⁸，不能保证 GPU 训练轨迹逐位相同。另补了 MMT 三组同配置原始输入。
4. 既有 P3 只保存汇总，故用相同冻结参数补导出逐种子诊断、联合预测绝对变化和配对统计。原 5/5/3 种子输出留在 p3_initial，复核差异见 [一致性表](p3_consistency.csv)。新表的主结果覆盖五种子 G02 和三种子 G06。原先额外尝试的非对称空分支小子集有样本数极少、相关系数不可定义的情况，未作跨场景统计。四种非对称条件的全样本结果均保留。
5. 本轮达到了冻结模型总体比较、直接干预和结构消融的目标。对论文最重要的限制是小样本种子数、外部训练预算差别和公开结果协议差别。建议在正文把跨模态交互作为主要机制，把 Beta-NLL 和完整输入引导作为有条件的辅助策略，避免宣称独立恢复了缺失模态特有的情感信息。

### 文件索引

- [运行清单](run_manifest.csv) 记录每个测试 JSON 的来源、种子、最佳轮次和 SHA-256。另有 [验证集](validation.csv)、[逐档](per_missing_rate.csv)、[整模态](whole_modality.csv)、[消融](core_ablation.csv)、[预处理](preprocessing_control.csv) 和 [文献参照](published_reference.csv)。
- P3 的 [分支](branch_predictability.csv)、[干预](cross_modal_intervention.csv) 与 [聚合策略](missing_branch_contribution.csv) 含均值及标准差。p3_*_by_seed.csv 保留种子明细，p3_*_summary.csv 的 paired3 对应严格配对，primary 对应全部种子。
- 原始结果在 val_runs、test_runs、baselines、p3_seed。训练配置及运行顺序参见 [复现说明](REPRODUCE.md)。""")
text='\n\n'.join(L)+'\n'
assert 'nan' not in text.lower() and 'None' not in text
(PH/'PHASE6_FINAL_REPORT.md').write_text(text,encoding='utf-8')
print('Report:',len(text),'characters.')

