"""Render the reviewed Phase 7 tables and interpretation from the verified records."""
import csv, json, math
from pathlib import Path
import pandas as pd
from finalize_phase6 import read, write
Q=Path(__file__).resolve().parents[1]/'results/convergence/phase7'
def data(n):
    return pd.read_csv(Q/(n+'.csv'),dtype={'condition':str},low_memory=False)
def pick(tab,**kw):
    a=tables[tab]
    for k,v in kw.items():
        a=a[a[k]==v]
    assert len(a)==1,(tab,kw,len(a))
    return a.iloc[0]
def row(tab,d,m,c,co='paired3',**kw):
    return pick(tab,dataset=d,model=m,cohort=co,condition=c,**kw)
def fmt(n,digits=4,sign=False):
    if pd.isna(n):return '—'
    return format(n,('+' if sign else '')+'.'+str(digits)+'f')
def stat(a,k,digits=4):
    if pd.isna(a[k+'_mean']):return '—'
    return fmt(a[k+'_mean'],digits)+' ± '+fmt(a[k+'_std'],digits)
def means(r,keys,digits=4):
    return [fmt(r[k+'_mean'],digits) for k in keys.split()]
def table(titles,rows):
    def line(items):
        assert len(items)==len(titles),(titles,items)
        return '| '+' | '.join(map(str,items))+' |'
    add(line(titles))
    add(line(['---']+['---:']*(len(titles)-1)))
    for r in rows:add(line(r))
    add('')
def text(x):
    add(x.strip()+'\n')
out=[]
add=out.append
tables={k:data(k) for k in ['phase6_context','core_ablation','paired_changes','paired_validation','validation','run_manifest',
 'missing_branch_predictability','branch_consistency','branch_performance','historical_correlation','phase6_other_shuffle',
 'target_average','paired_targets','fusion_sensitivity','paired_fusion','paired_consistency','branch_spread','consistency_accuracy']}
ver=read(Q/'verification.json')
assert ver['passed']
ds=['mosi','sims']
label={'mosi':'MOSI','sims':'CH-SIMS','mosei':'MOSEI'}
M=['G06','G07','G03','G02']
def paired(tab,d,x,c):
    return pick(tab,dataset=d,contrast=x,condition=c)

text("""# Phase 7　分支监督改变了什么

**建议 B。总体性能足以支撑论文，核心贡献需要重新定位。** 在保留跨模态交互、完整输入联合任务与局部重建的前提下，即使关掉独立情感损失，完全缺失的头仍能区分部分样本。加入分支监督后，单头误差、头间分歧和更换融合规则的代价明显下降。最终等权预测的收益小得多，二分类指标还出现回落。

共同三种子中，G07 → G03 让缺失目标头的平均 MAE 从 1.0638 降至 0.9827（MOSI），从 0.5396 降至 0.4209（CH-SIMS）。十档联合 MAE 仅分别降低 0.00967 和 0.00273。验证集上 MOSI 的联合 MAE 反而略有升高。

据此，可以把主线表述为“跨模态交互让受损分支利用其他模态的证据，分支级监督约束每个头单独给出的情感分数”。**证据能否传入、单头能否准确预测、联合输出是否更好**是三个不同的问题。

## 一、总体性能

### 三个数据集的正式结果

下表把 Phase 6 的 G02 五种子结果与相同仓库协议的参照并列。十档平均包括完整输入和 0.1 至 0.9。高缺失取 0.7 至 0.9，整模态取三种删除与三种单独保留的均值。MAE 越低越好。""")
rows=[]
for d in ['mosi','sims','mosei']:
    for m in ['Baseline-MMT','C111']+(['P2A-plain'] if d=='sims' else [])+['G02']+(['G02-paired3'] if d=='mosei' else []):
        r=pick('phase6_context',dataset=d,method=m)
        rows.append([label[d],m,int(r.n_seeds),stat(r,'MAE'),stat(r,'Corr'),*means(r,'High_MAE B_MAE')])
table(['数据集','模型','种子数','十档 MAE','Corr','高缺失 MAE','整模态 MAE'],rows)
text("""G02 在三库均优于表中 Baseline-MMT。MOSI 的 C111 和 CH-SIMS 的 P2A-plain 仍有更低的十档 MAE。MOSEI 看相同三种子，G02 比 C111 高 0.0020。MOSI 若只取前三种子，G02 会由 1.0530 降至 1.0389，足以改变与部分参照的相对顺序。三库支持“在当前评测下有竞争力”，不足以声称全面领先。

需保留两点归因边界。CH-SIMS 中相同训练设置的 MMT 加入 RobustNorm 已从 0.48393 改善至 0.42907，与同三种子 G02 的差距为 0.00713。MOSEI 上 RECAP 复现预算是 15+15 轮，与上游的 200+200 轮不同。外部方法的全部仓库结果见[三库对照](phase6_context.csv)，条件差异见 [Phase 6 报告](../phase6/PHASE6_FINAL_REPORT.md)。

### 本轮的六次训练与冻结

G07 直接继承 G03。生效的配置只改 `use_branch_supervision=false` 和 `w_uni=0`。两者均使用相同编码、普通跨模态恢复、三个均值预测头、等权联合输出、完整输入和局部重建。方差、Beta-NLL、动态路由、排序和额外融合在两者中都关闭。保留的损失为

`L = T(mean(μ), y) + 0.50 T(mean(μ_complete), y) + 0.30 L_rec`

其中 T 包括按训练标签标准差归一化的 SmoothL1 和系数 0.10 的相关损失。G03 在两条路径还分别使用 0.25 和 0.50 × 0.30 倍分支辅助项，辅助项本身含 0.5 系数。因此 G07 检验同时移除两路独立情感监督的效果，无法区分哪条路径贡献更大。

[五项预检](preflight.json)在两库首个训练批次核对了 1111 的初始化、训练及评估模式下两路预测，最大差均为 0。辅助函数的调用次数为 0，重建与联合任务逐项一致，总损失分解残差低于 10⁻⁷。单独反传两条联合任务时，每个头均值行的梯度范数均为正，方差行梯度为 0。三个种子在第 1、23、45 轮抽查的数据顺序随机状态、缺失输入与掩码生成参数相同。

沿用 45 轮、批量 64、BF16 和相同优化器。按四档验证 MAE 选择原始或 EMA 权重，重载后用两组固定掩码复评十档验证。全部通过后生成[冻结清单](freeze.json)。测试掩码种子等于训练种子。所有对比沿用同一组固定配置。""")
rows=[]
for d in ds:
    for s in (1111,1112,1113):
        r=pick('run_manifest',dataset=d,model='G07',seed=s)
        rows.append([label[d],s,str(r.best_val_epoch)+' '+r.checkpoint_type,fmt(r.selection_MAE),
            fmt(r.reload_diff),fmt(r.validation_MAE),fmt(r.test_MAE)])
table(['数据集','种子','轮次与权重','选模 MAE','重载差','十档验证 MAE','十档测试 MAE'],rows)

text("""## 二、核心机制

### 先区分可比较的因素

G06 保留 G02 的分支监督、方差学习和其余辅助项，恢复注意力只能访问本模态。用 G02 对 G06 检验交互。G07、G03、G02 依次比较仅联合监督、增加分支 SmoothL1、再增加方差头和 Beta-NLL。G02_fixedvar 将方差固定为 1。G06 与 G07 同时改变多项条件，不宜直接作单因素推断。

以下统一配对 1111、1112、1113。同一种子内先平均条件，再跨种子取均值和总体标准差。分类单位为百分数。英语主表为含零口径，CH-SIMS 使用真实类别加权 F1。末列分别为英语七分类和中文三分类。""")
rows=[]
for d in ds:
    for m in M+['G02_fixedvar']:
        r=row('core_ablation',d,m,'all10')
        rows.append([label[d],m,stat(row('validation',d,m,'all10'),'MAE'),stat(r,'MAE'),stat(r,'Corr'),
                     *[stat(r,k,2) for k in ['Acc2','F1','Acc5','Acc7_or_3']]])
table(['数据集','模型','验证 MAE','测试 MAE','Corr','Acc-2','F1','Acc-5','Acc-7/3'],rows)
rows=[]
for d in ds:
    for m in M+['G02_fixedvar']:
        rows.append([label[d],m,*[stat(row('core_ablation',d,m,c),'MAE') for c in ('clean','low','medium','high','whole6','noise_C')]])
table(['数据集','模型','完整','低缺失','中缺失','高缺失','整模态','噪声 C'],rows)
text("""[总体与六个整模态场景](core_ablation.csv)、[逐档结果](per_missing_rate.csv)、[按种子记录](core_ablation_by_seed.csv)给出全部指标。下表差值为左减右，负的 MAE 表示左侧改善。± 后为配对差的总体标准差，胜数统计左侧 MAE 更低的配对。""")
rows=[]
for d in ds:
    for delta in ['G02-G06','G03-G07','G02-G03','G02_fixedvar-G03','G02-G02_fixedvar']:
        def show(r):
            return fmt(r.MAE_delta,5,True)+' ± '+fmt(r.MAE_delta_std,5)+' ('+str(int(r.MAE_negative))+'/3)'
        rows.append([label[d],delta,show(paired('paired_validation',d,delta,'all10')),
                     *[show(paired('paired_changes',d,delta,c)) for c in ('all10','high','whole6')]])
table(['数据集','对照','十档验证 Δ','十档测试 Δ','高缺失 Δ','整模态 Δ'],rows)

text("""**交互贡献最大。** G02 对 G06 在两库的十档验证与测试中每个配对都更好。测试 MAE 下降 0.05367、0.02343，Acc-5 上升 7.46、8.92 个百分点。MOSI 高缺失时 MAE 改善缩小至 0.01660，低于完整输入的 0.12267。跨模态交互也改善可观测分支的联合表示，无法把整体收益全部归到保留空分支。

### 分支监督的独立增量

![两库随随机缺失率变化的配对差值](paired_by_rate.svg)

在两库全部 60 个种子与缺失率组合上，G03 的三对平均相关都比 G07 高。联合 MAE 的方向并不一致。MOSI 在 0.5 档平均略差，CH-SIMS 在 0.7 和 0.8 档分别增加 0.0066 和 0.0010，0.9 档降低 0.0112。这些重复条件仅用于描述变化。

G03 减 G07 的逐种子 MAE 差与跨种子分类变化如下。分类差为百分点。""")
rows=[]
for d in ds:
    for c in ['all10','high','whole6','drop_L','drop_A','drop_V','only_L','only_A','only_V']:
        r=paired('paired_changes',d,'G03-G07',c)
        rows.append([label[d],c,*[fmt(r['MAE_d'+str(s)],5,True) for s in range(1111,1114)],
            fmt(r.MAE_delta,5,True),*[fmt(r[k+'_delta'],2,True) for k in ['Acc2','F1','Acc5','Acc7_or_3']]])
table(['数据集','条件','1111','1112','1113','平均 Δ','Acc-2','F1','Acc-5','Acc-7/3'],rows)
text("""- **联合回归有小幅收益。** 两库十档测试 MAE 均为 3/3 改善，相对降幅约 0.91% 和 0.65%。MOSI 的验证差为 +0.00150，方向相反。CH-SIMS 两个种子的测试改善仅 0.0010 和 0.0004，且 G07 的 Corr、Acc-2 与 F1 更好。
- **细分类有改善，二分类存在代价。** MOSI Acc-5/7 平均增加 0.67/0.57 个百分点，CH-SIMS Acc-5/3 增加 0.33/0.07 个百分点。两库 Acc-2 和 F1 均下降。CH-SIMS 高缺失时细分类也下降。
- **鲁棒性有数据集差异。** MOSI 高缺失和整模态均为 3/3 改善。CH-SIMS 高缺失仅 1/3 改善，整模态差仅 −0.00057，删除音频、仅保留视觉时还有退化。检测到平均增益不代表覆盖每个场景。

### 不确定性监督的边界

MOSI 上 G07 到 G02 的十档 MAE 共减少 0.02023，其中 G07 到 G03 的 0.00967 约占 48%。CH-SIMS 上分支监督带来的 0.00273 被 G02 额外的 0.00280 反向抵消，G07 与 G02 几乎持平。该分解沿固定配置路径计算，不能外推为独立归因比例。

相对 G03，G02 在两库的高随机缺失 MAE 分别降低 0.01224 和 0.00429，但整模态均值分别增加 0.00297 和 0.00197。学习方差相对固定方差在 MOSI 测试好 0.00813，验证却差 0.00350，CH-SIMS 测试差 0.00030。方差固定仍改变分支损失梯度尺度。结论限于这组辅助训练策略，对样本级不确定性学习的必要性证据不足。""")
text("""### 完全缺失的头能否预测情感

每次只删除目标模态，读取对应头的输出。三列依次为缺失文本后的文本头、缺失音频后的音频头、缺失视觉后的视觉头。指标对齐共同的样本级联合标签。表内为 MAE / Corr，末列三目标等权。""")
rows=[]
for d in ds:
    for m in M:
        cells=[]
        for k in 'LAV':
            r=row('missing_branch_predictability',d,m,'drop_'+k,branch=k)
            cells.append(' / '.join(means(r,'MAE Corr')))
        r=row('target_average',d,m,'drop_targets')
        rows.append([label[d],m,*cells,stat(r,'MAE')])
table(['数据集','模型','文本头','音频头','视觉头','三目标 MAE'],rows)
text("""G06 的这些分支仅给出常数或近常数，Pearson 留空。G07 在没有独立情感损失时已能输出有判别力的分数。MOSI 的缺音频和缺视觉头 Corr 已达 0.767、0.773，删除文本后只剩 0.170。可见其他模态可提供的证据强弱不同。

G03 在两库、三个缺失目标、三个种子的 **18 个配对中，目标头 MAE 全部低于 G07**。同一模型的三个目标共享训练过程，不能把它们当成 18 次独立训练。MOSI 缺音频头的 MAE 从 0.9362 降到 0.7821，但 Corr 从 0.7675 微降到 0.7670。CH-SIMS 缺音频头的 MAE 从 0.5614 降到 0.3806，Corr 从 0.5079 升至 0.6518。分支监督对预测数值的约束更普遍，对预测与标签线性相关性的帮助因模态而异。""")
rows=[]
for d in ds:
    for k in 'LAV':
        r=paired('paired_targets',d,'G03-G07','drop_'+k)
        n=row('phase6_other_shuffle',d,'G02','drop_'+k,intervention='Normal')
        sh=row('phase6_other_shuffle',d,'G02','drop_'+k,intervention='Other-Shuffle')
        rows.append([label[d],k,fmt(r.MAE_delta,5,True)+' ± '+fmt(r.MAE_delta_std,5),str(int(r.MAE_negative))+'/3',
                     fmt(r.Corr_delta,4,True),fmt(n.branch_Corr_mean),fmt(sh.branch_Corr_mean),fmt(sh.branch_MAE_delta_mean,4,True)])
table(['数据集','目标','G03−G07 ΔMAE','改善','ΔCorr','G02 正常 Corr','打乱后 Corr','打乱 ΔMAE'],rows)
text("""[Phase 6 的 Other-Shuffle 对照](phase6_other_shuffle.csv)使用相同前三种子，把剩余模态及掩码按相同排列换成其他样本。G02 目标头与原标签的相关性随之降至接近零，G06 的目标输出保持不变。这支持信息来自剩余模态。这里只对 G02 与 G06 有既存干预记录。G07 仍接受联合梯度、完整输入联合训练和局部重建，缺少“阻断交互且关闭分支监督”的交叉对照，无法估计两因素的交互效应。能够传递情感证据也不能证明还原了缺失内容。

## 三、研究洞察

### 分支之间的直接一致性

每个种子、每个条件分别计算原始预测的三对 Pearson，再等权平均。下表为十档均值。MAD 是三对绝对差的样本均值，行内 SD 是每个样本三个分数的总体标准差再对样本平均。联合 Corr 衡量联合预测与真实标签的线性相关。""")
rows=[]
for d in ds:
    for m in M:
        r=row('branch_consistency',d,m,'all10')
        rows.append([label[d],m,*means(r,'r_LA r_LV r_AV'),stat(r,'r_mean'),*means(r,'pair_MAD sample_std_mean joint_Corr')])
table(['数据集','模型','L–A','L–V','A–V','三对平均 r','MAD','行内 SD','联合 Corr'],rows)
text("""G07 在 MOSI 的平均相关已超过 0.90，在 CH-SIMS 仅约 0.49。两个数据集上的差异排除了“只要交互就自然产生同样高的一致性”的强表述。G03 大幅缩小头间分歧，G02 的进一步变化小得多。下表列出关联与准确性是否同步变化。每个单元均比较 G03 与 G07 的同种子结果。""")
rows=[]
for d in ds:
    for c in ('all10','high','whole6'):
        r=paired('paired_consistency',d,'G03-G07',c)
        t=paired('consistency_accuracy',d,'G03-G07',c)
        rows.append([label[d],c,fmt(r.r_mean_delta,4,True)+' ± '+fmt(r.r_mean_delta_std),fmt(r.pair_MAD_delta,4,True),
            int(t.increased_r),int(t.both),int(t.increased_r_worse_MAE)])
table(['数据集','条件','Δ平均 r','ΔMAD','r 增加','同时 MAE 降低','r 增加但 MAE 升高'],rows)
text("""### 从原始预测复核历史估计

等权联合输出 J = (L + A + V)/3。设三头标准差为 σ，配对权重 wᵢⱼ = σᵢσⱼ。直接加权相关为 Σ(wᵢⱼ rᵢⱼ)/Σwᵢⱼ，方差反推为 (9 Var(J) − Σσᵢ²)/(2 Σwᵢⱼ)。两式在等权平均下应一致，普通均值则给三对相同权重。每库先算五个种子 × 六种整模态情形的 30 个计算单元，再等权平均各单元。这里的单元共享测试样本，统计上并不独立。""")
rows=[]
for d in ['mosi','mosei','sims']:
    r=pick('historical_correlation',dataset=d)
    t=row('branch_consistency',d,'G02','all10','G02_all5')
    a=row('branch_consistency',d,'G02','clean','G02_all5')
    h=row('branch_consistency',d,'G02','high','G02_all5')
    rows.append([label[d],fmt(a.r_mean_mean,5),fmt(t.r_mean_mean,5),fmt(h.r_mean_mean,5),
                 *[fmt(r[k],6) for k in ['plain_direct','weighted_direct','weighted_inferred','phase6_inferred']],fmt(r.quoted_approx)])
table(['G02 五种子','完整 r','十档 r','高缺失 r','整模态普通 r','整模态直接加权','本轮反推','历史 SD 反推','原参考'],rows)
text("""历史近似数与六场景加权结果按四位小数一致。90 个计算单元中，直接加权与反推值的最大绝对差小于 10⁻⁷。[复核表](historical_correlation.csv)另列先跨单元合并分子分母的结果，该做法会给输出变化大的条件更高权重。所有一致性统计均在截断前计算。标准差 ≤10⁻¹² 记为常数，介于该值与 0.001 之间记为近常数。近常数仍可能算出有限的数值，但不稳定。涉及任一异常头的相关系数留空，三对均值要求三对齐全。异常仅出现在 G06，共 42 条常数与 12 条近常数分支记录。后者只出现两个不同取值，标准差为 0.000136 至 0.000271。共 90 对 Pearson 留空。详见[异常逐行记录](invalid_correlations.csv)及[分支标准差和有效个数](branch_consistency_by_seed.csv)。

### 一致的分支也会共同犯错

以下把每个分支的十档 MAE 与联合输出并列。末两列为所有样本里三个头给出相同二分类判断、三个头同时给出相同错误判断的比例。""")
rows=[]
for d in ds:
    for m in M:
        r=row('branch_consistency',d,m,'all10')
        vals=[fmt(row('branch_performance',d,m,'all10',branch=k).MAE_mean) for k in ['L','A','V','Joint']]
        rows.append([label[d],m,*vals,fmt(r.binary_agree_pct_mean,2),fmt(r.all_wrong_pct_mean,2)])
table(['数据集','模型','文本','音频','视觉','联合','同判 %','同错 %'],rows)
text("""例如 MOSI 删除文本时，G02 三头平均相关约为 0.973，仍有约 37.6% 的样本三头一起判错。G03 相对 G07 的同错率也会上升，因为分支分歧减少后，原先只有部分头犯错的样本可能变为全体同错。该比例与联合二分类错误率的分母相同、事件不同，不能单独用来排序模型。

**为什么头间变化很大，联合变化却很小。** 对任何样本，给三个头分别加上和为零的偏移，等权联合输出保持不变。仅靠联合目标无法唯一确定每个头应该输出什么。独立情感损失对每个输出都施加约束。可用原始平方误差恒等式检查这一解释，即三头平均平方误差等于联合平方误差加上样本内三头的总体方差。该恒等式适用于截断前的算术平均。下表为补充诊断，正式性能仍采用原 MAE 协议。""")
rows=[]
for d in ds:
    for m in ['G07','G03','G02']:
        r=row('branch_spread',d,m,'all10')
        rows.append([label[d],m,*means(r,'raw_branch_MAE raw_joint_MAE mean_squared_spread offset_component sample_varying_component',5),
                     fmt(r.out_of_range_branch_pct_mean,2)])
table(['数据集','模型','原始单头均 MAE','原始联合 MAE','平均头间方差','均值偏移项','随样本变化项','越界输出 %'],rows)
text("""均值偏移项是每个条件内三头平均分的总体方差，余项是各头相对联合输出的偏差随样本变化的部分。越界指原始分数超出英语 ±3 或中文 ±1。G07 的分歧主要随样本变化，固定偏置无法完全解释。G03 大幅压低这一部分。共享证据让头的输出携带相当重叠的信息，也可能使误差一起出现。只观察输出无法断言原始模态或内部表示可以互相替代。""")
text("""### 冻结预测重组

A 只平均仍有观测的头，B 对三头等权，C 按原始完整率加权，D 用 G02 的逆方差。A、C 全空时回退等权。前三种策略都能用在三种模型上，因此主敏感性指标取每个条件、每个种子的 A/B/C 未舍入 MAE 最大值减最小值，再对条件和种子平均。这避免相反方向的变化在汇总时抵消。D 仅作额外对照。""")
rows=[]
for d in ds:
    for m in ['G07','G03','G02']:
        for c in ['all10','high','whole6','asym4']:
            r=row('fusion_sensitivity',d,m,c)
            rows.append([label[d],m,c,*means(r,'A_MAE B_MAE C_MAE D_MAE',5),stat(r,'ABC_MAE_range',5),
                fmt(r.ABC_prediction_range_mean,5)])
table(['数据集','模型','条件','A','B','C','D','ABC 的 MAE 极差','逐样本预测极差'],rows)
text("""G07 到 G03，整模态 MAE 极差在 MOSI 从约 0.0474 降至 0.0101，在 CH-SIMS 从约 0.0297 降至 0.0029。十档、高缺失、整模态和四种非对称的组均值在两库每个配对种子都缩小，见[逐种子融合变化](paired_fusion_by_seed.csv)。完整率相似时各策略本来就可能接近，所以更应重视整模态与非对称场景。

G07 的等权平均常能抵消单头误差，只使用可见分支可能破坏这种抵消。G03 在整模态下的 A 均值反而略优于 B。对于 G02，逆方差没有在两库所有场景稳定胜过等权。可把等权作为简单默认方案。重组后的敏感性降低同时受到预测尺度、分歧和缺失模式的影响，不能据此建立“一致性上升直接导致准确率提高”的因果关系。

### 五项假设与写作定位""")
hypotheses=[
 ['H1','交互补偿受损分支','强支持','G02 对 G06 十档 MAE 六对均下降，G06 目标头近常数，打乱其他模态后 G02 的标签相关接近零。','交互也改善可见头，缺失长度和标记可能保留弱信号。没有验证原模态内容重建。','核心机制，限定为情感证据传递。'],
 ['H2','独立监督改善受损分支预测','MAE 强支持，相关性有条件','G03 比 G07 在 18 个库、目标与种子的配对中均降低缺失头 MAE。MOSI 缺音频 Corr 几乎不变。','联合目标允许偏差抵消。两路监督同时开启，无法区分路径，也可能主要纠正输出尺度。','核心训练贡献，强调单头数值准确性。'],
 ['H3','独立监督提升一致性','强支持','十档平均 r 在 MOSI 从 0.903 升至 0.985，在 CH-SIMS 从 0.494 升至 0.977，MAD 同降。','所有头拟合同一标签会形成冗余，还可能同步犯错。','核心实证发现，不能充当主任务收益的替代指标。'],
 ['H4','一致准确的分支降低融合依赖','支持敏感性现象，因果解释有限','整模态 ABC 误差极差约从 0.0474 降至 0.0101、从 0.0297 降至 0.0029，高缺失与非对称同向。','头间距离收缩会机械地压缩加权组合范围。只检验固定公式，没有比较所有可学习融合器。','推理简化依据，保留等权并报告例外。'],
 ['H5','不确定性强化困难缺失学习','部分支持','G02 对 G03 的高缺失 MAE 降低 0.01224 和 0.00429，整模态平均均变差。固定方差未稳定落后。','方差头和 Beta-NLL 同时引入，梯度尺度随之改变。','辅助训练策略，独立贡献证据不足。']]
write(Q/'hypothesis_evaluation.csv',[dict(zip(['id','hypothesis','support','evidence','alternative','paper_position'],h)) for h in hypotheses])
table(['编号','命题','支持程度','实验证据','其他解释','论文定位'],hypotheses)
text("""**最终选择 B。** 统一主线成立到“交互提供证据，独立监督让每个头的分数更可信，简单聚合因而更稳定”这一步。把“分支监督创造了缺失分支的全部判别力”“分支越一致，最终预测就越准确”“异方差学习必不可少”写成主张都会超出证据。建议保留 G02 的原始冻结结果，同时把 G03 作为能更直接说明机制的对照。无需根据测试分数重新指定模型。

### 可复核性与限制

- 所有三个种子的差值都是描述统计。同种子配对同时固定训练随机性和测试掩码。两库各只有三对，双侧精确符号翻转检验最小 p 为 0.25。未作跨指标显著性宣称，也不把不同缺失率或重复样本当成独立重复。MOSEI 仅用于 G02 五种子一致性和总体性能复核，G07 的结论只覆盖前两库。
- 首次导出在写盘前要求 GPU 的 FP32 均值与 CPU NumPy 逐位相同，导致 G07 的 MOSI、CH-SIMS 1111 以及 G02 的 MOSEI 1111、1114 首个导出任务中止。在原始冻结记录下对这四个任务重复相同推理。其他 29 份预测一次导出成功。仅将导出检查改为最大绝对误差 ≤5×10⁻⁷，并记录新旧脚本哈希。首次未写出正式分数，保留每组唯一一份正式记录，未根据测试结果调参、改选权重或修改预测。见[修正记录](export_fix.json)。""")
text(f"""- [独立核验](verification.json)覆盖 33 份逐样本记录、{ver['protocol_A_B_rows']:,} 个主协议样本与条件组合。含额外诊断共 {ver['raw_sample_condition_rows']:,} 条。CPU 与 GPU 均值的最大差为 {ver['max_cpu_gpu_mean_difference']:.3g}。534 个联合预测条件复算的最大指标差为 {ver['max_replay_delta']:.3g}，Phase 6 原始 504 行分支、240 行融合记录的校验最大差为 {ver['p3_max_delta']:.3g}。全部比较均用相同顺序、标签和原始完整率。
- [复现说明和字段口径](REPRODUCE.md) · [运行清单](run_manifest.csv) · [配对变化](paired_changes.csv) · [逐种子配对变化](paired_changes_by_seed.csv) · [单头与联合表现](branch_performance.csv) · [完全缺失目标](missing_branch_predictability.csv) · [分支一致性](branch_consistency.csv) · [融合敏感性](fusion_sensitivity.csv) · [假设表](hypothesis_evaluation.csv) · [原始预测](predictions/)""")
(Q/'PHASE7_FINAL_REPORT.md').write_text('\n'.join(out).rstrip()+'\n',encoding='utf-8')
print('report complete')
