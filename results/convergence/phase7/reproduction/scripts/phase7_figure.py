"""Plot paired changes by rate directly from the archived per-seed tables."""
from html import escape
from pathlib import Path
import csv
import numpy as np
Q=Path(__file__).resolve().parents[1]/'results/convergence/phase7'
def grid(fn,k,ds):
    with (Q/f'{fn}_by_seed.csv').open() as f:
        data={(int(r['seed']),r['condition']):float(r[k]) for r in csv.DictReader(f)
              if r['contrast']=='G03-G07' and r['dataset']==ds}
    return np.array([[data[s,f'{i/10:.1f}'] for i in range(10)] for s in [1111,1112,1113]])

def main():
    out=['<svg xmlns="http://www.w3.org/2000/svg" width="1140" height="724" viewBox="0 0 1140 724" role="img" aria-labelledby="title desc">',
         '<title id="title">从 G07 到 G03 的配对变化</title><desc id="desc">分支相关在两库所有配对档位上升。联合 MAE 的改善随缺失率和种子变化。</desc>',
         '<rect width="1140" height="724" rx="16" fill="#f8fafc"/>',
         '<g font-family="Segoe UI, Microsoft YaHei, PingFang SC, sans-serif" fill="#182c40">']
    def text(x,y,s,size=15,weight=400,color='#182c40',anchor='start'):
        out.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{color}" text-anchor="{anchor}">{escape(s)}</text>')
    def line(x1,y1,x2,y2,color,width=1):
        out.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{width}"/>')
    text(34,41,'加入分支监督后的变化',26,700)
    text(34,70,'G03 减 G07     /     相同三个种子逐档配对',16,400,'#506579')
    line(748,49,788,49,'#133d55',4)
    text(799,55,'三种子均值',16)
    line(932,49,972,49,'#9fafc2',1.8)
    text(984,55,'单个种子',16)
    for col,ds in enumerate(['mosi','sims']):
        left=102+552*col
        w,h=432,187
        text(left+w/2,114,['MOSI','CH-SIMS'][col],21,700,anchor='middle')
        for row,(name,key,title,color,lo,hi,ticks) in enumerate([
            ('paired_consistency','r_mean','三对分支平均相关变化   ↑ 越高越一致','#087d76',0,.70,[0,.2,.4,.6]),
            ('paired_changes','MAE','联合 MAE 变化   ↓ 低于零表示改善','#a64b20',-.06,.02,[-.06,-.04,-.02,0,.02])]):
            top=176+row*287
            x=lambda i:left+i*w/9
            y=lambda n:top+h*(hi-n)/(hi-lo)
            text(left,top-22,title,16,600,color)
            out.append(f'<rect x="{left}" y="{top}" width="{w}" height="{h}" fill="white"/>')
            for v in ticks:
                line(left,y(v),left+w,y(v),'#6c8295' if v==0 else '#dfe6ed',1.5 if v==0 else 1)
                text(left-12,y(v)+5,f'{v:.2f}' if v else '0',14,400,'#506579','end')
            for i in range(10):
                text(x(i),top+h+22,f'{i/10:.1f}',14,400,'#506579','middle')
            val=grid(name,key,ds)
            assert val.min()>=lo and val.max()<=hi
            for i,series in enumerate([*val,val.mean(0)]):
                points=' '.join(f'{x(j):.2f},{y(n):.2f}' for j,n in enumerate(series))
                out.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="{3.5 if i==3 else 1.6}" stroke-linejoin="round" opacity="{1 if i==3 else .31}"/>')
                if i==3:
                    for j,n in enumerate(series):
                        out.append(f'<circle cx="{x(j):.2f}" cy="{y(n):.2f}" r="4.6" fill="{color}" stroke="white" stroke-width="1.2"/>')
    text(570,705,'随机缺失率',16,500,'#506579','middle')
    out.append('</g></svg>')
    (Q/'paired_by_rate.svg').write_text('\n'.join(out)+'\n',encoding='utf8')

if __name__=='__main__':
    main()
