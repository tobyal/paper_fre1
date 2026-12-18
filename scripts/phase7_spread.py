"""Descriptive discarded-contrast energy and sample errors, no adjustments to predictions."""
from pathlib import Path
import numpy as np
import pandas as pd
from summarize_phase7 import Q, R, KEY, RATES, B, summary, bands, write_df, load

def main():
    rows=[]
    for r in load('run_manifest').itertuples():
        if r.model=='G02_fixedvar':
            continue
        with np.load(R/r.predictions,allow_pickle=False) as a:
            y=a['y'].astype(float)
            inputs=a['uni_mu'].astype(float)
            for i,c in enumerate(a['condition']):
                if c not in RATES+B:
                    continue
                x=inputs[i]
                mean=x.mean(1)
                contrasts=x-mean[:,None]
                total=np.mean(contrasts**2)
                offset=np.mean(contrasts.mean(0)**2)
                variable=np.mean(contrasts.var(0))
                assert abs(total-offset-variable)<1e-12
                raw_branch_mse=np.mean((x-y[:,None])**2)
                raw_joint_mse=np.mean((mean-y)**2)
                assert abs(raw_branch_mse-raw_joint_mse-total)<1e-12
                limit=1 if r.dataset=='sims' else 3
                row=dict(dataset=r.dataset,model=r.model,seed=r.seed,condition=c,
                    raw_branch_MAE=np.abs(x-y[:,None]).mean(),raw_joint_MAE=np.abs(mean-y).mean(),
                    raw_branch_MSE=raw_branch_mse,raw_joint_MSE=raw_joint_mse,mean_squared_spread=total,
                    offset_component=offset,sample_varying_component=variable,
                    pred_std_joint=mean.std(),out_of_range_joint_pct=100*(abs(mean)>limit).mean(),
                    out_of_range_branch_pct=100*(abs(x)>limit).mean())
                for j,k in enumerate('LAV'):
                    row['raw_mean_error_'+k]=(x[:,j]-y).mean()
                    row['pred_std_'+k]=x[:,j].std()
                    row['out_of_range_'+k+'_pct']=100*(abs(x[:,j])>limit).mean()
                rows.append(row)
    z=pd.DataFrame(rows)
    write_df('branch_spread_by_seed',z)
    write_df('branch_spread',summary(bands(z)))
    print('Dispersion and raw error identity verified',len(rows))

if __name__=='__main__':
    main()
