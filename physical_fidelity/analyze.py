"""Summaries and paired bootstrap. Inputs are real packet outcomes; do not pool cohorts."""
import argparse,json,math
from pathlib import Path
import numpy as np
import pandas as pd
p=argparse.ArgumentParser()
p.add_argument('results',type=Path)
a=p.parse_args()
d=a.results
methods=['enum16','calibrated','joint']
metrics=['weighted','coding','total','energy_pct','spectrum','vort','vort_roi','div','disp','position']
summary=[]
contrasts=[]
count=0
seed=20261214
rng=np.random.default_rng(seed)
arm_names=['joint','calibrated']
def estimate(v):
    # Dimensions are replicate x method x metric. Input rows are squared errors except energy and spectrum.
    out=v.copy()
    for k,name in enumerate(metrics):
        if name not in ('energy_pct','spectrum'):out[...,k]=np.sqrt(out[...,k])
    return out
for cohort in ['source','external','poseidon','additional']:
    name=d/(cohort+'.csv.gz')
    df=pd.read_csv(name,keep_default_na=True)
    assert set(df.method)==set(methods)
    count+=len(df)
    for (flow,B),x in df.groupby(['flow','B'],sort=True):
        dims=['stratum','cluster']
        n=len(x)//3
        assert len(x)==n*3 and len(x.window.unique())==n
        counts=x.groupby(dims+['method']).size().unstack()[methods]
        assert counts.eq(counts.iloc[:,0],axis='index').all().all()
        size=counts.iloc[:,0].to_numpy()
        ids=counts.index
        valid=[k for k in metrics if x[k].notna().any()]
        assert not x[valid].isna().any().any(), (flow,B,x[valid].isna().sum())
        assert len(valid) in (8,9)
        totals=[]
        for method in methods:
            subset=x[x.method==method]
            totals.append(subset.groupby(dims)[metrics].sum(min_count=1).reindex(ids).to_numpy())
        sums=np.stack(totals,axis=1)
        value=estimate(sums.sum(axis=0)/n)
        R=10000
        mult=np.zeros((R,len(ids)))
        for s in ids.get_level_values(0).unique():
            idx=np.flatnonzero(ids.get_level_values(0)==s)
            mult[:,idx]=rng.multinomial(len(idx),[1/len(idx)]*len(idx),size=R)
        boot=estimate(((mult@sums.reshape(len(ids),-1))/(mult@size)[:,None]).reshape(R,3,len(metrics)))
        base=dict(cohort=cohort,flow=flow,B=B,n=n,units=len(ids))
        for i,m in enumerate(methods):
            subset=x[x.method==m]
            summary.append(dict(**base,method=m,prefix=','.join(str(q) for q in sorted(subset.m.unique())),bits=','.join(str(q) for q in sorted(subset.p.unique())),**dict(zip(metrics,value[i]))))
        for j,base_idx in ((2,0),(1,0),(2,1)):
            for l,k in enumerate(metrics):
                if k not in valid:continue
                ref=value[base_idx,l]
                delta=boot[:,j,l]-boot[:,base_idx,l]
                pct=100*delta/boot[:,base_idx,l]
                low,high=np.quantile(delta,[.025,.975])
                plo,phi=np.quantile(pct,[.025,.975])
                diff=value[j,l]-ref
                contrasts.append(dict(**base,method=methods[j],vs=methods[base_idx],metric=k,ref=ref,point=value[j,l],difference=diff,lo=low,hi=high,percent=100*diff/ref,p_lo=plo,p_hi=phi))
assert count==(468+1302+384+384)*3*3
s=pd.DataFrame(summary)
q=pd.DataFrame(contrasts)
assert len(s)==108
s.to_csv(d/'summary.csv',index=False,float_format='%.15g')
q.to_csv(d/'paired.csv',index=False,float_format='%.15g')
shares=[]
for f in ('NS-BB','NS-SVS'):
 t=s[(s.flow==f)&(s.cohort=='additional')&(s.B==288)].set_index('method')
 e,c,j=t.loc[methods,'weighted']
 shares.append({'family':f,'share':100*(e-c)/(e-j),'joint_vs_enum16':100*(e-j)/e,'joint_vs_fixed':100*(c-j)/c})
print(shares)
pd.DataFrame(shares).to_csv(d/'contributions.csv',index=False)
print('Packet records',count,'summaries',len(s),'contrasts',len(q))
print(s[s.B==288][['flow','cohort','units','method','prefix','bits','weighted','total','energy_pct','spectrum','vort','div','disp']].round(5).to_string(index=False))
