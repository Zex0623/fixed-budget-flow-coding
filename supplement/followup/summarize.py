"""Summaries and matched whole-trajectory contrasts. Study membership is never pooled."""
from pathlib import Path
import numpy as np,pandas as pd
here=Path(__file__).resolve().parent
root=here/'results'
metrics=['weighted','coding','total','disp','position']
groups={}
rows=[];cont=[];fixed=[]
for cohort,count in [('source',468),('external',1302),('poseidon',384),('original',768),('additional',384)]:
    df=pd.read_csv(root/(cohort+'.csv.gz'))
    assert not df.duplicated(['flow','window','B','method']).any()
    assert len(df[df.method=='joint'])==3*count
    assert np.isfinite(df[['weighted','coding','total']]).all().all()
    groups[cohort]=df
    for (name,b,method),g in df.groupby(['flow','B','method']):
        rows.append(dict(cohort=cohort,flow=name,B=b,method=method,n=len(g),K=g.K.mean(),p=g.p.mean(),m=g.m.mean(),**(g[metrics].mean()**.5).to_dict()))
pd.DataFrame(rows).to_csv(root/'summary.csv',index=False,float_format='%.11g')
rng=np.random.default_rng(20261213)
def contrast(cohort,name,b,arm,group):
    cases=group[group.method=='joint'].sort_values('window')
    base=group[group.method==arm].sort_values('window')
    assert np.array_equal(cases.window,base.window)
    assert (cases.weighted.values<=base.weighted.values*1.00003+1.e-9).all()
    x=cases[metrics].to_numpy(); y=base[metrics].to_numpy()
    z=cases.groupby('cluster')[metrics].mean().to_numpy()
    t=base.groupby('cluster')[metrics].mean().to_numpy()
    assert len(z) in [32,16] and np.isfinite(z).all() and np.isfinite(t).all()
    assert np.allclose(z.mean(0),x.mean(0))
    pick=rng.integers(0,len(z),(10000,len(z)))
    aa=np.sqrt(z[pick].mean(axis=1))
    bb=np.sqrt(t[pick].mean(axis=1))
    for j,metric in enumerate(metrics):
        a0=np.sqrt(x[:,j].mean());b0=np.sqrt(y[:,j].mean())
        lo,hi=np.percentile(aa[:,j]-bb[:,j],[2.5,97.5])
        pl,ph=np.percentile(100*(1-aa[:,j]/bb[:,j]),[2.5,97.5])
        cont.append(dict(cohort=cohort,flow=name,B=b,comparison=arm,metric=metric,trajectories=len(z),
                         reference=b0,joint=a0,change=a0-b0,lo=lo,hi=hi,gain=100*(1-a0/b0),gain_low=pl,gain_high=ph))
for cohort in ['poseidon','original','additional']:
    df=groups[cohort]
    for (name,b),g in df.groupby(['flow','B']):
        for arm in ['enum16','fixed8','four']:contrast(cohort,name,b,arm,g)
        cand=g[g.method.str.startswith('m')]
        joint=g[g.method=='joint'].sort_values(['cluster','window'])
        if cohort=='additional':
            train=groups['original']
            train=train[(train.B==b)&(train.flow==name)&(train.method.str.startswith('m'))]
            cfg=train.groupby('method').weighted.mean().idxmin()
            contrast(cohort,name,b,cfg,g)
            table=cand[cand.method==cfg].sort_values(['cluster','window'])
            assert np.array_equal(table.window,joint.window)
            m=joint.m.to_numpy().reshape(16,12);p=joint.p.to_numpy().reshape(16,12)
            same=(m==table.m.iloc[0]) & (p==table.p.iloc[0])
            fixed.append(dict(flow=name,B=b,config=cfg,same=same.sum(),switches=((np.diff(m)!=0)|(np.diff(p)!=0)).sum()))
            past=joint[['cluster','issue','m','p']].copy()
            past.issue+=1
            prev=cand.merge(past,on=['cluster','issue','m','p'])
            prev['method']='previous'
            assert len(prev)==176
            contrast(cohort,name,b,'previous',pd.concat([joint[joint.issue>5],prev]))
        if cohort=='poseidon':
            train=df[(df.B==b)&(df.flow!=name)&df.method.str.startswith('m')]
            keys=['space_stride','time_stride']
            tune=train.groupby(keys+['method'],as_index=False).weighted.mean()
            lookup=tune.loc[tune.groupby(keys).weighted.idxmin(),keys+['method']]
            policy=cand.merge(lookup,on=keys+['method'])
            assert len(policy)==192
            policy['method']='cross'
            contrast(cohort,name,b,'cross',pd.concat([joint,policy]))
pd.DataFrame(fixed).to_csv(root/'fixed.csv',index=False)
pd.DataFrame(cont).to_csv(root/'contrasts.csv',index=False,float_format='%.11g')
seeds=pd.read_csv(root/'seed_summary.csv')
full=seeds.query("seed==11 and predictor=='full'").sort_values('flow')
a=pd.DataFrame(rows)
b=a[a.cohort.isin(['poseidon','external']) & (a.B==288)&(a.method=='joint')].sort_values('flow')
np.testing.assert_allclose(full[metrics].to_numpy(),b[metrics].to_numpy(),rtol=1e-8)
print('Totals',len(rows),len(cont),'seed 11 verified for all 5 transfers')
