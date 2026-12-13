"""Paired whole-trajectory summaries for the scientific control packets."""
from pathlib import Path
import argparse
import pandas as pd,numpy as np
here=Path(__file__).resolve().parent
ap=argparse.ArgumentParser()
ap.add_argument('--out',type=Path,default=here/'results')
args=ap.parse_args()
p=args.out
frames=[]
for stage,filename in [('direct','windows.csv.gz'),('sensitivity','sensitivity_windows.csv.gz'),('axes','axis_windows.csv.gz')]:
    d=pd.read_csv(p/filename,dtype={'sha256':str,'rate_or_abs':str})
    d['stage']=stage
    frames.append(d)
d=pd.concat(frames,ignore_index=True)
metrics=['weighted','coding','total','disp','position']
key=['flow','budget','method','layout','weight']
assert not d.duplicated(key+['window']).any()
assert (d[d.fit.eq(1)].bytes<=d[d.fit.eq(1)].budget).all()
assert np.isfinite(d[d.fit.eq(1)][metrics[:3]]).all().all()
assert d[d.fit.eq(0)][metrics].isna().all().all()
assert d.groupby(key).size().eq(192).all()
assert d.groupby(key+['trajectory']).size().eq(6).all()
assert d.groupby(key+['trajectory','temporal_stride','spatial_stride']).size().eq(1).all()
reports=[];effects=[]
for (flow,b),data in d.groupby(['flow','budget']):
    blocks=np.random.default_rng(20261213).multinomial(32,np.full(32,1./32),size=10000).astype('f8')
    refs={m:data[data.method==m].sort_values(['trajectory','temporal_stride','spatial_stride']) for m in ['adaptive','enum']}
    for (m,layout,wt),g in data.groupby(['method','layout','weight']):
        g=g.sort_values(['trajectory','temporal_stride','spatial_stride'])
        a=g[metrics].to_numpy(dtype=float)
        ok=np.isfinite(a)
        assert len(g)==192
        n=ok.sum(axis=0)
        means=np.sqrt(np.divide(np.nansum(a,axis=0),n,out=np.full(len(n),np.nan),where=n>0))
        info=dict(flow=flow,budget=b,method=m,layout=layout,weight=wt,stage=g.stage.iloc[0],
                  n=192,fits=int(g.fit.sum()),failed=int(192-g.fit.sum()),valid_centroids=int(n[3]),
                  min_bytes=g.bytes.min(),median_bytes=g.bytes.median(),max_bytes=g.bytes.max(),
                  mean_bytes=g.bytes.mean(),min_trials=g.trials.min(),max_trials=g.trials.max(),
                  **dict(zip(metrics,means)))
        reports.append(info)
        if m in ('adaptive','enum'):
            continue
        for arm,c in refs.items():
            assert np.array_equal(g.window,c.window)
            x=c[metrics].values
            valid=np.isfinite(a)&np.isfinite(x)
            s=np.where(valid,x,0).reshape(32,6,-1).sum(axis=1)
            t=np.where(valid,a,0).reshape(32,6,-1).sum(axis=1)
            counts=valid.reshape(32,6,-1).sum(axis=1)
            dk=blocks@counts
            R=np.sqrt(np.divide(blocks@s,dk,where=dk>0,out=np.full(dk.shape,np.nan)))
            A=np.sqrt(np.divide(blocks@t,dk,where=dk>0,out=np.full(dk.shape,np.nan)))
            for i,metric in enumerate(metrics):
                if not counts[:,i].sum():
                    continue
                nobs=int(counts[:,i].sum())
                xu=np.sqrt(s[:,i].sum()/nobs);yu=np.sqrt(t[:,i].sum()/nobs)
                diff=R[:,i]-A[:,i]
                finite=np.isfinite(diff)
                lo,hi=np.quantile(diff[finite],[.025,.975])
                prior=finite&(A[:,i]>0)
                lo_pct,hi_pct=np.quantile(100*(R[prior,i]/A[prior,i]-1),[.025,.975]) if prior.any() else (np.nan,np.nan)
                effects.append(dict(flow=flow,budget=b,arm=arm,reference=m,layout=layout,weight=wt,metric=metric,
                                    paired_n=nobs,clusters=int((counts[:,i]>0).sum()),valid_draws=int(finite.sum()),
                                    arm_rmse=xu,reference_rmse=yu,difference=xu-yu,lo=lo,hi=hi,
                                    percent=(100*(xu/yu-1) if yu>0 else np.nan),pct_lo=lo_pct,pct_hi=hi_pct))
summary=pd.DataFrame(reports)
eff=pd.DataFrame(effects)
summary.to_csv(p/'summary.csv',index=False,float_format='%.12g')
eff.to_csv(p/'paired.csv',index=False,float_format='%.12g')
pool=summary.loc[summary.method.isin(['zfp','sz3','sperr']) & summary.fits.eq(192)].copy()
best=pool.sort_values(['weighted','layout','weight']).groupby(['flow','budget','method']).head(1).sort_values(['flow','budget','method'])
best.to_csv(p/'best_complete.csv',index=False,float_format='%.12g')
print('total',len(d),'successful',d.fit.sum(),'unique trajectories per family',d.groupby('flow').trajectory.nunique().to_dict())
print(best[['flow','budget','method','layout','weight','median_bytes','weighted','coding','total','disp']].round(4).to_string(index=False))
