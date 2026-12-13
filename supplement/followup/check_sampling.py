"""Post-hoc matched comparisons on the v1.1.0 Poseidon windows.

Usage: python -B check_sampling.py WindField_Code_Data_Results.zip
Requires Python >=3.11, NumPy and pandas. Output is written beside this script.
No forecast refitting. The 'other_family' lookup is derived using coding errors
only in the other family. The 'LOTO' lookup leaves one whole target trajectory
out when selecting a prefix for each sampling cell. Choice is based on the
weighted coding MSE, never the downstream metric. Ordered cells are (space,time)
= (1,1),(1,2),(2,1),(2,2),(4,1),(4,2). Ties favor larger prefixes. For each
trajectory the six windows receive equal weight. Positive gains mean the adaptive
codec reduces RMSE. Conditional percentile intervals resample only the 32 target
trajectories with the source lookup frozen, no fitting uncertainty. No intervals
are assigned to target-selected 'best_global' or overlapping LOTO fits.
"""
from pathlib import Path
import sys, hashlib, zipfile
import pandas as pd
import numpy as np
file=Path(sys.argv[1])
with file.open('rb') as f:
    assert hashlib.file_digest(f,'sha256').hexdigest()=='e2645cccceaf1864c9df5e88f4b83c44aec2ffe9f6b26a7e4292598cc1c4839a'
rows=[]
families=['NS-BB','NS-SVS']
metrics=['weighted','total','disp','position']
def gather(x,ix):
    return np.take_along_axis(x,np.broadcast_to(ix,x.shape[:2])[:,:,None,None],axis=2)[:,:,0,:]
def best(x):
    return 3-np.argmin(x[...,::-1],axis=-1)
def rmse(x):
    return np.sqrt(x.mean(axis=(0,1)))
with zipfile.ZipFile(file) as z:
    for label,suffix,pre,arm in [('direct','','m','adaptive'),('enumerative','_rank','e','enum')]:
        d=pd.read_csv(z.open('adaptive/results/new'+suffix+'.csv.gz'),compression='gzip')
        modes=[pre+str(i) for i in range(1,5)]
        d=d[(d.predictor=='full') & d.arm.isin([*modes,arm])]
        assert not d.duplicated(['flow','window','budget','arm']).any()
        assert set(d.flow)==set(families) and len(d)==2*32*6*5*3
        for B in [160,288,544]:
            items={}
            for f in families:
                part=d[(d.flow==f)&(d.budget==B)]
                trajectories=sorted(part.cluster.unique())
                assert len(trajectories)==32
                keys=['cluster','crop','stride','arm']
                ix=pd.MultiIndex.from_product([trajectories,[1,2,4],[1,2],modes+[arm]],names=keys)
                data=part.set_index(keys).reindex(ix)[metrics].to_numpy().reshape(32,6,5,4)
                assert np.isfinite(data).all() and (data>=0).all()
                np.testing.assert_allclose(data[:,:,4,0],data[:,:,:4,0].min(axis=2),rtol=2e-5,atol=2e-9)
                items[f]=data
            for idx,f in enumerate(families):
                src=families[1-idx]
                x=items[f][:,:,:4,:]
                adaptive=items[f][:,:,4,:]
                coding=x[:,:,:,0]
                lookup=best(items[src][:,:,:4,0].mean(axis=0))
                loo=best((coding.sum(axis=0,keepdims=True)-coding)/31)
                options={'four':3,'best_global':best(coding.mean(axis=(0,1))),'other_family':lookup,'LOTO':loo}
                boot=np.random.default_rng(20261213+idx).integers(0,32,size=(10000,32))
                for ref,choice in options.items():
                    refdata=gather(x,choice)
                    gain=100*(1-rmse(adaptive)/rmse(refdata))
                    a=adaptive.mean(axis=1)
                    b=refdata.mean(axis=1)
                    interval=np.full((2,4),np.nan)
                    if ref in ('other_family','four'):
                        draws=100*(1-np.sqrt(a[boot].mean(axis=1)/b[boot].mean(axis=1)))
                        interval=np.quantile(draws,[0.025,0.975],axis=0)
                    for k,metric in enumerate(metrics):
                        rows.append(dict(codec=label,flow=f,budget=B,reference=ref,metric=metric,
                            prefixes='per held-out trajectory' if ref=='LOTO' else '/'.join(map(str,np.atleast_1d(choice+1))),
                            reference_RMSE=rmse(refdata)[k],adaptive_RMSE=rmse(adaptive)[k],adaptive_gain_pct=gain[k],
                            conditional_low_pct=interval[0,k],conditional_high_pct=interval[1,k],
                            adaptive_wins=int((a[:,k]<b[:,k]-1e-9).sum()),ties=int(np.isclose(a[:,k],b[:,k],rtol=0,atol=1e-9).sum())))
results=pd.DataFrame(rows)
results.to_csv(Path(__file__).with_name('sampling_controls.csv'),index=False,float_format='%.10g',encoding='utf-8-sig')
print(results.query("reference=='other_family' and metric=='weighted'").round(5).to_string(index=False))
print(results.query("codec=='direct' and budget==288 and reference!='best_global'").round(5).to_string(index=False))
