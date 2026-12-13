"""Test frozen per-family, per-budget layouts on additional trajectories only."""
from run_scientific import *
import run_sensitivity as standard
import run_axes as axis
import pandas as pd

def evaluate():
    sys.path.insert(0,str(args.followup.resolve()))
    from precision import PrecisionCodec
    ref=args.reference or (args.followup/'results/additional.csv.gz')
    table=pd.read_csv(ref)
    table=table[table.method.eq('joint')].set_index(['flow','cluster','issue','window','B'])
    assert table.index.is_unique and len(table)==1152
    protocol=json.loads((HERE/'heldout_protocol.json').read_text('utf8'))
    fixed=protocol['options']
    assert len(fixed)==18 and len({(x['flow'],x['budget'],x['method']) for x in fixed})==18
    with np.load(args.additional,allow_pickle=False) as f:
        d={k:f[k] for k in f.files}
    roi=d['roi'].astype(bool)
    w=d['weight'].astype('f4')
    W=w.astype('f8')**2; W/=W.mean()
    scale=float(d['scale']);mu=d['mu'].reshape(2,1,1)
    codec=PrecisionCodec((4,2,24,32),w)
    rows=[]
    checks=[]
    ids=set()
    for j,x in enumerate(d['forecast']):
        if j%64==0:print('additional',j,flush=True)
        src=str(d['family'][j]);traj=int(d['trajectory'][j]);issue=int(d['issue'][j])
        assert 1129<=traj<=1144 and 5<=issue<=16
        assert d['stride'][j]==1 and d['spatial_stride'][j]==2
        assert (src,traj,issue) not in ids
        ids.add((src,traj,issue))
        forecast=x.astype('f8')
        T=d['truth'][j].astype('f8')
        vu,lu=1000/d['speed'][j],1000/d['length'][j]
        dx=d['spacing'][j];tv=centroid(T,roi,dx)
        assert tv is not None
        def measure(y):
            assert y.shape==x.shape and np.isfinite(y).all()
            y=y.astype('f8')
            cc=(y-forecast)**2*(vu*scale)**2
            phy=y*scale+mu
            e=((phy-T)*vu)**2
            loc=centroid(phy,roi,dx)
            if loc is None:disp=pos=np.nan
            else:
                dd=(loc-tv)*lu
                disp=np.sum((dd[-1]-dd[0])**2)
                pos=np.sum(dd**2,axis=1).mean()
            return [(W*cc).mean(),cc.mean(),e.mean(),disp,pos]
        def row(m,b,mode,weighted,pkt,values,k='',trials=1):
            record=dict(flow=src,trajectory=traj,issue=issue,window=j,budget=b,method=m,layout=mode,weight=weighted,
                        bytes=len(pkt) if pkt is not None else np.nan,fit=int(pkt is not None),rate_or_abs=k,
                        trials=trials,sha256=sha(pkt) if pkt is not None else '')
            record.update(dict(zip(METRICS,values)))
            rows.append(record)
        pool=codec.candidates(x)
        for b in BUDGETS:
            candidate=max((key for key in pool if key[0]==b),key=lambda key:(pool[key][0],key[1],key[2]))
            pkt=codec.pack(candidate,pool[candidate])
            assert len(pkt)==b
            values=measure(codec.decode(pkt))
            old=table.loc[(src,traj,issue,j,b)]
            assert int(old.m)==candidate[1] and int(old.p)==candidate[2]
            compare=old[list(METRICS)].to_numpy(dtype=float)
            np.testing.assert_allclose(values,compare,rtol=1e-9,atol=1e-10)
            checks.append(float(np.nanmax(np.abs(compare-values))))
            row('joint',b,'native','weighted',pkt,values)
        for opt in fixed:
            if opt['flow']!=src:continue
            m=opt['method'];b=opt['budget'];mode=opt['layout'];weighted=opt['weight']
            root_weight=w if weighted=='weighted' else np.ones_like(w)
            format_module=axis if mode in axis.SHAPES else standard
            aux,parts=format_module.arrange(x*root_weight,mode)
            assert len(parts)==1 and len(aux)==8
            limit=b-len(aux)
            res=standard.streams(parts[0],m,[limit],mode.endswith('swap'))
            if limit not in res:
                row(m,b,mode,weighted,None,[np.nan]*len(METRICS),trials=np.nan)
                continue
            dat,y,setting,n=res[limit]
            pkt=aux+dat
            assert len(pkt)<=b
            decoded=format_module.recover([y],mode,pkt[:8])/root_weight
            row(m,b,mode,weighted,pkt,measure(decoded),setting,n)
    assert len(ids)==384 and len(checks)==1152
    d=pd.DataFrame(rows)
    assert len(d)==4608 and (d.groupby(['flow','budget','method','trajectory']).size()==12).all()
    d.to_csv(out/'heldout_windows.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    stats=[];effects=[]
    for (flow,b),data in d.groupby(['flow','budget']):
        base=data[data.method=='joint'].sort_values(['trajectory','issue'])
        rng=np.random.default_rng(20261213)
        indices=rng.integers(0,16,size=(10000,16))
        for method,g in data.groupby('method'):
            g=g.sort_values(['trajectory','issue'])
            assert np.array_equal(g.window,base.window)
            assert g.layout.nunique()==g.weight.nunique()==1
            tags=dict(flow=flow,budget=b,method=method,layout=g.layout.iloc[0],weight=g.weight.iloc[0])
            stats.append(dict(**tags,n=len(g),fits=g.fit.sum(),failed=len(g)-g.fit.sum(),
                 valid_centroids=g.disp.count(),min_bytes=g.bytes.min(),median_bytes=g.bytes.median(),
                 max_bytes=g.bytes.max(),**{m:np.sqrt(g[m].mean()) for m in METRICS}))
            if method=='joint':continue
            for metric in METRICS:
                valid=(g[metric].notna().values & base[metric].notna().values).reshape(16,12)
                if not valid.any():continue
                totals=valid.sum(axis=1)
                cnt=totals[indices].sum(axis=1)
                def sample(frame):
                    values=frame[metric].to_numpy().reshape(16,12)
                    sums=np.where(valid,values,0.).sum(axis=1)
                    point=np.sqrt(sums.sum()/totals.sum())
                    sim=sums[indices].sum(axis=1)
                    return point,np.sqrt(sim[cnt>0]/cnt[cnt>0])
                joint,R=sample(base);control,A=sample(g)
                lo,hi=np.quantile(R-A,[.025,.975])
                low,high=np.quantile(100*(R/A-1),[.025,.975])
                effects.append(dict(**tags,metric=metric,n=valid.sum(),clusters=(totals>0).sum(),
                       joint=joint,reference=control,difference=joint-control,lo=lo,hi=hi,
                       percent=100*(joint/control-1),pct_lo=low,pct_hi=high,draws=len(A)))
    results=pd.DataFrame(stats)
    results.to_csv(out/'heldout_summary.csv',index=False,float_format='%.12g')
    paired=pd.DataFrame(effects)
    paired.to_csv(out/'heldout_paired.csv',index=False,float_format='%.12g')
    proof=dict(matched_joint_rows=len(checks),max_abs_mse_difference=max(checks),holdout_trajectories=32,
               forecasts=len(ids),external_fits=int(d[d.method!='joint'].fit.sum()),external_attempts=3456,
               sha256_protocol=sha((HERE/'heldout_protocol.json').read_bytes()),
               sha256_input_arrays=sha(args.additional.read_bytes()),sha256_joint_reference=sha(ref.read_bytes()))
    (out/'heldout_check.json').write_text(json.dumps(proof,indent=2),encoding='utf8')
    print(proof)
    print(results[results.budget.eq(288)].round(5).to_string(index=False))
if __name__=='__main__':evaluate()
