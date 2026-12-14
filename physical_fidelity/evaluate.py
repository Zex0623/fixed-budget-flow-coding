"""Paired field diagnostics for the four-frame WAP1 packet. See README.md.
Uses the verified release, never re-fits the forecast models.
"""
from pathlib import Path
import sys,os,argparse,hashlib,csv,json,gzip,math
from functools import lru_cache
from collections import defaultdict
args=argparse.ArgumentParser()
args.add_argument('work',type=Path)
args.add_argument('output',type=Path)
args.add_argument('--part',choices=['source','external','additional','poseidon','all'],default='all')
args.add_argument('--validation',type=Path)
args.add_argument('--stage-only',action='store_true')
a=args.parse_args()
root=a.work.resolve()
dest=a.output.resolve()
dest.mkdir(exist_ok=True,parents=True)
code=root/'supplement/followup'
sys.path.insert(0,str(code))
sys.argv=[sys.argv[0],str(root/'base/WindField_Code_Data_Results.zip'),'--piv',str(root/'inputs'),'--other',str(root/'inputs'),'--fresh',str(root/'adaptive/fresh/poseidon.npz'),'--scratch',str(root/'scratch')]
import cohorts as co
from precision import PrecisionCodec
import numpy as np
import torch
import pandas as pd
torch.set_num_threads(2)
budgets=(160,288,544)
def additional():
    with np.load(root/'raw/additional.npz',allow_pickle=False) as f:
        x={k:f[k] for k in ('forecast','family','trajectory','issue','truth','spacing','speed','length')}
    for j,F in enumerate(x['forecast']):
        ident=(str(x['family'][j]),'additional',int(x['trajectory'][j]),j,1,2,int(x['issue'][j]))
        yield ident,{'full':F},x['truth'][j],co.mu,co.s,co.weight,co.roi,tuple(x['spacing'][j]),1000/x['speed'][j],1000/x['length'][j],None
def samples(part):
    return dict(additional=additional,poseidon=co.new_flows,source=co.original,external=co.old_flows)[part]()
def getpairs():
    x=pd.read_csv(code/'results/original.csv.gz')
    means=x[x.method.str.startswith('m')].groupby(['flow','B','m','p']).weighted.agg(['size','mean']).reset_index()
    assert len(means)==120 and (means['size']==384).all()
    best=means.sort_values(['mean','m','p'],ascending=[True,False,False]).drop_duplicates(['flow','B'])
    pairs={(v.flow,int(v.B)):(int(v.m),int(v.p)) for v in best.itertuples()}
    if a.validation:
        for v in pd.read_csv(a.validation).itertuples():
            source_name={'awesco_c0':'awesco','palm_1d_lsm':'palm','piv_cylinder_same_acquisition':'piv'}[v.flow]
            pairs[source_name,int(v.B)]=int(v.m),int(v.p)
    return pairs
@lru_cache(None)
def bands(h,l,dy,dx):
    r=np.hypot(np.fft.fftfreq(h,dy)[:,None]*(2*dy),np.fft.fftfreq(l,dx)[None,:]*(2*dx))/np.sqrt(2)
    b=np.digitize(r,[1/3,2/3])
    return np.outer(np.hanning(h),np.hanning(l)),[(b==k)&(r>0) for k in range(3)]
def quantities(u,dx,roi):
    # Components ordered x,y,z and grid axes z,y,x. Centered stencils exclude outer cells.
    dy,ds=dx[-2:]
    taper,mask=bands(*u.shape[-2:],dy,ds)
    f=(u-u.mean(axis=(-1,-2),keepdims=True))*taper
    power=np.abs(np.fft.fft2(f,axes=(-1,-2),norm='ortho'))**2
    bands3=np.array([power[...,m].mean() for m in mask])
    energy=0.5*np.square(u).sum(axis=1).mean()
    vort=(u[:,1,...,1:-1,2:]-u[:,1,...,1:-1,:-2])/(2*ds)-(u[:,0,...,2:,1:-1]-u[:,0,...,:-2,1:-1])/(2*dy)
    if u.ndim==5:
        div=(u[:,0,1:-1,1:-1,2:]-u[:,0,1:-1,1:-1,:-2])/(2*ds)
        div+=(u[:,1,1:-1,2:,1:-1]-u[:,1,1:-1,:-2,1:-1])/(2*dy)
        div+=(u[:,2,2:,1:-1,1:-1]-u[:,2,:-2,1:-1,1:-1])/(2*dx[0])
        cen=None
    else:
        div=None
        cen=co.track(u,roi,dx)
    return energy,bands3,vort,div,cen
def paired(v,t,factor,lu,roi):
    e,b,om,d,c=v
    et,bt,omt,dt,ct=t
    assert et>0 and bt.sum()>0
    vort2=np.square((om-omt)*factor)
    out={'energy_pct':100*abs(e-et)/et, 'spectrum':np.abs(b-bt).sum()/bt.sum(),
        'vort':vort2.mean(),'vort_roi':vort2[:,roi[...,1:-1,1:-1]].mean(),
        'div':np.square(d-dt).mean() if d is not None else np.nan,
        'disp':np.nan,'position':np.nan}
    if c is not None and ct is not None:
        diff=(c-ct)*lu
        out.update(disp=np.square(diff[-1]-diff[0]).sum(),position=np.square(diff).sum(axis=1).mean())
    return out
def stage(part):
    # Release loaders regenerate the data for PIV and shear flow. Cache only the predictors needed for these repeats.
    loc=root/('frozen_'+part+'.npz')
    def frozen():
        if loc.exists():
            with np.load(loc,allow_pickle=False) as f:
                st={k:f[k] for k in f.files}
            for j,key in enumerate(st['ident']):
                yield tuple(json.loads(str(key))),{'full':st['forecast'][j]},st['T'][j],co.mu,co.s,co.weight,co.roi,tuple(st['dx'][j]),st['vu'][j],st['lu'][j],None
        else:
            rows=defaultdict(list)
            for ident,p,T,mu,sd,w,roi,dx,vu,lu,_ in samples(part):
                assert np.array_equal(mu,co.mu) and sd==co.s and np.array_equal(w,co.weight) and np.array_equal(roi,co.roi)
                for k,x in zip(['ident','forecast','T','dx','vu','lu'],[json.dumps(ident,default=int),p['full'],T,dx,vu,lu]):
                    rows[k].append(x)
                yield ident,p,T,mu,sd,w,roi,dx,vu,lu,None
            np.savez(loc,**rows)
    return frozen() if part=='external' else samples(part)
def run(part,pairs):
    archive=pd.read_csv(code/'results'/(part+'.csv.gz'))
    prev={(v.flow,v.window,v.B,v.method):v for v in archive.itertuples() if v.method in ('enum16','joint')}
    models={};rows=[];peak=0.;cmp=0
    for j,(key,pred,T,mu,sd,w,roi,dx,vu,lu,ref) in enumerate(stage(part)):
        if a.stage_only: continue
        src,stratum,block,k,stride,space,issue=key
        group=src if part=='additional' else ('awesco' if src.startswith('awesco') else 'palm' if src.startswith('palm') else 'piv')
        F=pred['full'].astype('f4')
        assert T.shape==F.shape and T.shape[0]==4 and np.isfinite(T).all()
        uid=F.shape,w.tobytes()
        if uid not in models:models[uid]=PrecisionCodec(F.shape,w)
        encoder=models[uid]
        options=encoder.candidates(F)
        T=T.astype(float);forecast=F.astype(float)*sd+mu
        wt=w.astype(float)**2
        target=quantities(T,dx,roi)
        derivative_factor=vu/lu
        for B in budgets:
            opts=[x for x in options if x[0]==B]
            best=lambda kk:max(kk,key=lambda z:(options[z][0],z[1],z[2]))
            assert len(opts)==20
            chosen={'enum16':best(z for z in opts if z[2]==16),
                'calibrated':(B,*pairs[group,B]),'joint':best(opts)}
            for label,idx in chosen.items():
                pkt=encoder.pack(idx,options[idx])
                ids,q,m,p=encoder.unpack(pkt)
                assert len(pkt)==B and idx==(B,m,p) and np.array_equal(ids,options[idx][1])
                y=encoder.decode(pkt).astype(float)
                assert np.isfinite(y).all()
                u=y*sd+mu
                d=np.square((y-F.astype(float))*(vu*sd))
                row=dict(cohort=part,flow=src,stratum=stratum,cluster=block,window=k,
                    time_stride=stride,spatial_stride=space,origin=issue if part=='additional' else '',
                    B=B,method=label,fixed_source=group,m=m,p=p,K=len(ids),sha256=hashlib.sha256(pkt).hexdigest(),
                    weighted=(wt*d).mean()/wt.mean(),coding=d.mean(),total=np.square(u-T).mean()*vu**2)
                row.update(paired(quantities(u,dx,roi),target,derivative_factor,lu,roi))
                rows.append(row)
                if label!='calibrated':
                    old=prev[src,k,B,label]
                    assert (m,p,len(ids))==(old.m,old.p,old.K)
                    for metric in ('weighted','coding','total','disp','position'):
                        s=row[metric];t=getattr(old,metric)
                        if np.isnan(t) and np.isnan(s):continue
                        assert np.isclose(s,t,rtol=2e-5,atol=1e-10),(src,k,B,label,metric,s,t)
                        peak=max(peak,abs(s-t)/max(abs(t),1e-10));cmp+=1
            assert rows[-1]['weighted']<=min(row0['weighted'] for row0 in rows[-3:-1])*1.00002+1e-10
        if (j+1)%250==0: print(part,j+1,flush=True)
    if a.stage_only:
        print(part,'staged',j+1,flush=True);return
    n=dict(additional=384,source=468,external=1302,poseidon=384)[part]
    assert len(rows)==9*n and j+1==n
    df=pd.DataFrame(rows)
    df.to_csv(dest/(part+'.csv.gz'),index=False,float_format='%.17g',compression={'method':'gzip','mtime':0,'compresslevel':5})
    print(part,'packets',len(df),'paired metric checks',cmp,'max relative discrepancy',peak,flush=True)
if __name__=='__main__':
    with torch.inference_mode():
        ps=getpairs()
        for nm in (['additional','source','external','poseidon'] if a.part=='all' else [a.part]):
            run(nm,ps)
