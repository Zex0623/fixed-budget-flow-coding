"""Run with the same archive and input arguments as the adaptive study.
Set MULTI_DIR to the directory with original.npz and additional.npz."""
from cohorts import *
from precision import PrecisionCodec, BITS
from collections import Counter
dst=here/'results';dst.mkdir(exist_ok=True)
def multi(name):
    with np.load(Path(os.environ['MULTI_DIR'])/(name+'.npz'),allow_pickle=False) as f:
        x={k:f[k] for k in f.files}
    for j,F in enumerate(x['forecast']):
        ident=(str(x['family'][j]),name,int(x['trajectory'][j]),j,1,2,x['issue'][j])
        yield ident,{'full':F},x['truth'][j],mu,s,weight,roi,tuple(x['spacing'][j]),1000/x['speed'][j],1000/x['length'][j],None
def score(y,F,T,off,scale,w,reg,dx,vu,lu,tv):
    y=y.astype(float)
    phy=y*scale+off
    d=(y-F.astype(float))**2*(vu*scale)**2
    wt=w.astype(float)**2
    a=track(phy,reg,dx)
    dp=pos=''
    if tv is not None and a is not None:
        diff=(a-tv)*lu
        dp=((diff[-1]-diff[0])**2).sum()
        pos=(diff**2).sum(axis=1).mean()
    return [(wt*d).mean()/wt.mean(),d.mean(),((phy-T)**2).mean()*vu**2,dp,pos]
def study(section,gen):
    import gzip
    counts=Counter()
    with gzip.open(dst/(section+'.csv.gz'),'wt',encoding='utf8',newline='') as fh:
        wr=csv.writer(fh)
        wr.writerow('flow,stratum,cluster,window,time_stride,space_stride,issue,B,method,m,p,K,weighted,coding,total,disp,position'.split(','))
        for j,(ident,preds,T,off,scale,w,reg,dx,vu,lu,r) in enumerate(gen()):
            ident=list(ident)
            if section not in ('original','additional'):ident[-1]=''
            F=preds['full'].astype('f4')
            key=F.shape,w.tobytes()
            if key not in models:models[key]=PrecisionCodec(F.shape,w)
            codec=models[key]
            tv=track(T,reg,dx)
            pool=codec.candidates(F)
            for B in rates:
                choices=[k for k in pool if k[0]==B]
                best=lambda xx:max(xx,key=lambda k:(pool[k][0],k[1],k[2]))
                keys={'joint':best(choices),'enum16':best(k for k in choices if k[2]==16),
                      'fixed8':best(k for k in choices if k[2]==8),'four':best(k for k in choices if k[1]==4)}
                if section in ('original','additional','poseidon'):
                    keys.update({'m%dp%d'%(m,p):(B,m,p) for _,m,p in choices})
                cache={}
                for arm,k in keys.items():
                    if k not in cache:
                        packet=codec.pack(k,pool[k])
                        assert len(packet)==B
                        ids,q,m,p=codec.unpack(packet)
                        np.testing.assert_array_equal(ids,pool[k][1])
                        y=codec.decode(packet)
                        cache[k]=score(y,F,T,off,scale,w,reg,dx,vu,lu,tv)
                        assert np.isfinite(cache[k][:3]).all()
                    wr.writerow([*ident,B,arm,k[1],k[2],len(pool[k][1]),*cache[k]])
                    counts[arm]+=1
                assert cache[keys['joint']][0]<=cache[keys['enum16']][0]*1.00002+1e-9
            if (j+1)%150==0:print(section,j+1,flush=True)
    print(section,counts,flush=True)
models={}
with torch.inference_mode():
    sections={'poseidon':new_flows,'source':original,'external':old_flows,
              'original':lambda:multi('original'),'additional':lambda:multi('additional')}
    for name in os.getenv('CASES',','.join(sections.keys())).split(','):study(name,sections[name])
