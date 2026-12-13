"""Verify exact rank coding and time enumerative and direct index packets in one run."""
from check_codec import groups, timing, BUDGETS, SEED
from enum_codec import EnumCodec, capacity, rank_subset, unrank_subset, ENUM_MODES
from argparse import ArgumentParser
from itertools import combinations
import json
from math import comb
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile
import numpy as np
from scipy.fft import idctn


def reference_unpack(packet,shape,w):
    """Independent integer bisection followed by a SciPy inverse DCT."""
    m=int.from_bytes(packet[10:12],'little').bit_count()
    k=int.from_bytes(packet[8:10],'little')
    n=m*int(np.prod(shape[1:]))
    width=(comb(n,k)-1).bit_length()
    b=len(packet)
    assert 16*k+width<=8*(b-32)
    assert 16*(k+1)+(comb(n,k+1)-1).bit_length()>8*(b-32)
    off=32+(width+7)//8
    rem=int.from_bytes(packet[32:off],'little')
    assert rem<comb(n,k) and not any(packet[off+2*k:])
    q=np.frombuffer(packet,'<f2',count=k,offset=off)
    coeff=np.zeros(int(np.prod(shape)))
    ids=[]
    for j in range(k,0,-1):
        low,high=j-1,n
        while high-low>1:
            mid=(high+low)//2
            if comb(mid,j)<=rem:
                low=mid
            else:
                high=mid
        ids.append(low)
        coeff[low]=q[j-1]
        rem-=comb(low,j)
        n=low
    assert rem==0
    return idctn(coeff.reshape(shape),axes=(0,*range(2,len(shape))),type=2,norm='ortho',workers=1)/w, ids[::-1]


def tests(z):
    rng=np.random.default_rng(SEED)
    counter=dict(exhaustive=0,random_and_boundary=0,real_forecasts=0,packets=0,invalid_ranks_rejected=0,
                 max_abs_reconstruction_deviation=0.,worst_weighted_excess=0.,prefix_checks=0)
    for n in range(1,12):
        for k in range(n+1):
            col=sorted(combinations(range(n),k),key=lambda x:x[::-1])
            for expected,idx in enumerate(col):
                assert rank_subset(idx)==expected
                assert tuple(unrank_subset(expected,n,k))==idx
                counter['exhaustive']+=1
    for N in (1536,9216):
        for m in range(1,5):
            n=m*N
            for b in BUDGETS:
                k,width,L=capacity(n,b)
                for r in [0,1,L//2,L-2,L-1]:
                    idx=unrank_subset(r,n,k)
                    assert np.all(np.diff(idx)>0) and idx[0]>=0 and idx[-1]<n
                    assert rank_subset(idx.tolist())==r
                    counter['random_and_boundary']+=1
                for rep in range(30):
                    idx=np.sort(rng.choice(n,k,replace=False))
                    r=rank_subset(idx.tolist())
                    assert r<L and np.array_equal(unrank_subset(r,n,k),idx)
                    counter['random_and_boundary']+=1
    for source,group,w,data,_ in groups(z):
        codec=EnumCodec(data.shape[1:],w)
        for j in [0,len(data)//2,len(data)-1]:
            counter['real_forecasts']+=1
            x=data[j]
            msgs=codec.encode_all(x)
            c=codec._forward(x,4)
            q=c.astype('f2').astype('f8')
            g=2*c.astype('f8')*q-q*q
            for b in BUDGETS:
                err={}
                scores={}
                for mode in ENUM_MODES:
                    msg=msgs[b,mode]
                    assert len(msg)==b and codec.encode(x,b,mode)==msg
                    md=codec.info(msg)
                    m,k=md['m'],md['k']
                    rec=codec.decode(msg)
                    ref,support=reference_unpack(msg,x.shape,w)
                    np.testing.assert_allclose(rec,ref,rtol=2e-5,atol=8e-6)
                    counter['max_abs_reconstruction_deviation']=max(counter['max_abs_reconstruction_deviation'],float(np.max(np.abs(rec-ref))))
                    opt=np.sort(np.argsort(-g[:m*codec.n],kind='stable')[:k])
                    assert np.array_equal(support,opt)
                    if mode!='enum':
                        scores[m]=float(g[opt].sum())
                    err[mode]=float(np.mean((w*(rec.astype('f8')-x))**2))
                    states=comb(codec.n*m,k)
                    size=(md['bits']+7)//8
                    if states.bit_length()<=8*size:
                        bad=msg[:32]+states.to_bytes(size,'little')+msg[32+size:]
                        try:
                            codec.decode(bad)
                        except ValueError:
                            counter['invalid_ranks_rejected']+=1
                        else:
                            raise AssertionError('Invalid rank accepted')
                    counter['packets']+=1
                best=max(scores,key=lambda i:(scores[i],i))
                assert codec.info(msgs[b,'enum'])['m']==best
                excess=err['enum']-min(err[m] for m in ENUM_MODES[:-1])
                assert excess<5e-7
                counter['worst_weighted_excess']=max(counter['worst_weighted_excess'],excess)
                counter['prefix_checks']+=1
    return counter


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('archive',type=Path,help='v1.0.2 WindField_Code_Data_Results.zip')
    p.add_argument('--dest',type=Path,default=Path(__file__).resolve().parent/'enum_timing')
    args=p.parse_args()
    args.dest.mkdir(exist_ok=True,parents=True)
    with ZipFile(args.archive) as z:
        summary=tests(z)
        print(summary,flush=True)
        (args.dest/'enum_verification.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
        timing(z,args.dest,EnumCodec,('m4','adaptive','e4','enum'))
