"""Check serialized packets against independent, exhaustive coefficient ranking."""
from audit_inputs import BUDGETS, FAMILIES, ISSUE, M, P, cli, load, save_csv, fixed_pair
from collections import Counter
from functools import lru_cache
import hashlib
import json
from math import comb, prod
import struct
import numpy as np
from scipy.fft import dctn, idctn
import scipy

if not __debug__:
    raise RuntimeError('Run without -O as this script uses assertions.')

@lru_cache(None)
def capacity(n,b,p,direct):
    # Enumerate every feasible cardinality up to the amplitude-only upper bound.
    # The recurrence computes binomial coefficients without calling the encoder.
    combinations=1
    best=(0,0)
    for k in range(1,min(n,8*(b-32)//p)+1):
        if direct:
            width=k*(n-1).bit_length()
        else:
            combinations=combinations*(n+1-k)//k
            width=(combinations-1).bit_length()
        if width+p*k<=8*(b-32):
            best=(k,width)
    return best

def independent_unrank(rank,n,k):
    # Exact integer bisection, without the codec's logarithmic initial guess.
    original=rank
    support=[]
    for j in range(k,0,-1):
        lo=j-1
        hi=n
        while hi-lo>1:
            x=(hi+lo)//2
            if comb(x,j)<=rank:
                lo=x
            else:
                hi=x
        support.append(lo)
        rank-=comb(lo,j)
        n=lo
    support=support[::-1]
    assert rank==0 and original==sum(comb(v,j) for j,v in enumerate(support,1))
    return np.array(support,dtype=np.int64)

def extract(pkt,b,n,tag):
    assert len(pkt)==b and pkt[4]==1 and int.from_bytes(pkt[6:8],'little')==4
    assert int.from_bytes(pkt[16:20],'little')==tag
    marker=pkt[:4]
    assert marker in (b'WAC1',b'WAE1',b'WAP1')
    direct=marker==b'WAC1'
    precision=marker==b'WAP1'
    k,selector,size=struct.unpack('<HHI',pkt[8:16])
    if precision:
        m,p=selector,pkt[5]
    else:
        m,p=selector.bit_count(),16
        assert selector==(1<<m)-1 and pkt[5]==((n*m-1).bit_length() if direct else 0)
    assert m in M and p in P
    k_expected,width=capacity(n*m,b,p,direct)
    assert k==k_expected and size==(width+k*p+7)//8
    scales=np.array(struct.unpack('<4e',pkt[20:28]))
    assert not any(pkt[28:32]) and np.isfinite(scales).all() and np.all(scales>=0)
    assert not any(pkt[20+(2*m if p<16 else 0):32])
    stream=int.from_bytes(pkt[32:],'little')
    offset=width if precision else 8*((width+7)//8)
    support=stream&((1<<width)-1)
    assert ((stream>>width)&((1<<(offset-width))-1))==0 and not (stream>>(offset+k*p))
    if direct:
        unit=width//k
        idx=np.array([(support>>(j*unit))&((1<<unit)-1) for j in range(k)])
    else:
        assert support<comb(n*m,k)
        idx=independent_unrank(support,n*m,k)
    assert idx[0]>=0 and idx[-1]<m*n and np.all(np.diff(idx)>0)
    values=stream>>offset
    code=np.array([(values>>(j*p))&((1<<p)-1) for j in range(k)],dtype='<u2')
    if p==16:
        q=code.view('<f2').astype(float)
    else:
        sign=1<<(p-1)
        mag=(code%sign).astype(int)
        q=scales[idx//n]*np.where(code>=sign,-1.,1.)*np.where(
            mag>0,2.**(-14.+(mag-1)*14./(sign-2)),0.)
    assert np.isfinite(q).all()
    return m,p,idx,q,code,scales,width

def quantize(c,p):
    # Independent, unpruned quantization. Compare distances to both neighbouring
    # reproduction levels, using the smaller level at a tie.
    if p==16:
        vals=c.astype('<f2')
        return vals.view('<u2'),vals.astype(float),np.zeros(4)
    sign=1<<(p-1)
    peak=np.max(np.abs(c),axis=1).astype('<f2').astype(float)
    levels=np.r_[0.,np.power(2.,14.*np.arange(sign-1)/(sign-2)-14.)]
    idx=np.zeros(c.shape,dtype=int)
    for t in range(4):
        scale=peak[t]
        if scale<=0:
            continue
        z=np.abs(c[t])
        hi=np.minimum(np.searchsorted(levels*scale,z),len(levels)-1)
        lo=np.maximum(hi-1,0)
        idx[t]=np.where(abs(z-levels[hi]*scale)<abs(z-levels[lo]*scale),hi,lo)
    q=levels[idx]*peak[:,None]*np.where(c<0,-1.,1.)
    return (idx+(c<0)*sign).astype('<u2'),q,peak

def reference(c):
    quant={}
    ranks={}
    for p in P:
        codes,q,peak=quantize(c,p)
        gains=(c*c-(c-q)**2).ravel()
        quant[p]=(codes.ravel(),q.ravel(),peak,gains)
        for m in M:
            ranks[m,p]=np.argsort(-gains[:m*c.shape[1]],kind='stable')
    return quant,ranks

def main():
    args=cli(__doc__)
    cases,w,table,paired,(d,e,j),log=load(args)
    shape=next(iter(cases.values())).shape
    n=prod(shape[1:])
    tag=int(hashlib.sha256(repr(('compact1',shape,True)).encode()+w.tobytes()).hexdigest()[:8],16)
    axes=(0,2,3)
    rows=[]
    tally=Counter()
    largest=Counter()
    choices=Counter()
    cap=[]
    for b in BUDGETS:
        for m in M:
            for syntax in ('WAC1','WAE1','WAP1'):
                for p in (P if syntax=='WAP1' else (16,)):
                    k,width=capacity(m*n,b,p,syntax=='WAC1')
                    cap.append(dict(syntax=syntax,bytes=b,m=m,p=p,k=k,support_bits=width,
                                    amplitude_bits=k*p,header_bits=256,padding_bits=8*(b-32)-width-k*p))
    for (family,tid),F in sorted(cases.items()):
        # Full-pool search uses exactly the same float32 coefficients, verified
        # separately against a float64 orthonormal SciPy DCT-II.
        c=d._forward(F,4).reshape(4,n).astype(float)
        independent=dctn(F.astype(float)*w,type=2,norm='ortho',axes=axes,workers=1)
        forward_err=float(np.max(np.abs(c.reshape(shape)-independent)))
        largest['forward_max_abs']=max(largest['forward_max_abs'],forward_err)
        assert np.allclose(c.reshape(shape),independent,rtol=2e-5,atol=5e-5)
        quant,ranks=reference(c)
        batch=j.candidates(F)
        for b in BUDGETS:
            exact={}
            for direct in (True,False):
                for m in M:
                    for p in ((16,) if direct else P):
                        k,width=capacity(n*m,b,p,direct)
                        top=np.sort(ranks[m,p][:k])
                        exact[direct,m,p]=float(quant[p][3][top].sum()),top
            def check(pkt,codec,expected,kind):
                m,p,idx,q,code,peaks,width=extract(pkt,b,n,tag)
                direct=pkt[:4]==b'WAC1'
                assert (m,p)==expected
                best,top=exact[direct,m,p]
                code0,q0,peaks0,g=quant[p]
                assert np.array_equal(peaks[:m],peaks0[:m])
                assert np.array_equal(code0[idx],code)
                assert np.allclose(q0[idx],q,rtol=1e-13,atol=1e-14)
                gap=abs(float(g[idx].sum())-best)
                assert gap<=1e-12*max(1.,abs(best))
                if not np.array_equal(top,idx):
                    tally['equal_gain_different_supports']+=1
                largest['full_ranking_abs_gain_gap']=max(largest['full_ranking_abs_gain_gap'],gap)
                # Independent inversion of the actual stream through a full inverse
                # DCT, including all omitted temporal planes as explicit zeros.
                sparse=np.zeros(4*n)
                sparse[idx]=q
                y0=idctn(sparse.reshape(shape),type=2,norm='ortho',axes=axes,workers=1)/w
                y=codec.decode(pkt).astype(float)
                err=float(np.max(np.abs(y-y0)))
                assert np.allclose(y,y0,rtol=2e-5,atol=5e-5)
                largest['inverse_max_abs']=max(largest['inverse_max_abs'],err)
                tally[kind]+=1
                error=float(np.mean(((F.astype(float)-y)*w)**2)/np.mean(w.astype(float)**2))
                return error,len(idx),width,err
            def winner(direct,widths):
                return max(((m,p) for m in M for p in widths),
                           key=lambda mp:(exact[direct,*mp][0],*mp))
            # Exhaustively serialize every (m,p), including configurations that
            # would not win the packet search. Compare with the one-budget API.
            for m in M:
                for p in P:
                    key=b,m,p
                    conf=batch[key]
                    score=exact[False,m,p][0]
                    delta=abs(float(conf[0])-score)
                    largest['score_gap_abs']=max(largest['score_gap_abs'],delta)
                    assert delta<=1e-12*max(1.,abs(score))
                    check(j.pack(key,conf),j,(m,p),'all_precision_candidates')
            dm,_=winner(True,(16,))
            em,_=winner(False,(16,))
            jm,jp=winner(False,P)
            target=table[family,b]
            tm,tp=paired[family,b]
            fixed=fixed_pair(j,F,b,tm,tp)
            assert fixed==j.pack((b,tm,tp),batch[b,tm,tp])
            tally['bit_identical_fixed_pair_vs_full_search_candidate']+=1
            entries=[('direct4',d,d.encode(F,b,'m4'),4,16),
                     ('direct_table',d,d.encode(F,b,'m%d'%target),target,16),
                     ('direct_adaptive',d,d.encode(F,b,'adaptive'),dm,16),
                     ('enum16',e,e.encode(F,b,'enum'),em,16),
                     ('joint_table',j,fixed,tm,tp),
                     ('joint',j,j.encode(F,b),jm,jp)]
            scores={}
            for arm,codec,pkt,m,p in entries:
                mse,k,width,err=check(pkt,codec,(m,p),arm)
                scores[arm]=mse
                rows.append(dict(family=family,trajectory=tid,issue=ISSUE,B=b,arm=arm,m=m,p=p,k=k,
                                 support_bits=width,padding_bits=8*(b-32)-width-k*p,
                                 weighted_mse_normalized=mse,inverse_max_abs=err,
                                 packet_sha256=hashlib.sha256(pkt).hexdigest()))
            key=b,jm,jp
            assert entries[-1][2]==j.pack(key,batch[key])
            # Binary16 controls share cardinality and reconstruction; their wire
            # formats differ because WAE1 and WAP1 align the amplitudes differently.
            ek=b,em,16
            assert np.array_equal(j.decode(j.pack(ek,batch[ek])),e.decode(entries[3][2]))
            assert scores['joint']<=min(scores['enum16'],scores['joint_table'])*(1+2e-5)+1e-10
            assert scores['enum16']<=scores['direct_adaptive']*(1+2e-5)+1e-10
            assert scores['direct_adaptive']<=min(scores['direct4'],scores['direct_table'])*(1+2e-5)+1e-10
            choices[f'{b}_m{jm}_p{jp}']+=1
            tally['weighted_mse_nondegradation_chains']+=1
            tally['bit_identical_joint_multibudget_vs_single']+=1
            tally['binary16_reconstruction_matches']+=1
    log.update(status='PASS',numpy=np.__version__,scipy=scipy.__version__,
               counts=dict(tally),maxima=dict(largest),joint_histogram=dict(choices))
    save_csv(args.out/'audit_packets.csv.gz',rows)
    save_csv(args.out/'capacities.csv',cap)
    (args.out/'audit.json').write_text(json.dumps(log,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(log,indent=2))

if __name__=='__main__':
    main()