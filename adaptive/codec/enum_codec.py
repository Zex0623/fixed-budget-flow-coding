"""Exploratory fixed-length enumerative coding of selected coefficient positions.

The time prefix is a header field. A packet carries a single colexicographic
rank of the K-subset and K binary16 amplitudes in ascending position order.
Only Python's standard library and NumPy are used.
"""
from __future__ import annotations

from math import comb, exp, log, lgamma
from operator import index
import numpy as np
from adaptive_codec import AdaptiveCodec, BUDGETS, MODES as COMPACT_MODES
from adaptive_codec import _HEADER, _MASKS, _PREFIX, _finite_half, _top, _apply

ENUM_MODES = ('e1','e2','e3','e4','enum')
_MARKER = b'WAE1'


def capacity(positions, budget):
    """Largest K fitting the payload. Integer-only widths also handle powers of two."""
    size = (budget-32)*8
    lo, hi = 0, min(positions,size//16)+1
    while hi-lo>1:
        k=(lo+hi)//2
        n=comb(positions,k)
        if 16*k + (n-1).bit_length() <= size:
            lo=k
        else:
            hi=k
    options=comb(positions,lo)
    return lo, (options-1).bit_length(), options


def rank_subset(ids):
    """The j-th smallest zero-based position contributes C(ids[j-1], j)."""
    return sum(comb(v,j) for j,v in enumerate(ids,1))


def unrank_subset(rank,n,k):
    """Invert the exact colex rank. Approximation only accelerates the integer search."""
    ids = np.empty(k,dtype=np.int64)
    for j in range(k,1,-1):
        if rank == 0:
            ids[:j]=np.arange(j)
            return ids
        # For C(t,j)=rank, g=(rank*j!)**(1/j) is the geometric mean
        # of j consecutive integers ending at t. Use their second-order
        # arithmetic-to-geometric-mean correction as a starting point.
        g = exp((log(rank)+lgamma(j+1))/j)
        t = min(n-1, max(j,int(g+(j-1)*.5+(j*j-1)/(24*g))))
        p = comb(t,j)
        if p > rank:
            # Monotone integer bisection. Usually t - 1 is already correct.
            upper = t
            t -= 1
            p = comb(t,j)
            if p > rank:
                upper, t = t, j
                while upper-t > 1:
                    test=(upper+t)//2
                    if comb(test,j)<=rank:
                        t=test
                    else:
                        upper=test
                p = comb(t,j)
        else:
            # C(t+1,j) = C(t,j)*(t+1)/(t+1-j). Test by cross-multiplication.
            if t+1<n and p*(t+1) <= rank*(t+1-j):
                upper=n
                t+=1
                while upper-t > 1:
                    test=(upper+t)//2
                    if comb(test,j)<=rank:
                        t=test
                    else:
                        upper=test
                p=comb(t,j)
        ids[j-1] = t
        rank -= p
        n = t
    if k:
        ids[0]=rank
    return ids


class EnumCodec(AdaptiveCodec):
    """Encode the optimal temporal prefix under a fixed combinatorial rank overhead."""
    def __init__(self,shape,root_weight):
        super().__init__(shape,root_weight)
        self.counts={}
        for b in BUDGETS:
            for m in range(1,5):
                mask=(1<<m)-1
                k,width,states=capacity(self.n*m,b)
                nbytes=(width+7)//8
                size=nbytes+2*k
                head=_HEADER.pack(_MARKER,1,0,4,k,mask,size,self.tag)
                self.counts[b,m]=(k,width,states,nbytes,size,head)

    def _enum_packet(self,budget,m,idx,q):
        k,width,states,nbytes,size,head=self.counts[budget,m]
        rank=rank_subset(idx.tolist())
        return head+rank.to_bytes(nbytes,'little')+q[idx].tobytes()+bytes(budget-32-size)

    def encode_all(self,field,budgets=BUDGETS,modes=ENUM_MODES):
        budgets=tuple(index(x) for x in budgets)
        modes=tuple(modes)
        if not budgets or not modes or set(budgets).difference(BUDGETS) or set(modes).difference(ENUM_MODES+COMPACT_MODES):
            raise ValueError("Unknown or empty budget or mode list.")
        compact=tuple(m for m in modes if m in COMPACT_MODES)
        out=super().encode_all(field,budgets,compact) if compact else {}
        enum=tuple(m for m in modes if m in ENUM_MODES)
        if not enum:
            return out
        x=np.asarray(field,dtype='f4')
        if x.shape!=self.shape:
            raise ValueError("Unexpected input shape.")
        varying='enum' in enum
        choices=(1,2,3,4) if varying else tuple(int(m[1]) for m in enum)
        nt=max(choices)
        c=self._forward(x,nt)
        amp=_finite_half(c)
        q=amp.astype('f8')
        gains=2.*c.astype('f8')*q-q*q
        if len(choices)>1:
            kmax=max(self.counts[b,m][0] for b in budgets for m in choices)
            short=np.concatenate([_top(g,kmax)+i*self.n for i,g in enumerate(gains.reshape(nt,self.n))])
            values=gains[short]
        for b in budgets:
            table={}
            for m in choices:
                k=self.counts[b,m][0]
                if len(choices)==1:
                    idx=_top(gains[:m*self.n],k)
                else:
                    idx=short[_top(values[:m*kmax],k)]
                table[m]=(float(gains[idx].sum(dtype='f8')) if varying else 0.,idx)
            cache={}
            for mode in enum:
                m=max(choices,key=lambda r:(table[r][0],r)) if mode=='enum' else int(mode[1])
                if m not in cache:
                    cache[m]=self._enum_packet(b,m,table[m][1],amp)
                out[b,mode]=cache[m]
        return out

    def encode(self,field,budget,mode='enum'):
        return self.encode_all(field,(budget,),(mode,))[budget,mode]

    def info(self,packet):
        if packet[:4]!=_MARKER:
            return super().info(packet)
        b=len(packet)
        if b not in BUDGETS:
            raise ValueError("Invalid packet length.")
        mask=_HEADER.unpack_from(packet)[5]
        if mask not in _PREFIX:
            raise ValueError("Only temporal prefixes are allowed in WAE1.")
        m=len(_MASKS[mask])
        k,width,states,nbytes,size,head=self.counts[b,m]
        if packet[:32]!=head or any(packet[32+size:]):
            raise ValueError("Invalid header or padding.")
        return dict(magic='WAE1',budget=b,m=m,bits=width,support_bits=width,k=k,
                    mask=mask,modes=_MASKS[mask],payload=size,padding_bits=8*(b-32)-width-16*k)

    def decode(self,packet):
        if packet[:4]!=_MARKER:
            return super().decode(packet)
        meta=self.info(packet)
        b,m=meta['budget'],meta['m']
        k,width,states,nbytes,size,head=self.counts[b,m]
        r=int.from_bytes(packet[32:32+nbytes],'little')
        q=np.frombuffer(packet,'<f2',count=k,offset=32+nbytes)
        if r>=states or not np.isfinite(q).all():
            raise ValueError("Out-of-range rank or nonfinite coefficient.")
        idx=unrank_subset(r,m*self.n,k)
        vals=np.zeros(m*self.n,dtype='f4')
        vals[idx]=q
        y=vals.reshape((m,*self.shape[1:]))
        for axis,mat in self.axes[:0:-1]:
            y=_apply(y,axis,mat)
        if m==1:
            return np.broadcast_to((y/self.w)*np.float32(.5),self.shape)
        return _apply(y,0,self.axes[0][1][:m])/self.w
