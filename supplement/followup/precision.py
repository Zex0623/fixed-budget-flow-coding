"""Mode-specific scales with a per-packet amplitude width and temporal prefix."""
import numpy as np
from math import comb
from struct import Struct
from adaptive_codec import _top,_apply,_finite_half,BUDGETS
from enum_codec import EnumCodec,rank_subset,unrank_subset
HDR=Struct('<4sBBHHHII4e4x')
assert HDR.size==32
BITS=(6,8,10,12,16)
def sizes(n,p,b):
    k=0
    for j in range(1,min(n,8*(b-32)//p)+1):
        if (comb(n,j)-1).bit_length()+p*j>8*(b-32): break
        k=j
    return k,(comb(n,k)-1).bit_length()

class PrecisionCodec(EnumCodec):
    def __init__(self,shape,root_weight):
        super().__init__(shape,root_weight)
        self.sizes={(b,m,p):sizes(m*self.n,p,b) for b in BUDGETS for m in range(1,5) for p in BITS}
        self.levels={p:np.r_[0.,np.exp2(np.linspace(-14.,0.,(1<<(p-1))-1))] for p in BITS[:-1]}
    def quant(self,x,p,peaks):
        if p==16:
            bits=_finite_half(x)
            return bits.view('<u2'),bits.astype(float)
        lev=self.levels[p]
        points=(lev[1:]+lev[:-1])/2
        ci=np.searchsorted(points,np.abs(x)/np.where(peaks>0,peaks,1.)[:,None],side='left')
        return (ci+((x<0).astype(int)<<(p-1))).astype('<u2'),np.copysign(lev[ci]*peaks[:,None],x)
    def candidates(self,field,budgets=BUDGETS,widths=BITS,ms=(1,2,3,4)):
        field=np.asarray(field,dtype='f4')
        if field.shape!=self.shape:raise ValueError('shape')
        c=self._forward(field,4).reshape(4,-1)
        mh=max(self.sizes[b,m,p][0] for b in budgets for p in widths for m in ms)
        ids=np.stack([_top(np.abs(t),mh) for t in c])+np.arange(4)[:,None]*self.n
        x=c.ravel()[ids].astype(float)
        peaks=_finite_half(np.max(np.abs(x),axis=1)).astype(float)
        configs={}
        for p in widths:
            code,q=self.quant(x,p,peaks)
            gain=(2*x*q-q*q).ravel()
            for m in ms:
                for b in budgets:
                    k,bits=self.sizes[b,m,p]
                    ii=_top(gain[:m*mh],k)
                    configs[b,m,p]=(gain[ii].sum(),ids.ravel()[ii],code.ravel()[ii],peaks)
        return configs
    def pack(self,key,conf):
        b,m,p=key
        gain,ids,values,peaks=conf
        k,nb=self.sizes[key]
        rank=rank_subset(ids.tolist())
        stream=np.packbits(((values[:,None]>>np.arange(p))&1).astype('u1'),bitorder='little')
        payload=rank+(int.from_bytes(stream.tobytes(),'little')<<nb)
        scales=[float(t) if j<m and p<16 else 0. for j,t in enumerate(peaks)]
        head=HDR.pack(b'WAP1',1,p,4,k,m,(nb+k*p+7)//8,self.tag,*scales)
        return head+payload.to_bytes(b-32,'little')
    def encode(self,field,budget,mode='joint'):
        pool=self.candidates(field,(budget,))
        key=max(pool,key=lambda key:(pool[key][0],key[1],key[2]))
        return self.pack(key,pool[key])
    def unpack(self,pkt):
        mark,ver,p,h,k,m,size,tag,*scales=HDR.unpack_from(pkt)
        n,nb=self.sizes[len(pkt),m,p]
        raw=int.from_bytes(pkt[32:],'little')
        rank=raw&((1<<nb)-1)
        if (mark,ver,h,k,tag,size)!=(b'WAP1',1,4,n,self.tag,(nb+k*p+7)//8) or raw>>(nb+p*k) or rank>=comb(m*self.n,k):
            raise ValueError('header, padding or rank')
        if not np.isfinite(scales).all() or min(scales)<0 or any(scales[0 if p==16 else m:]) or any(pkt[28:32]):
            raise ValueError('invalid scale or reserved field')
        ids=unrank_subset(rank,m*self.n,k)
        vals=np.frombuffer((raw>>nb).to_bytes((p*k+7)//8,'little'),'u1')
        bits=np.unpackbits(vals,bitorder='little')[:k*p].reshape(k,p)
        u=(bits@(1<<np.arange(p))).astype('<u2')
        if p==16:
            q=u.view('<f2')
        else:
            q=self.levels[p][u% (1<<(p-1))]*np.asarray(scales)[ids//self.n]*np.where(u>>(p-1),-1.,1.)
        if not np.isfinite(q).all(): raise ValueError('invalid amplitude')
        return ids,q,m,p
    def decode(self,pkt):
        ids,q,m,p=self.unpack(pkt)
        vals=np.zeros(m*self.n,dtype='f4')
        vals[ids]=q
        y=vals.reshape(m,*self.shape[1:])
        for axis,mat in self.axes[:0:-1]:
            y=_apply(y,axis,mat)
        return _apply(y,0,self.axes[0][1][:m])/self.w
