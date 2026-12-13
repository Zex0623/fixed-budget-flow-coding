"""Public interface for the joint fixed-length codec. The predictors are frozen in the v1.1.0 archive."""
import numpy as np
from precision import PrecisionCodec, HDR, BITS
from adaptive_codec import BUDGETS

class FlowPacketCodec:
    """Encode four normalized forecasts with shared positive square-root spatial weights."""
    def __init__(self,shape,sqrt_weights):
        self.engine=PrecisionCodec(shape,sqrt_weights)

    def encode(self,field,budget=288):
        if budget not in BUDGETS: raise ValueError('Expected 160, 288 or 544 bytes')
        return self.engine.encode(np.asarray(field,dtype='f4'),budget)

    def inspect(self,packet):
        if len(packet) not in BUDGETS:raise ValueError('Unexpected packet length')
        magic,version,p,h,k,m,n,tag,*scales=HDR.unpack_from(packet)
        if magic!=b'WAP1' or version!=1 or p not in BITS or m not in range(1,5):
            raise ValueError('Unknown packet layout')
        self.engine.unpack(packet)
        _,width=self.engine.sizes[len(packet),m,p]
        return dict(bytes=len(packet),modes=m,bits=p,coefficients=k,scales=scales[:m],rank_bits=width,
                    amplitude_bits=p*k,padding_bits=8*(len(packet)-32)-width-p*k)

    def decode(self,packet):
        if len(packet) not in BUDGETS:raise ValueError('Unexpected packet length')
        try:return self.engine.decode(packet)
        except KeyError as exc:raise ValueError('Unrecognized packet identifier') from exc

if __name__=='__main__':
    import sys
    with np.load(sys.argv[1],allow_pickle=False) as d:
        j,=np.flatnonzero((d['family']=='NS-SVS')&(d['issue']==10)&(d['trajectory']==1129))
        forecast=d['forecast'][j]
        c=FlowPacketCodec(forecast.shape,d['weight'])
        b=c.encode(forecast)
        r=c.decode(b)
        v=c.inspect(b)
        err=np.sqrt(np.mean((d['weight'].astype(float)*(forecast.astype(float)-r))**2)/np.mean(d['weight'].astype(float)**2))*d['scale']*1000/d['speed'][j]
        assert (v['modes'],v['bits'],v['coefficients'],v['rank_bits'],v['padding_bits'])==(2,10,128,763,5)
        assert round(float(err),3)==3.918
        print(v,'weighted coding RMSE =',err)
