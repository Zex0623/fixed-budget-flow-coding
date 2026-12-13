"""Additional fixed configurations that remove offsets or separate velocity components."""
from run_scientific import *
from scipy.fft import dct, idct

SHAPES={name:('sperr',) for name in json.loads((HERE/'axis_protocol.json').read_text(encoding='utf8'))['layouts']}
from run_sensitivity import streams

def arrange(x,mode):
    aux=b''
    if mode.startswith('center'):
        offsets=x.mean(axis=(0,2,3),keepdims=True,dtype='f8').astype('<f4')
        x=x-offsets; aux=offsets.tobytes()
    mean=x.mean(axis=0,dtype='f8').astype('f4')
    if mode=='splitmean_swap':
        parts=list(mean)
    elif mode.startswith('center_mean2d_h'):
        parts=[np.hstack(mean)]
    elif mode=='center_mean2d_swap':
        parts=[mean.reshape(48,32)]
    elif mode=='center3d_major_swap':
        parts=[x.reshape(8,24,32)]
    else:
        parts=[x.transpose(1,0,2,3).reshape(8,24,32)]
    return aux,[np.ascontiguousarray(v,dtype='<f4') for v in parts]

def recover(restored,mode,aux):
    if mode.startswith('center_mean2d_h'):
        temp=np.stack(np.split(restored[0],2,axis=1));y=np.broadcast_to(temp,(4,2,24,32))
    elif 'mean' in mode:
        y=np.broadcast_to(np.stack(restored).reshape(2,24,32),(4,2,24,32))
    elif mode=='center3d_major_swap':
        y=restored[0].reshape(4,2,24,32)
    else:
        y=restored[0].reshape(2,4,24,32).transpose(1,0,2,3)
    if aux:
        y=y+np.frombuffer(aux,'<f4').reshape(-1,2,1,1)
    return y


def run_extra():
    d,_=read_input()
    roi=d['roi'].astype(bool)
    w=d['weight'].astype('f4'); W=w.astype('f8')**2; W/=W.mean()
    scale=float(d['scale']);mu=d['mu'].reshape(2,1,1)
    with gzip.open(out/'axis_windows.csv.gz','wt',encoding='utf8',newline='',compresslevel=6) as f:
        wr=csv.writer(f)
        wr.writerow(['flow','window','trajectory','spatial_stride','temporal_stride','budget','method',
                     'layout','weight','bytes','fit','trials','min_seen_bytes','rate_or_abs','sha256',*METRICS])
        for j,x in enumerate(d['forecast']):
            if j%32==0: print('window',j,flush=True)
            identity=[d['family'][j],j,int(d['trajectory'][j]),int(d['spatial_stride'][j]),int(d['stride'][j])]
            forecast=x.astype('f8')
            T=d['truth'][j].astype('f8')
            vu,lu=1000/d['speed'][j],1000/d['length'][j]
            dx=d['spacing'][j]
            expected=centroid(T,roi,dx)
            assert expected is not None
            def measure(y):
                assert y.shape==x.shape and np.isfinite(y).all()
                y=y.astype('f8')
                cc=(y-forecast)**2*(vu*scale)**2
                phy=y*scale+mu
                e=((phy-T)*vu)**2
                loc=centroid(phy,roi,dx)
                if loc is None:disp=pos=''
                else:
                    dd=(loc-expected)*lu
                    disp=np.sum((dd[-1]-dd[0])**2)
                    pos=np.sum(dd**2,axis=1).mean()
                return [(W*cc).mean(),cc.mean(),e.mean(),disp,pos]
            for weighted in PLAN['weights']:
                root_weight=w if weighted=='weighted' else np.ones_like(w)
                a=x*root_weight
                for mode,methods in SHAPES.items():
                    aux,parts=arrange(a,mode)
                    if 'mean' not in mode:
                        np.testing.assert_allclose(recover(parts,mode,aux),a,rtol=2e-6,atol=3e-6)
                    for method in methods:
                        splitlen=(method=='sz3' and len(parts)==2)
                        sizes=[(b-len(aux)-2*int(splitlen))//len(parts) for b in BUDGETS]
                        encoded=[streams(field,method,sizes,mode.endswith('swap')) for field in parts]
                        for lim,b in zip(sizes,BUDGETS):
                            part=[*identity,b,method,mode,weighted]
                            if not all(lim in bundle for bundle in encoded):
                                wr.writerow([*part,'',0,'','','','',*['']*len(METRICS)])
                                continue
                            payloads,ys,rates,trials=zip(*(bundle[lim] for bundle in encoded))
                            if len(parts)==2 and not splitlen: assert len(payloads[0])==len(payloads[1])
                            lengths=len(payloads[0]).to_bytes(2,'little') if splitlen else b''
                            stream=aux+lengths+b''.join(payloads)
                            assert len(stream)<=b
                            y=recover(ys,mode,stream[:len(aux)])/root_weight
                            values=measure(y)
                            wr.writerow([*part,len(stream),1,sum(trials),'','|'.join(map(str,rates)),sha(stream),*values])
if __name__=='__main__':run_extra()
