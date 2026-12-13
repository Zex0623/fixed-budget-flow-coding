"""Additional fixed configurations that remove offsets or separate velocity components."""
from run_scientific import *
from scipy.fft import dct, idct

SHAPES={
 'center3d':('zfp','sz3','sperr'),
 'center_lead3d':('zfp','sz3','sperr'),
 'mean2d':('zfp','sz3','sperr'),
 'center_mean2d':('zfp','sz3','sperr'),
 'split3d':('zfp','sz3','sperr'),
 'splitmean':('zfp','sz3','sperr'),
 'splitrows':('sperr',),
 'splittile':('sperr',),
 'splitswap':('sperr',),
 'splitdct':('sperr',),
}

def arrange(x,mode):
    # Input is a normalized, optionally weighted forecast with shape (T,C,Y,X).
    aux=b''
    if mode.startswith('center'):
        dims=(2,3) if mode=='center_lead3d' else (0,2,3)
        offsets=x.mean(axis=dims,keepdims=True,dtype='f8').astype('<f4')
        x=x-offsets
        aux=offsets.tobytes()
    stack=x.transpose(1,0,2,3)
    mean=x.mean(axis=0,dtype='f8').astype('f4')
    if mode in ('mean2d','center_mean2d'):
        parts=[mean.reshape(48,32)]
    elif mode=='splitmean':
        parts=list(mean)
    elif mode in ('split3d','splitswap'):
        parts=list(stack)
    elif mode=='splitrows':
        parts=[u.reshape(96,32) for u in stack]
    elif mode=='splittile':
        parts=[u.reshape(2,2,24,32).transpose(0,2,1,3).reshape(48,64) for u in stack]
    elif mode=='splitdct':
        parts=[u[:2].reshape(48,32) for u in dct(stack,axis=1,norm='ortho')]
    else:
        parts=[stack.reshape(8,24,32)]
    return aux,[np.ascontiguousarray(v,dtype='<f4') for v in parts]

def recover(restored,mode,aux):
    if mode in ('mean2d','center_mean2d','splitmean'):
        y=np.broadcast_to(np.stack(restored).reshape(2,24,32),(4,2,24,32))
    elif mode=='splittile':
        y=np.stack(restored).reshape(2,2,24,2,32).transpose(0,1,3,2,4).reshape(2,4,24,32).transpose(1,0,2,3)
    elif mode=='splitdct':
        tmp=np.zeros((2,4,24,32),dtype='f4')
        tmp[:,:2]=np.stack(restored).reshape(2,2,24,32)
        y=idct(tmp,axis=1,norm='ortho').transpose(1,0,2,3)
    else:
        y=np.stack(restored).reshape(2,4,24,32).transpose(1,0,2,3)
    if aux:
        y=y+np.frombuffer(aux,'<f4').reshape(-1,2,1,1)
    return y


def streams(x,method,limits,swap):
    shape=x.shape
    found={}
    if method=='zfp':
        blocks=math.prod((n+3)//4 for n in shape)
        for b in limits:
            bp=(b//8)*64//blocks
            if bp<9:
                continue
            rate=bp/(4**x.ndim)
            dat=zfpy.compress_numpy(x,rate=rate,write_header=False)
            assert len(dat)==((blocks*bp+63)//64)*8<=b
            y=zfpy._decompress(dat,zfpy.type_float,shape,rate=rate)
            found[b]=(dat,y,rate,1)
    elif method=='sz3':
        cfg=szConfig(shape)
        cfg.cmprAlgo=szAlgorithm.INTERP_LORENZO
        cfg.errorBoundMode=szErrorBoundMode.ABS
        cfg.openmp=False
        for trial,tol in enumerate(BOUNDS,1):
            cfg.absErrorBound=tol
            z,_=sz.compress(x,cfg)
            dat=z.tobytes()
            fits=[b for b in limits if b not in found and len(dat)<=b]
            if fits:
                y,meta=sz.decompress(np.frombuffer(dat,dtype='u1').copy(),np.dtype('float32'),shape)
                assert np.isclose(meta.absErrorBound,tol,rtol=1e-10)
                for b in fits:
                    found[b]=(dat,y,tol,trial)
            if len(found)==len(limits):
                break
    elif method=='sperr':
        origin=(0,)*x.ndim
        for b in limits:
            header=45.25 if x.ndim==3 else 27.25
            for attempt in range(64):
                rate=(b-header-attempt)*8/x.size
                if rate<=0:break
                with h5py.File(str(work/'sender.h5'),'w',driver='core',backing_store=False) as src:
                    ds=src.create_dataset('src',data=x,chunks=shape,**hdf5plugin.Sperr(rate=rate,swap=swap))
                    ds.flush()
                    mask,dat=ds.id.read_direct_chunk(origin)
                    assert not mask
                if len(dat)>b:
                    continue
                with h5py.File(str(work/'receiver.h5'),'w',driver='core',backing_store=False) as dst:
                    u=dst.create_dataset('dst',shape=shape,dtype='<f4',chunks=shape,**hdf5plugin.Sperr(rate=.5,swap=swap))
                    u.id.write_direct_chunk(origin,dat,filter_mask=0)
                    y=u[...]
                found[b]=(dat,y,rate,attempt+1)
                break
    return found


def run_extra():
    d,_=read_input()
    roi=d['roi'].astype(bool)
    w=d['weight'].astype('f4'); W=w.astype('f8')**2; W/=W.mean()
    scale=float(d['scale']);mu=d['mu'].reshape(2,1,1)
    with gzip.open(out/'sensitivity_windows.csv.gz','wt',encoding='utf8',newline='',compresslevel=6) as f:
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
                    if mode not in ('splitmean','mean2d','center_mean2d','splitdct'):
                        np.testing.assert_allclose(recover(parts,mode,aux),a,rtol=2e-6,atol=3e-6)
                    for method in methods:
                        splitlen=(method=='sz3' and len(parts)==2)
                        sizes=[(b-len(aux)-2*int(splitlen))//len(parts) for b in BUDGETS]
                        encoded=[streams(field,method,sizes,mode=='splitswap') for field in parts]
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
