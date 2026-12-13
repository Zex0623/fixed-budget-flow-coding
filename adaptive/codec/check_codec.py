"""Packet conformance checks and interleaved CPU timings against the original release."""
from __future__ import annotations
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
from argparse import ArgumentParser
import csv
import io
import json
import hashlib
from math import prod
from pathlib import Path
import platform
from struct import unpack_from
from time import perf_counter_ns
from zipfile import ZipFile
import numpy as np
from scipy.fft import idctn
from adaptive_codec import AdaptiveCodec, BUDGETS, MODES

SEED = 20261213
HERE = Path(__file__).resolve().parent


def save_csv(path, rows):
    with path.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def groups(z):
    """Validate the frozen forecast hashes, map test rows, load archived control packets."""
    def array(name):
        return np.load(io.BytesIO(z.read(name)), allow_pickle=False)
    for source in ('awesco','external_les','piv'):
        d = f'study/20261123/supplement/{source}/'
        meta = json.loads(z.read(d+'codec_results.json'))
        roi = array(meta['model_package'].replace(chr(92), '/')+'/roi.npy')
        cells = np.nonzero(roi)
        axes = np.meshgrid(*map(np.arange,roi.shape),indexing='ij')
        dist = sum(((a-(c.min()+c.max())/2)/((c.max()-c.min()+1)/2))**2
                   for a,c in zip(axes,cells))
        weight = np.sqrt(1+.5*np.exp(-.75*dist)).astype('f4')
        rows = json.loads(z.read(d+'window_metrics.json'))
        select = [r for r in rows if r['codec']=='joint_roi_dct' and r['wire_bytes']==288]
        inputs = {}
        for item in meta['source_inputs']:
            raw = z.read(d+item['forecast_path'])
            if hashlib.sha256(raw).hexdigest()!=item['forecast_sha256']:
                raise ValueError("Forecast hash mismatch")
            inputs[item['forecast_path'].split('_')[0]] = np.load(io.BytesIO(raw), allow_pickle=False)
        for name in sorted({r['group_id'] for r in select}):
            data = np.stack([inputs[r['test_manifest']][r['test_index']] for r in select if r['group_id']==name])
            legacy = {}
            for b in BUDGETS:
                legacy[b,'joint16'] = array(d+f'{name}_joint_roi_dct_{b}_packets.npy')
                legacy[b,'mean16'] = array(f'study/20261123/temporal_controls/{name}/temporal_mean_{b}.npy')
            yield source,name,weight,data,legacy


def independent(packet, shape, w, legacy_mean):
    """Separate scalar unpacking and SciPy inverse. Does not call the production decoder."""
    magic,version,b,h,k,mask,n,tag=unpack_from('<4sBBHHHII12x',packet)
    assert len(packet) in (160,288,544) and version==1 and h==4
    N=prod(shape[1:])
    coeff=np.zeros(prod(shape),dtype='f8')
    local=packet[32:32+n]
    assert not any(packet[32+n:]) and not any(packet[20:32])
    if magic==b'WCC1':
        assert n==4*k==len(packet)-32
        pairs=[unpack_from('<He',local,4*i) for i in range(k)]
        assert max(i for i,q in pairs)<N*(1 if legacy_mean else 4)
    else:
        assert magic==b'WAC1'
        modes=[i for i in range(4) if mask&(1<<i)]
        assert modes[0]==0 and b==(len(modes)*N-1).bit_length()
        assert k==((len(packet)-32)*8)//(b+16)
        nb=(k*b+7)//8
        stream=int.from_bytes(local[:nb],'little')
        positions=[(stream>>(b*i)) & ((1<<b)-1) for i in range(k)]
        assert not (stream>>(k*b)) and len(local)==nb+2*k
        pairs=[(modes[i//N]*N+(i%N),unpack_from('<e',local,nb+2*j)[0]) for j,i in enumerate(positions)]
    indices,values=map(np.asarray,zip(*pairs))
    assert np.all(np.diff(indices)>0) and np.all(np.isfinite(values))
    coeff[indices]=values
    return idctn(coeff.reshape(shape),axes=(0,*range(2,len(shape))),type=2,norm='ortho',workers=1)/w


def direct_candidates(x,w):
    """Brute-force search over all allowed supports, with no per-mode shortlist."""
    y=x*w
    for axis in (0,*range(2,x.ndim)):
        n=x.shape[axis]
        mat=np.cos((np.pi/n)*np.arange(n)[:,None]*(np.arange(n)+.5)[None,:])*np.sqrt(2/n)
        mat[0]/=np.sqrt(2)
        y=np.moveaxis(np.moveaxis(y,axis,-1)@mat.astype('f4').T,-1,axis)
    y=y.astype('f8').reshape(4,-1)
    q=y.astype('f2').astype('f8')
    delta=2*y*q-q*q
    N=y.shape[1]
    comparisons={b:{} for b in BUDGETS}
    for mask in range(1,16,2):
        active=[i for i in range(4) if (1<<i)&mask]
        g=delta[active].ravel()
        # Complete descending sort. Stable order resolves equal gains.
        order=np.argsort(-g,kind='stable')
        for b in BUDGETS:
            k=(b-32)*8//(16+(len(g)-1).bit_length())
            keep=np.sort(order[:k])
            score=float(g[keep].sum())
            comparisons[b][mask]=(score,len(active),-mask)
    return comparisons


def rejected(codec, data):
    try:
        codec.decode(data)
    except ValueError:
        return
    raise AssertionError('Malformed packet was accepted.')


def adversarial():
    """Zero field, repeated ties, nonprefix optima, overflow and corrupted framing."""
    rng=np.random.default_rng(SEED)
    cases=0
    for shape in ((4,3,8,16,24),(4,2,24,32)):
        w=np.ones(shape[2:],dtype='f4')
        codec=AdaptiveCodec(shape,w)
        x=np.zeros(shape,dtype='f4')
        for budget in BUDGETS:
            q=codec.encode(x,budget)
            assert codec.info(q)['mask']==15 and (codec.decode(q)==0).all()
            for f in (q[:-1], q[:10]+b'\0\0'+q[12:], q[:32]+bytes(budget-32)):
                rejected(codec,f)
                cases+=1
            x.fill(1)
            assert codec.encode(x,budget,'subset')==codec.encode(x,budget,'subset')
            x.fill(0)
        for m in ('m1','m2','m3','m4'):
            q=codec.encode(x,288,m)
            md=codec.info(q)
            if md['padding_bits']>=8:
                rejected(codec,q[:-1]+b'\1')
                cases+=1
        for value in (np.nan,np.inf,1.e7):
            x.fill(value)
            with np.errstate(all='ignore'):
                try:
                    codec.encode(x,288)
                except FloatingPointError:
                    cases+=1
                    continue
            raise AssertionError('Nonfinite coefficient survived.')
        # Generate a nonprefix optimum by concentrating temporal variation in mode 3.
        p=rng.standard_normal(size=shape[1:]).astype('f4')
        t=np.cos((np.arange(4)+.5)*3*np.pi/4).astype('f4')
        x=(1+np.float32(np.sqrt(2))*t.reshape((4,)+(1,)*(p.ndim)))*p
        q=codec.encode(x,288,'subset')
        assert codec.info(q)['mask']==(11 if len(shape)==5 else 9)
        np.testing.assert_allclose(independent(q,shape,w,False),codec.decode(q),rtol=2e-5,atol=8e-6)
    return cases


def verify(z,dest):
    rows=[]
    counters=dict(total_windows=0,decoded=0,legacy_byte_matches=0,legacy_total=0,
                  independent_search_checks=0,repeat_packets=0,
                  corrupted_or_invalid_rejected=adversarial(),max_abs_decode_deviation=0.,
                  worst_weighted_excess=0.)
    for src,g,w,data,legacy in groups(z):
        codec=AdaptiveCodec(data.shape[1:],w)
        for j,x in enumerate(data):
            counters['total_windows']+=1
            packets=codec.encode_all(x)
            assert len(packets)==len(BUDGETS)*len(MODES)
            again=codec.encode_all(x)
            assert packets==again
            counters['repeat_packets']+=len(again)
            brute=direct_candidates(x,w)
            for b in BUDGETS:
                errs={}
                for method in MODES:
                    packet=packets[b,method]
                    assert len(packet)==b
                    if j in (0,len(data)//2,len(data)-1):
                        assert codec.encode(x,b,method)==packet
                    if method in ('mean16','joint16'):
                        ref=legacy[b,method][j].tobytes()
                        counters['legacy_total']+=1
                        counters['legacy_byte_matches']+=int(ref==packet)
                        if ref!=packet:
                            print('legacy bytes differ',g,j,b,method,flush=True)
                    md=codec.info(packet)
                    if method in ('adaptive','subset'):
                        family=(1,3,7,15) if method=='adaptive' else tuple(range(1,16,2))
                        best=max(family,key=lambda m:brute[b][m])
                        assert best==md['mask'],(g,j,b,method,best,md)
                        counters['independent_search_checks']+=1
                    y=codec.decode(packet)
                    y2=independent(packet,x.shape,w,method=='mean16')
                    np.testing.assert_allclose(y,y2,rtol=2e-5,atol=8e-6)
                    worst=float(np.abs(y-y2).max())
                    counters['max_abs_decode_deviation']=max(counters['max_abs_decode_deviation'],worst)
                    counters['decoded']+=1
                    errs[method]=float(np.mean(((x.astype('f8')-y)*w)**2))
                    rows.append(dict(source=src,group=g,window=j,bytes=b,method=method,mask=md['mask'],
                                     width=md['bits'],entries=md['k'],padding=md['padding_bits'],
                                     max_inverse_difference=worst,weighted_mse_normalized=errs[method],
                                     sha256=hashlib.sha256(packet).hexdigest()))
                ex=max(errs['adaptive']-min(errs[f'm{i}'] for i in range(1,5)), errs['subset']-errs['adaptive'])
                counters['worst_weighted_excess']=max(counters['worst_weighted_excess'],ex)
                assert ex<5.e-7
        print('verified',g,len(data),flush=True)
    assert counters['total_windows']==468
    save_csv(dest/'codec_verification.csv',rows)
    (dest/'codec_verification.json').write_text(json.dumps(counters,indent=2),encoding='utf8')
    print(counters,flush=True)


def cpu_name():
    if os.name=='nt':
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,r'HARDWARE\DESCRIPTION\System\CentralProcessor\0') as key:
            return winreg.QueryValueEx(key,'ProcessorNameString')[0].strip()
    return platform.processor()


def timing(z, dest, codec_factory=AdaptiveCodec, modes=MODES):
    """Pass a factory(shape, root_weight) and its encode mode names for extra codecs."""
    dest=Path(dest)
    dest.mkdir(parents=True,exist_ok=True)
    modes=tuple(modes)
    rng=np.random.default_rng(SEED)
    arrays={}
    for src,group,w,data,legacy in groups(z):
        arrays.setdefault(src,[]).append((group,w,data))
    rows=[]
    for src,items in arrays.items():
        total=sum(len(t[2]) for t in items)
        # Spread samples across all source groups, then interleave operations.
        choices=np.floor((np.arange(min(total,64))+.5)*total/min(total,64)).astype(int)
        frames=[(g,j,x) for g,w,raw in items for j,x in enumerate(raw)]
        codec=codec_factory(frames[0][2].shape,items[0][1])
        for _,test_w,_ in items:
            np.testing.assert_array_equal(items[0][1],test_w)
        ops=[(b,m) for b in BUDGETS for m in modes]
        for _ in range(2):
            for b,m in ops:
                codec.decode(codec.encode(frames[0][2],b,m))
        for rep in range(3):
            for pos in rng.permutation(choices):
                group,j,x=frames[pos]
                for i in rng.permutation(len(ops)):
                    b,m=ops[i]
                    t=perf_counter_ns()
                    pkt=codec.encode(x,b,m)
                    te=perf_counter_ns()
                    decoded=codec.decode(pkt)
                    td=perf_counter_ns()
                    assert decoded.shape==x.shape and len(pkt)==b
                    rows.append(dict(source=src,group=group,window=j,round=rep,bytes=b,method=m,
                                     encode_us=(te-t)*.001,decode_us=(td-te)*.001,
                                     round_trip_us=(td-t)*.001))
        print('timed',src,len(choices),flush=True)
    save_csv(dest/'codec_timing_windows.csv',rows)
    stats=[]
    for src in arrays:
        for b,m in ops:
            rr=[r for r in rows if (r['source'],r['bytes'],r['method'])==(src,b,m)]
            rec=dict(source=src,bytes=b,method=m,windows=len(rr)//3,measurements=len(rr))
            for key in ('encode_us','decode_us','round_trip_us'):
                a=np.array([r[key] for r in rr])
                for name,value in zip(('q25','median','q75'),np.quantile(a,[.25,.5,.75])):
                    rec[key+'_'+name]=round(float(value),4)
            stats.append(rec)
    save_csv(dest/'codec_timing.csv',stats)
    machine=dict(processor=cpu_name(),system=platform.platform(),python=platform.python_version(),
                 numpy=np.__version__,threads=1,seed=SEED,inference_included=False,
                 warmup_calls_per_arm=2,rounds=3,timer='perf_counter_ns',unit='microseconds')
    (dest/'codec_host.json').write_text(json.dumps(machine,indent=2),encoding='utf8')


if __name__=='__main__':
    ap=ArgumentParser()
    ap.add_argument('archive',type=Path,help='v1.0.2 WindField_Code_Data_Results.zip')
    ap.add_argument('--dest',type=Path,default=HERE)
    ap.add_argument('--task',choices=('all','verify','time'),default='all')
    args=ap.parse_args()
    args.dest.mkdir(parents=True,exist_ok=True)
    with ZipFile(args.archive) as z:
        if args.task in ('all','verify'):
            verify(z,args.dest)
        if args.task in ('all','time'):
            timing(z,args.dest)
