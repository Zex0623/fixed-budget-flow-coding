"""Run full-byte-budget scientific compressor controls on archived Poseidon forecasts."""
from pathlib import Path
from zipfile import ZipFile
from importlib.metadata import version
import csv, io, json, os, sys, argparse, hashlib, gzip, math
HERE=Path(__file__).resolve().parent
PLAN=json.loads((HERE/'protocol.json').read_text(encoding='utf8'))
ap=argparse.ArgumentParser()
if Path(sys.argv[0]).name=='run_heldout.py':
    ap.add_argument('additional',type=Path,help='Path to the new additional.npz arrays.')
    ap.add_argument('--followup',type=Path,required=True,help='Directory containing precision.py and the codec modules.')
    ap.add_argument('--reference',type=Path,help='Optional override of followup/results/additional.csv.gz')
else:
    ap.add_argument('archive',type=Path,help='v1.1.0 WindField_Code_Data_Results.zip')
ap.add_argument('--out',type=Path,default=HERE/'results')
ap.add_argument('--work',type=Path,default=HERE/'.work')
args=ap.parse_args()
out=args.out.resolve()
work=args.work.resolve()
for d in (out,work):
    d.mkdir(parents=True,exist_ok=True)
for key in ('TMP','TEMP','TMPDIR','XDG_CACHE_HOME','MPLCONFIGDIR','PIP_CACHE_DIR'):
    os.environ[key]=str(work)
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
sys.dont_write_bytecode=True
import numpy as np
import zfpy
from pysz import sz,szAlgorithm,szConfig,szErrorBoundMode
import hdf5plugin,h5py

def sha(value):
    return hashlib.sha256(value).hexdigest()

def read_input():
    with args.archive.open('rb') as f:
        checksum=hashlib.file_digest(f,'sha256').hexdigest()
    if checksum!=PLAN['archive_sha256']:
        raise ValueError('Expected the archived v1.1.0 package.')
    with ZipFile(args.archive) as z:
        for name in ('adaptive_codec.py','enum_codec.py'):
            (work/name).write_bytes(z.read('adaptive/codec/'+name))
        with np.load(io.BytesIO(z.read('adaptive/fresh/poseidon.npz')),allow_pickle=False) as f:
            data={k:f[k] for k in ('forecast','truth','mu','scale','weight','roi','spacing','speed',
                                   'length','trajectory','family','stride','spatial_stride')}
        meta=json.loads(z.read('adaptive/fresh/poseidon_manifest.json'))
        for key,v in data.items():
            assert sha(v.tobytes())==meta['arrays'][key]['sha256']
        refs={}
        for name in ('new','new_rank'):
            rows=csv.DictReader(io.StringIO(gzip.decompress(z.read('adaptive/results/'+name+'.csv.gz')).decode('utf-8-sig')))
            for r in rows:
                if r['predictor']=='full' and r['arm'] in ('m4','adaptive','enum'):
                    refs[int(r['window']),int(r['budget']),r['arm']]=[float(r[k]) for k in METRICS]
    return data,refs

BUDGETS=PLAN['budgets']
METRICS=('weighted','coding','total','disp','position')
SHAPE=tuple(PLAN['shape'])
ZBLOCKS=math.prod((n+3)//4 for n in SHAPE)
assert ZBLOCKS==96
BOUNDS=[2.0**(j/4) for j in range(-24,41)]
def zfp_packets(x):
    for b in BUDGETS:
        bits=(b*8)//ZBLOCKS
        rate=bits/64
        stream=zfpy.compress_numpy(x,rate=rate,write_header=False)
        assert len(stream)==((bits*ZBLOCKS+63)//64)*8<=b
        y=zfpy._decompress(stream,zfpy.type_float,SHAPE,rate=rate)
        yield b,'zfp',stream,y,rate,1,len(stream)

def sz3_packets(x):
    cfg=szConfig(SHAPE)
    cfg.cmprAlgo=szAlgorithm.INTERP_LORENZO
    cfg.errorBoundMode=szErrorBoundMode.ABS
    cfg.openmp=False
    missing=set(BUDGETS)
    minimum=math.inf
    for i,tol in enumerate(BOUNDS,1):
        cfg.absErrorBound=tol
        a,_=sz.compress(x,cfg)
        stream=a.tobytes()
        minimum=min(minimum,len(stream))
        use=[b for b in sorted(missing) if len(stream)<=b]
        if use:
            y,meta=sz.decompress(np.frombuffer(stream,dtype='u1').copy(),np.dtype('float32'),SHAPE)
            assert np.isclose(meta.absErrorBound,tol,rtol=1e-10)
            for b in use:
                yield b,'sz3',stream,y,tol,i,minimum
                missing.remove(b)
        if not missing:
            return
    for b in sorted(missing):
        yield b,'sz3',None,None,None,len(BOUNDS),minimum

def sperr_packets(x):
    # HDF5 is a memory-only wrapper. The actual filtered payload is transferred intact.
    origin=(0,)*len(SHAPE)
    for b in BUDGETS:
        minimum=math.inf
        for attempt in range(64):
            rate=(b-45.25-attempt)*8/x.size
            with h5py.File(str(work/'sender.h5'),'w',driver='core',backing_store=False) as src:
                d=src.create_dataset('src',data=x,chunks=SHAPE,**hdf5plugin.Sperr(rate=rate))
                d.flush()
                mask,stream=d.id.read_direct_chunk(origin)
                assert not mask
            minimum=min(minimum,len(stream))
            if len(stream)>b:
                continue
            # No target or fitted value from the sender is supplied to the receiving filter.
            with h5py.File(str(work/'receiver.h5'),'w',driver='core',backing_store=False) as dst:
                u=dst.create_dataset('dst',shape=SHAPE,chunks=SHAPE,dtype='<f4',**hdf5plugin.Sperr(rate=.5))
                u.id.write_direct_chunk(origin,stream,filter_mask=0)
                y=u[...]
            yield b,'sperr',stream,y,rate,attempt+1,minimum
            break
        else:
            yield b,'sperr',None,None,None,64,minimum

def centroid(x,roi,dxy):
    dy,dx=dxy
    omega=np.gradient(x[:,1],dx,axis=-1)-np.gradient(x[:,0],dy,axis=-2)
    mass=omega[:,roi]**2
    a=mass.sum(axis=1)
    if np.any(a<=0):
        return None
    pts=np.column_stack(np.nonzero(roi))*np.array([dy,dx])
    return mass@pts/a[:,None]

def run():
    d,reference=read_input()
    sys.path.insert(0,str(work))
    from enum_codec import EnumCodec
    shape=d['forecast'].shape[1:]
    assert shape==(4,2,24,32) and len(d['forecast'])==384
    roi=d['roi'].astype(bool)
    assert not roi[[0,-1]].any() and not roi[:,[0,-1]].any()
    w=d['weight'].astype('f4'); W=w.astype('f8')**2; W/=W.mean()
    codec=EnumCodec(shape,w)
    scale=float(d['scale'])
    mu=d['mu'].reshape(2,1,1)
    rc=0
    versions={name:version(name) for name in ('numpy','pysz','zfpy','h5py','hdf5plugin')}
    with gzip.open(out/'windows.csv.gz','wt',encoding='utf8',newline='',compresslevel=6) as f:
        wr=csv.writer(f)
        wr.writerow(['flow','window','trajectory','spatial_stride','temporal_stride','budget','method',
                     'layout','weight','bytes','fit','trials','min_seen_bytes','rate_or_abs','sha256',*METRICS])
        for j,x in enumerate(d['forecast']):
            if j%32==0:
                print('window',j,flush=True)
            identity=[d['family'][j],j,int(d['trajectory'][j]),int(d['spatial_stride'][j]),int(d['stride'][j])]
            forecast=x.astype('f8')
            T=d['truth'][j].astype('f8')
            vu,lu=1000/d['speed'][j],1000/d['length'][j]
            dx=d['spacing'][j]
            expected=centroid(T,roi,dx)
            assert expected is not None
            def measure(y):
                assert y.shape==shape and np.isfinite(y).all()
                y=y.astype('f8')
                cc=(y-forecast)**2*(vu*scale)**2
                phy=y*scale+mu
                e=((phy-T)*vu)**2
                loc=centroid(phy,roi,dx)
                if loc is None:
                    disp=pos=''
                else:
                    dd=(loc-expected)*lu
                    disp=np.sum((dd[-1]-dd[0])**2)
                    pos=np.sum(dd**2,axis=1).mean()
                return [(W*cc).mean(),cc.mean(),e.mean(),disp,pos]
            for (b,m),stream in codec.encode_all(x,tuple(BUDGETS),('m4','adaptive','enum')).items():
                assert len(stream)==b
                values=measure(codec.decode(stream))
                np.testing.assert_allclose(values,reference.pop((j,b,m)),rtol=1e-9,atol=1e-10)
                wr.writerow([*identity,b,m,'native','weighted',len(stream),1,1,len(stream),'',sha(stream),*values])
                rc+=1
            for weighted in PLAN['weights']:
                root_weight=w if weighted=='weighted' else np.ones_like(w)
                a=x*root_weight
                for layout in PLAN['layouts']:
                    src=np.ascontiguousarray(a.transpose(1,0,2,3) if layout=='component-major' else a,dtype='f4').reshape(SHAPE)
                    for generator in (zfp_packets,sz3_packets,sperr_packets):
                        for b,m,stream,raw,knob,calls,minimum in generator(src):
                            part=[*identity,b,m,layout,weighted]
                            if stream is None:
                                wr.writerow([*part,'',0,calls,minimum,'','',*['']*len(METRICS)])
                            else:
                                assert len(stream)<=b and np.isfinite(raw).all()
                                y=raw.reshape((2,4,24,32)).transpose(1,0,2,3) if layout=='component-major' else raw.reshape(shape)
                                values=measure(y/root_weight)
                                wr.writerow([*part,len(stream),1,calls,minimum,knob,sha(stream),*values])
                            rc+=1
    assert not reference and rc==384*3*15
    (out/'verification.json').write_text(json.dumps({'versions':versions,'rows':rc,'archived_control_rows_checked':384*3*3,
         'bit_budget_bytes':BUDGETS,'original_block_shape':SHAPE,'zfp_blocks':ZBLOCKS},indent=2),encoding='utf8')

if __name__=='__main__':
    run()
