"""Three existing PIV checkpoints on five transferred sources at 288 bytes. No refit.

Dependencies and inputs match the parent extension. Use --extension if seeds/
is not located directly inside the extension; outputs are confined to seeds/.
"""
from __future__ import annotations
from pathlib import Path
import os,io,sys,csv,gzip,hashlib,json,zipfile,argparse
from collections import defaultdict
here=Path(__file__).resolve().parent
ap=argparse.ArgumentParser()
ap.add_argument('archive',type=Path,help='Original v1.0.2 WindField_Code_Data_Results.zip')
ap.add_argument('--extension',type=Path,default=here.parent,help='Extension containing codec/ and results/')
ap.add_argument('--fresh',type=Path,help='Poseidon poseidon.npz from export_poseidon.py')
ap.add_argument('--piv',type=Path,required=True,help='Caltech re242.npy and re650.npy')
ap.add_argument('--other',type=Path,required=True,help='Airfoil2D.zip and well_shear_re*.npz')
ap.add_argument('--dest',type=Path,default=here/'results')
ap.add_argument('--scratch',type=Path,default=here/'.work')
args=ap.parse_args()
ext=args.extension.resolve()
args.fresh=args.fresh or ext/'fresh/poseidon.npz'
dest=args.dest.resolve()
root=args.scratch.resolve()
for d in (root,dest):
    d.mkdir(exist_ok=True,parents=True)
for k in ('TEMP','TMP','TMPDIR','XDG_CACHE_HOME','MPLCONFIGDIR','TORCH_HOME','HF_HOME',
          'PIP_CACHE_DIR','NUMBA_CACHE_DIR','CUDA_CACHE_PATH','TRITON_CACHE_DIR','TORCHINDUCTOR_CACHE_DIR'):
    os.environ[k]=str(root)
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[k]='1'
sys.dont_write_bytecode=True
z=zipfile.ZipFile(args.archive)
for n in z.namelist():
    if n.startswith(('windlab/','scripts/','validation/','airfoil_and_shear_validation/')) and n.endswith(('.py','.json','.csv')):
        path=(root/n).resolve()
        assert path.is_relative_to(root)
        if not path.is_file() or path.read_bytes()!=z.read(n):
            z.extract(n,root)
sys.path[:0]=[str(ext/'codec'),str(root/'scripts'),str(root/'airfoil_and_shear_validation'),str(root)]
from windlab import runtime
runtime.configure()
import torch,numpy as np
from windlab.engine import _restore_model,seed_everything
from run_codec_control import dense_forecast
from run_airfoil_validation import load_velocity,DATA
from enum_codec import EnumCodec

def js(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))

def digest(p,algorithm='sha256'):
    with p.open('rb') as f:
        return hashlib.file_digest(f,algorithm).hexdigest()

def csvout(name,rows):
    with (dest/name).open('w',encoding='utf8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)

def zjson(n):
    return json.loads(z.read(n))

seed_everything(11,threads=2)
settings=zjson('runs/piv_primary_20261123/selected_on_validation.json')
assert settings['wire_budget']==288 and not settings['test_outcomes_used']
p11='study/20261123/model_piv/'
norm=zjson(p11+'normalization.json')
roi=np.load(io.BytesIO(z.read(p11+'roi.npy')),allow_pickle=False).astype(bool)
scale=norm['scale']
mu=np.asarray(norm['mean']).reshape(2,1,1)
models={}
proofs={}
for seed in (11,29,47):
    prefix=f'runs/piv_primary_20261123/sparse_forecast_r16_s{seed}/'
    summary=zjson(prefix+'training_summary.json')
    assert summary['seed']==seed and not summary['test_used_for_training_or_selection']
    assert zjson(prefix+'normalization.json')==norm
    path=(p11 if seed==11 else prefix)+'model.pt'
    raw=z.read(path)
    proof=hashlib.sha256(raw).hexdigest()
    assert proof==summary['model_sha256']
    saved=torch.load(io.BytesIO(raw),map_location='cpu',weights_only=True)
    model=_restore_model(saved['model_config'])
    model.load_state_dict(saved['state'])
    model.bind_codec_id(proof)
    assert model.adaptive
    models[seed]=model.eval()
    proofs[seed]={'path':path,'sha256':proof,'epoch':saved['epoch']}
st=float(np.mean(models[11].spacing))
weight=models[11].spatial_weight.numpy()
for model in models.values():
    assert np.isclose(st,np.mean(model.spacing))
    np.testing.assert_array_equal(weight,model.spatial_weight.numpy())
codec=EnumCodec((4,2,24,32),weight)
W=weight.astype('f8')**2
W/=W.mean()
v=root/'validation'
a=root/'airfoil_and_shear_validation'

def old_batches():
    plan=js(v/'protocol.json')['external']
    cursor=0
    for cond in plan['conditions']:
        stem="re"+str(cond['reynolds'])
        fp=args.piv/(stem+'.npy')
        assert digest(fp)==js(v/'input'/(stem+'.json'))['crop_sha256']
        arr=np.load(fp,allow_pickle=False).astype('f8')
        for i in range(0,len(arr),8):
            batch=arr[i:i+8]
            yield 'cylinder',np.arange(cursor,cursor+len(batch)),batch,1/cond['sampling_hz'],(plan['spacing_m'],)*2,1.,1.,None
            cursor+=len(batch)
    assert cursor==144
    def uniform(crops,seg,dt):
        max_stride=max(seg['strides'])
        issues=np.arange(5*max_stride,seg['frames']-4*max_stride,seg['issue_step'])
        for stride in seg['strides']:
            for _,_,vel in crops:
                for i in range(0,len(issues),12):
                    trial=issues[i:i+12,None]+stride*np.arange(-5,5)
                    yield vel[trial],dt*stride
    fp=args.other/'Airfoil2D.zip'
    assert digest(fp,'md5')==DATA['md5']
    cursor=0
    for seg in DATA['segments']:
        crops,info=load_velocity(fp,seg)
        for batch,dt in uniform(crops,seg,info['recorded_frame_interval_s']):
            yield 'airfoil',np.arange(cursor,cursor+len(batch)),batch,dt,tuple(info['spacing_yx_m']),1.,1.,None
            cursor+=len(batch)
    assert cursor==870
    plan=js(a/'shear_protocol.json')
    U=plan['model_units']['velocity_scale_m_s']
    L=st/(plan['reference_dx']*plan['spatial_stride'])
    seg=dict(frames=plan['source_shape'][1],strides=plan['strides'],issue_step=plan['issue_step'])
    cursor=0
    for cfg in plan['cases']:
        stem=f"well_shear_re{cfg['reynolds']}"
        fp=args.other/(stem+'.npz')
        assert digest(fp)==js(a/'input'/(stem+'.json'))['crop_sha256']
        with np.load(fp,allow_pickle=False) as bundle:
            frames,data=bundle['frames'],bundle['velocities']
        for arr in data:
            seq=np.full((seg['frames'],*arr.shape[1:]),np.nan)
            seq[frames]=arr.astype('f8')*U
            crops=[(i,None,seq[:,i]) for i in range(len(plan['crop_centers_xy']))]
            for batch,dt in uniform(crops,seg,plan['reference_dt']*(L/U)):
                yield 'shear',np.arange(cursor,cursor+len(batch)),batch,dt,(st,st),U,L,None
                cursor+=len(batch)
    assert cursor==288

def new_batches():
    with np.load(args.fresh,allow_pickle=False) as bundle:
        x={k:bundle[k] for k in bundle.files}
    np.testing.assert_array_equal(weight,x['weight'])
    np.testing.assert_array_equal(roi,x['roi'])
    np.testing.assert_array_equal(mu.ravel(),x['mu'].ravel())
    assert scale==x['scale'] and len(x['history'])==384
    for i in range(0,384,32):
        ids=np.arange(i,i+32)
        for key in ('family','stride','spatial_stride','dt','speed','length'):
            assert np.all(x[key][ids]==x[key][i])
        assert len(set(x['trajectory'][ids]))==32
        batch=np.concatenate([x['history'][ids],x['truth'][ids]],axis=1)
        yield str(x['family'][i]),ids,batch,float(x['dt'][i]),tuple(x['spacing'][i]),x['speed'][i],x['length'][i],(x['forecast'][ids],x['static'][ids])

def centroid(field,dx):
    # Centered vorticity in the interior. Integrate squared curl in the fixed ROI.
    vort=np.gradient(field[:,1],dx[1],axis=-1)-np.gradient(field[:,0],dx[0],axis=-2)
    mass=np.square(vort[:,roi])
    points=np.column_stack(np.nonzero(roi))*np.asarray(dx)
    total=mass.sum(axis=1)
    assert np.all(total>0)
    return mass@points/total[:,None]

assert not roi[[0,-1]].any() and not roi[:,[0,-1]].any()
names=['weighted','coding','total','disp','position']
records=defaultdict(list)
static_deviation={29:0.,47:0.}
static_exact={29:0,47:0}
basecheck=[]
ref={}
for scenario in ('external','new'):
    for suffix in ('','_rank'):
        with gzip.open(ext/'results'/(scenario+suffix+'.csv.gz'),'rt',encoding='utf-8',newline='') as f:
            for r in csv.DictReader(f):
                if r['predictor'] in ('full','static') and r['budget'] in ('0','288') and r['arm'] in ('raw','m4','adaptive','enum'):
                    key=(r['flow'],int(r['window']),r['predictor'],r['arm'])
                    assert key not in ref
                    ref[key]=np.asarray([float(r[key]) for key in names])
counts=defaultdict(int)
with torch.inference_mode(),gzip.open(dest/'seed_windows.csv.gz','wt',encoding='utf8',newline='',compresslevel=5) as f:
    wr=csv.writer(f)
    wr.writerow(['flow','window','seed','predictor','budget','arm','m','k',*names])
    for gen in [new_batches,old_batches]:
        for source,ids,batch,dt,dx,U,L,archived in gen():
            if counts[source]==0:print('starting',source,flush=True)
            counts[source]+=len(batch)
            assert np.all(np.isfinite(batch))
            h=torch.from_numpy(((batch[:,:6]-mu)/scale).astype('f4'))
            target=batch[:,6:]
            obs=[centroid(T,dx) for T in target]
            static_base=None
            for seed,model in models.items():
                model.dt=dt;model.spacing=dx
                full=dense_forecast(model,h).numpy()
                model.adaptive=False
                static=dense_forecast(model,h).numpy()
                model.adaptive=True
                if seed==11:
                    if archived is not None:
                        np.testing.assert_array_equal(full,archived[0])
                        np.testing.assert_array_equal(static,archived[1])
                    static_base=static
                else:
                    static_deviation[seed]=max(static_deviation[seed],float(np.abs(static-static_base).max()))
                    static_exact[seed]+=int(np.all(static==static_base,axis=(1,2,3,4)).sum())
                for pred,grid in (('full',full),('static',static)):
                    for j,(index,x) in enumerate(zip(ids,grid)):
                        original=x.astype('f8')
                        def measure(y):
                            z=y.astype('f8');vel=z*scale+mu
                            code=(z-original)**2*(scale*1000/U)**2
                            e=(vel-target[j])**2*(1000/U)**2
                            d=(centroid(vel,dx)-obs[j])*(1000/L)
                            return np.array([(W*code).mean(),code.mean(),e.mean(),np.sum((d[-1]-d[0])**2),np.sum(d*d,axis=1).mean()])
                        pkts=codec.encode_all(x,(288,),('m4','adaptive','enum'))
                        for arm in ('raw','m4','adaptive','enum'):
                            if arm=='raw':
                                y=x;m=k='';B=0
                            else:
                                pkt=pkts[288,arm]
                                assert len(pkt)==288
                                opts=codec.info(pkt)
                                m,k,B=opts['m'],opts['k'],288
                                y=codec.decode(pkt)
                            v0=measure(y)
                            assert np.isfinite(v0).all()
                            if seed==11 and (source,index,pred,arm) in ref:
                                expected=ref.pop((source,index,pred,arm))
                                basecheck.append(float(np.abs(v0-expected).max()))
                                np.testing.assert_allclose(v0,expected,rtol=1e-9,atol=1e-10)
                            records[source,seed,pred,arm].append(v0)
                            wr.writerow([source,index,seed,pred,B,arm,m,k,*v0])
assert not ref and len(basecheck)==1686*6
assert counts=={'cylinder':144,'airfoil':870,'shear':288,'NS-BB':192,'NS-SVS':192}
summary=[];contrasts=[]
for (src,seed,pred,arm),rows in sorted(records.items()):
    values=np.sqrt(np.mean(rows,axis=0))
    summary.append(dict(flow=src,seed=seed,predictor=pred,budget=(0 if arm=='raw' else 288),arm=arm,n=len(rows),**dict(zip(names,values))))
    if arm in ('adaptive','enum'):
        for reference in (['m4'] if arm=='adaptive' else ['adaptive','m4']):
            prev=np.sqrt(np.mean(records[src,seed,pred,reference],axis=0))
            ratio=100*(values/prev-1)
            contrasts.append(dict(flow=src,seed=seed,predictor=pred,budget=288,arm=arm,reference=reference,**{m+'_pct':r for m,r in zip(names,ratio)}))
csvout('seed_summary.csv',summary)
csvout('seed_effects.csv',contrasts)
ranges=[]
for src in sorted(counts):
    for pred in ('full','static'):
        for a,b in [('adaptive','m4'),('enum','adaptive'),('enum','m4')]:
            rr=[r for r in contrasts if r['flow']==src and r['predictor']==pred and r['arm']==a and r['reference']==b]
            assert len(rr)==3
            row={'flow':src,'predictor':pred,'arm':a,'reference':b}
            for m in names:
                vals=[r[m+'_pct'] for r in rr]
                row[m+'_pct_min']=min(vals);row[m+'_pct_max']=max(vals)
            ranges.append(row)
csvout('seed_ranges.csv',ranges)
checks=dict(checkpoints=proofs,windows=dict(counts),seeds=list(models),seed11_matched_rows=len(basecheck),seed11_max_abs_mse_difference=max(basecheck),
            decoded_packets=1686*3*2*3,static_prediction_max_abs_difference=static_deviation,
            static_prediction_windows_identical_to_seed11=static_exact,torch=torch.__version__,numpy=np.__version__)
(dest/'seed_check.json').write_text(json.dumps(checks,indent=2),encoding='utf8')
print(json.dumps(checks,indent=2))
