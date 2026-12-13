"""Reproduce the fixed-forecast codec and predictor experiments from v1.0.2 plus the two new sources."""
from pathlib import Path
import os, hashlib, json, csv, math, sys, io, gzip, argparse, zipfile
here = Path(__file__).resolve().parent
p=argparse.ArgumentParser()
p.add_argument('archive',type=Path,help='v1.0.2 WindField_Code_Data_Results.zip')
p.add_argument('--piv',type=Path,help='directory containing re242.npy and re650.npy')
p.add_argument('--other',type=Path,help='directory containing Airfoil2D.zip and the two well_shear_*.npz files')
p.add_argument('--fresh',type=Path,default=here.parent/'adaptive/fresh/poseidon.npz')
p.add_argument('--part',choices=['original','external','new','scale','all'],default='all')
p.add_argument('--rank', action='store_true',help='run the additional enumerative-index study')
p.add_argument('--scratch',type=Path,default=here/'.work')
args=p.parse_args()
root=args.scratch.resolve()
root.mkdir(exist_ok=True,parents=True)
for key in ['TEMP','TMP','TMPDIR','XDG_CACHE_HOME','MPLCONFIGDIR','TORCH_HOME']:
 os.environ[key]=str(root)
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='1'
sys.dont_write_bytecode=True
Z=zipfile.ZipFile(args.archive)
for n in Z.namelist():
 if (n.startswith(('windlab/','scripts/','validation/','airfoil_and_shear_validation/')) and n.endswith(('.py','.json','.csv'))) or n.startswith('study/20261123/model_piv/'):
  assert (root/n).resolve().is_relative_to(root)
  if not (root/n).exists() or hashlib.sha256((root/n).read_bytes()).digest()!=hashlib.sha256(Z.read(n)).digest(): Z.extract(n,root)
sys.path[:0]=[str(here),str(root/'scripts'),str(root/'validation'),str(root/'airfoil_and_shear_validation'),str(root)]
from windlab import runtime
runtime.configure()
import numpy as np,torch
from run_codec_control import read_frozen,dense_forecast
from windlab.engine import seed_everything
from run_airfoil_validation import load_velocity,DATA
from adaptive_codec import AdaptiveCodec
if args.rank:from enum_codec import EnumCodec
input1=args.piv
input2=args.other
v=root/'validation'
a=root/'airfoil_and_shear_validation'
def js(p):return json.loads(p.read_text('utf-8-sig'))
def checksum(p,m='sha256'):
 with p.open('rb') as f:return hashlib.file_digest(f,m).hexdigest()
def getcsv(p):
 with p.open('r',encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
seed_everything(11,threads=2)
model,_,norm,roi,proof=read_frozen(root/'study/20261123/model_piv')
s=norm['scale']; mu=np.asarray(norm['mean']).reshape(2,1,1)
st=float(np.mean(model.spacing))
weight=model.spatial_weight.numpy()
rates=(160,288,544)
def cylinders():
 p=js(v/'protocol.json')['external']
 for cond in p['conditions']:
  re=cond['reynolds']; name='re'+str(re)
  fp=input1/(name+'.npy')
  assert checksum(fp)==js(v/'input'/(name+'.json'))['crop_sha256']
  data=np.load(fp,allow_pickle=False).astype('f8')
  for x in range(0,len(data),8):yield re,None,data[x:x+8],1/cond['sampling_hz'],(p['spacing_m'],)*2,1,1
def uniform(crops,seg,info,traj,spd,L):
 stride_max=max(seg['strides'])
 issues=np.arange(5*stride_max,seg['frames']-4*stride_max,seg['issue_step'])
 for stride in seg['strides']:
  for crop,_,u in crops:
   for i in range(0,len(issues),12):
    group=issues[i:i+12]
    ss=u[group[:,None]+stride*np.arange(-5,5)]
    yield seg['name'],(crop,stride,group,traj),ss,info['recorded_frame_interval_s']*stride,info['spacing_yx_m'],spd,L
def airfoils():
 fp=input2/'Airfoil2D.zip';assert checksum(fp,'md5')==DATA['md5']
 for seg in DATA['segments']:
  crops,info=load_velocity(fp,seg)
  yield from uniform(crops,seg,info,0,1,1)
def shear(override=None):
 p=js(a/'shear_protocol.json');u=p['model_units']['velocity_scale_m_s'] if override is None else override
 L=st/(p['reference_dx']*p['spatial_stride'])
 info={'recorded_frame_interval_s':p['reference_dt']*(L/u),'spacing_yx_m':(st,st)}
 for cond in p['cases']:
  stub='well_shear_re'+str(cond['reynolds'])
  fp=input2/(stub+'.npz')
  assert checksum(fp)==js(a/'input'/(stub+'.json'))['crop_sha256']
  with np.load(fp,allow_pickle=False) as inp:fr=inp['frames'];data=inp['velocities']
  seg={'name':stub,'frames':p['source_shape'][1],'strides':p['strides'],'issue_step':p['issue_step']}
  for i,vel in enumerate(data):
   sample=np.full((seg['frames'],*vel.shape[1:]),np.nan)
   sample[fr]=vel.astype(float)*u
   crops=[(j,None,sample[:,j]) for j in range(len(p['crop_centers_xy']))]
   yield from uniform(crops,seg,info,i,u,L)

def reliability(history, full):
 # Rolling one-step validation uses only observed frames 1...6.
 num=den=0.
 for h in range(2,6):
  last=history[:,h-1]
  speed=model._horizontal_speed(history[:,:h])
  shift=model._shift(last,speed,history.new_tensor([model.dt]))[:,0]-last
  num=num+((history[:,h]-last)*shift).flatten(1).sum(-1)
  den=den+shift.square().flatten(1).sum(-1)
 beta=torch.where(den>0,num/den,torch.zeros_like(num)).clamp(0,1)
 last=history[:,-1:, ...]
 pred=last+beta.view(-1,1,1,1,1)*(torch.as_tensor(full)-last)
 return beta.numpy(),pred.numpy()
def old_flows():
 for src,nm,fn in [('cylinder',v/'results/external_windows.csv',cylinders),('airfoil',a/'results/airfoil_windows.csv',airfoils),('shear',a/'results/shear_windows.csv',shear)]:
  ref=getcsv(nm);j=0
  for cid,key,samples,dt,dx,speed,L in fn():
   model.dt=dt;model.spacing=tuple(dx)
   h=torch.from_numpy(((samples[:,:6]-mu)/s).astype('f4'))
   full=dense_forecast(model,h).numpy()
   adv=model._shift(h[:,-1],model._horizontal_speed(h),torch.arange(1,5,dtype=torch.float32)*dt).numpy()
   pers=h[:,-1:].expand(-1,4,-1,-1,-1).numpy()
   assert model.adaptive
   model.adaptive=False
   static=dense_forecast(model,h).numpy()
   model.adaptive=True
   alpha,mix=reliability(h,full)
   for pos,F in enumerate(full):
    r=ref[j]
    if src=='cylinder':
     assert int(r['reynolds'])==cid and int(r['start_index'])==[5,35,65][j%3]
     block=int(r['sequence_index']);stride=crop=1
    else:
     assert r['segment']==cid and (int(r['crop']),int(r['stride']),int(r['issue_index']))==(key[0],key[1],key[2][pos])
     if src=='shear': assert key[3]==int(r['trajectory'])
     block=int(r['trajectory']) if src=='shear' else int(r['issue_index'])//(10 if cid.startswith('10') else 30)
     stride=r['stride'];crop=r['crop']
    pred=dict(full=F,persist=pers[pos],adv=adv[pos],static=static[pos],mix=mix[pos])
    yield (src,cid,block,j,stride,crop,float(alpha[pos])),pred,samples[pos,6:],mu,s,weight,roi,dx,1000/speed,1000/L,r
    j+=1
  assert j==len(ref)
def new_flows():
 with np.load(args.fresh,allow_pickle=False) as f: x={k:f[k] for k in f.files}
 np.testing.assert_allclose(x['mu'].ravel(),mu.ravel());assert np.isclose(s,x['scale'])
 np.testing.assert_array_equal(x['weight'],weight);np.testing.assert_array_equal(x['roi'].astype(bool),roi)
 assert len(x['history'])==384
 for j,F in enumerate(x['forecast']):
  model.dt=float(x['dt'][j]);dx=model.spacing=tuple(x['spacing'][j])
  h=torch.from_numpy(((x['history'][j:j+1]-mu)/s).astype('f4'))
  alpha,mix=reliability(h,F[None])
  pred=dict(full=F,persist=x['persist'][j],adv=x['adv'][j],static=x['static'][j],mix=mix[0])
  yield (str(x['family'][j]),'heldout',int(x['trajectory'][j]),j,int(x['stride'][j]),int(x['spatial_stride'][j]),float(alpha[0])),pred,x['truth'][j],mu,s,weight,roi,dx,1000/x['speed'][j],1000/x['length'][j],None
def arr(n):return np.load(io.BytesIO(Z.read(n)),allow_pickle=False)
def original():
 for tag in ['awesco','external_les','piv']:
  prefix='study/20261123/supplement/'+tag+'/'
  meta=json.loads(Z.read(prefix+'codec_results.json'));files=json.loads(Z.read(prefix+'window_metrics.json'))
  modelpath=meta['model_package'].replace(chr(92),'/')
  region=arr(modelpath+'/roi.npy').astype(bool)
  axes=np.meshgrid(*[np.arange(u) for u in region.shape],indexing='ij')
  dist=sum(((a-(c.min()+c.max())/2)/((c.max()-c.min()+1)/2))**2 for a,c in zip(axes,np.nonzero(region)))
  w=np.sqrt(1+0.5*np.exp(-.75*dist)).astype('f4')
  dx=json.loads(Z.read(modelpath+'/data_spec.json'))['spacing']
  units=1000 if tag=='piv' else 1
  scale=meta['normalization']['scale'];offset=np.array(meta['normalization']['mean']).reshape(1,-1,*([1]*region.ndim))
  for item in meta['source_inputs']:
   name=prefix+item['forecast_path']
   assert hashlib.sha256(Z.read(name)).hexdigest()==item['forecast_sha256']
   forecasts=arr(name)
   spec=item['forecast_path'].split('_')[0]
   mf=item['source_manifest'].replace(chr(92),'/')
   truth={r['case_id']:arr(mf.rsplit('/',1)[0]+'/'+r['path']) for r in json.loads(Z.read(mf))['segments'] if r['split']=='test'}
   for row in files:
    if row['codec']!='joint_roi_dct' or row['wire_bytes']!=288 or row['test_manifest']!=spec:continue
    F=forecasts[row['test_index']];start=row['start_index']+6
    T=truth[row['case_id']][start:start+4].astype('f8')
    block=math.floor((row['forecast_time']+1e-9)/{'awesco':30,'external_les':1200,'piv':5}[tag])
    yield (row['group_id'], 'original',row['case_id']+'_'+str(block),row['test_index'],1,0,''),{'full':F},T,offset,scale,w,region,dx,units,units,row

def track(x,roi,dx):
 if x.ndim!=4:return None
 dy,dx=dx
 rot=(x[:,1,1:-1,2:]-x[:,1,1:-1,:-2])/(2*dx)-(x[:,0,2:,1:-1]-x[:,0,:-2,1:-1])/(2*dy)
 inner=roi[1:-1,1:-1];iy,ix=np.nonzero(inner)
 mass=rot[:,inner]**2
 if (mass.sum(axis=1)<=0).any():return None
 return (mass@np.column_stack(((ix+1)*dx,(iy+1)*dy)))/mass.sum(axis=1,keepdims=True)
