"""Re-run frozen PIV inference for every issue time from the fixed 24 x 32 crops."""
from pathlib import Path
from zipfile import ZipFile
import sys,os,json,hashlib
from collections import defaultdict
from fetch_multi import HERE,PLAN,digest,sha,arguments

def main():
 import argparse
 parser=argparse.ArgumentParser(add_help=False)
 parser.add_argument('--release',type=Path,required=True,help='v1.0.2 or v1.1.0 zip or root')
 entry,remaining=parser.parse_known_args()
 sys.argv[1:]=remaining
 args=arguments()
 # Restrict staging to the predictor package, library and codec-control scripts.
 root=args.work/'pkg';root.mkdir(exist_ok=True)
 src=entry.release
 nested='base/WindField_Code_Data_Results.zip'
 if src.is_dir() and (src/nested).is_file():src=src/nested
 if src.is_file():
  import io
  with ZipFile(src) as external:
   if nested in external.namelist():src=io.BytesIO(external.read(nested))
  with ZipFile(src) as z:
   for name in z.namelist():
    if name.startswith(('windlab/','scripts/','study/20261123/model_piv/')) and not name.endswith('/'):
     assert (root/name).resolve().is_relative_to(root)
     z.extract(name,root)
 else:
  import shutil
  for name in ('windlab','scripts','study/20261123/model_piv'):
   shutil.copytree(src/name,root/name,dirs_exist_ok=True)
 sys.path[:0]=[str(root),str(root/'scripts')]
 from windlab import runtime
 from windlab.engine import seed_everything
 from run_codec_control import read_frozen,dense_forecast
 import numpy as np,torch
 seed_everything(11,threads=2)
 model,_,norm,roi,proof=read_frozen(root/'study/20261123/model_piv')
 assert proof=='44bde9db32adb2bb4c97744bad925494f28ff5959216cc6cac0e569937fbc184'
 mu=np.array(norm['mean'],dtype='f8')
 s=float(norm['scale']);step=float(np.mean(model.spacing))
 speed=0.05;L=step/(2/128)
 model.spacing=(step,step)
 model.dt=0.05*L/speed
 for group,(lo,hi) in PLAN['cohorts'].items():
  if args.cohort not in (group,'both'):continue
  n=hi-lo
  data=defaultdict(list)
  for family in PLAN['sources']:
   label=group+'_'+family
   crop=np.load(args.work/(label+'.npy'),allow_pickle=False)
   raw=json.loads((HERE/(label+'_source.json')).read_text('utf8'))
   assert raw['crop_sha256']==sha(crop.tobytes()) and raw['protocol_sha256']==digest
   assert crop.shape==(n,21,2,24,32)
   for i in range(5,17):
    segment=crop[:,i-5:i+5].astype('f8')*speed
    # Six past frames end at i. All four target times lie strictly after i.
    his=segment[:,:6].copy()
    history=torch.from_numpy(((his-mu.reshape(2,1,1))/s).astype('f4'))
    with torch.inference_mode():
     pred=dense_forecast(model,history)
     vel=model._horizontal_speed(history)
     adv=model._shift(history[:,-1],vel,torch.arange(1,5,dtype=torch.float32)*model.dt)
     persist=history[:,-1:].expand(-1,4,-1,-1,-1)
     assert model.adaptive
     model.adaptive=False
     static=dense_forecast(model,history)
     model.adaptive=True
    for k,x in dict(forecast=pred.numpy(),adv=adv.numpy(),static=static.numpy(),persist=persist.numpy(),
                    history=his,truth=segment[:,6:].copy(),family=np.repeat(family,n),issue=np.repeat(i,n),trajectory=np.arange(lo,hi),
                    stride=np.ones(n,dtype=int),spatial_stride=np.repeat(2,n),speed=np.repeat(speed,n),length=np.repeat(L,n),
                    dt=np.repeat(model.dt,n),spacing=np.full((n,2),step)).items():
     data[k].append(x)
  out={k:np.concatenate(v,axis=0) for k,v in data.items()}
  out.update(mu=mu,scale=np.array(s),weight=model.spatial_weight.numpy().copy(),roi=roi)
  keys=set(zip(out['family'],out['trajectory'],out['issue']))
  assert len(keys)==len(out['forecast'])==n*12*2
  for k,x in out.items():
   if x.dtype.kind!='U':assert np.isfinite(x).all(),k
  primary=args.adaptive/'fresh/poseidon.npz'
  if group=='original' and primary.exists():
   with np.load(primary,allow_pickle=False) as old:
    orig=(old['stride']==1)&(old['spatial_stride']==2)
    sel=out['issue']==10
    for key in ('history','truth','adv','forecast','family','trajectory'):
     np.testing.assert_array_equal(old[key][orig],out[key][sel])
    print('Validated overlapping issue 10 against frozen 64 original windows.')
  path=args.work/(group+'.npz')
  tmp=args.work/(group+'.partial.npz')
  np.savez(tmp,**out)
  os.replace(tmp,path)
  manifest=dict(cohort=group,plan=digest,windows=len(keys),model_sha256=proof,numpy=np.__version__,torch=torch.__version__,arrays={k:dict(shape=list(v.shape),dtype=str(v.dtype),sha256=sha(v.tobytes())) for k,v in out.items()})
  (HERE/(group+'_manifest.json')).write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf8')
  print('Exported',path,path.stat().st_size,'bytes',len(keys),'windows',flush=True)
if __name__=='__main__':main()