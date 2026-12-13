"""Causal PIV transfer without re-fitting. Read the two pinned shards using fetch_poseidon.py first."""
from pathlib import Path
from zipfile import ZipFile
from collections import defaultdict
import argparse,hashlib,sys,json
from fetch_poseidon import P,ROOT,sha,PLAN,freeze_hash
def release_dir():
 ap=argparse.ArgumentParser()
 ap.add_argument('--release',type=Path,default=ROOT.parents[1],help='v1.0.2 archive or extracted root directory')
 src=ap.parse_args().release.resolve()
 if src.is_file():
  # Unpack only the model, libraries and evaluation scripts under this study directory.
  dest=ROOT/'cache/release'
  dest.mkdir(exist_ok=True,parents=True)
  with ZipFile(src) as z:
   for name in z.namelist():
    if name.startswith(('windlab/','scripts/','study/20261123/model_piv/')) and not name.endswith('/'):
     assert (dest/name).resolve().is_relative_to(dest)
     z.extract(name,dest)
  src=dest
 sys.path[:0]=[str(src),str(src/'scripts')]
 return src
def main():
 src=release_dir()
 from windlab import runtime
 from windlab.engine import seed_everything
 from run_codec_control import read_frozen,dense_forecast
 import numpy as np,torch
 seed_everything(11,threads=2)
 model,_,norm,roi,proof=read_frozen(src/'study/20261123/model_piv')
 assert proof=='44bde9db32adb2bb4c97744bad925494f28ff5959216cc6cac0e569937fbc184'
 mu=np.array(norm['mean'],dtype='f8')
 s=float(norm['scale'])
 step=float(np.mean(model.spacing))
 speed=0.05
 count=P['trajectories_per_family']
 rows=defaultdict(list)
 for dataset in P['source']:
  name=dataset['repo'].split('/')[1]
  info=json.loads((ROOT/(name+'_source.json')).read_text('utf8'))
  arr=np.load(ROOT/'cache'/(name+'.npy'),allow_pickle=False)
  assert tuple(arr.shape)==(count,21,2,128,128)
  assert info['protocol_sha256']==freeze_hash() and info['raw_sha256']==sha(arr.tobytes())
  for factor in (1,2,4):
   L=step/(P['reference_dx']*factor)
   model.spacing=(step,step)
   for stride in P['frames']['temporal_stride']:
    dt=P['frames']['native_dt']*stride*L/speed
    model.dt=dt
    t=P['frames']['issue_index']+np.arange(-5,5)*stride
    samples=arr[:,t,:,64-12*factor:64+12*factor:factor,64-16*factor:64+16*factor:factor].astype('f8')*speed
    assert samples.shape==(count,10,2,24,32) and np.isfinite(samples).all()
    with torch.inference_mode():
     his=samples[:,:6].copy()
     history=torch.from_numpy(((his-mu.reshape(2,1,1))/s).astype('f4'))
     pred=dense_forecast(model,history)
     estimated=model._horizontal_speed(history)
     advection=model._shift(history[:,-1],estimated,torch.arange(1,5,dtype=torch.float32)*dt)
     persistence=history[:,-1:].expand(-1,4,-1,-1,-1)
     assert model.adaptive
     model.adaptive=False
     static=dense_forecast(model,history)
     model.adaptive=True
     for k,val in {'forecast':pred.numpy(),'adv':advection.numpy(),'persist':persistence.numpy(),'static':static.numpy(),'history':his,'truth':samples[:,6:].copy(),'family':np.repeat(name,count),'trajectory':np.arange(1177-count,1177),'stride':np.repeat(stride,count),'spatial_stride':np.repeat(factor,count),'speed':np.repeat(speed,count),'length':np.repeat(L,count),'dt':np.repeat(dt,count),'spacing':np.full((count,2),step)}.items():
      rows[k].append(val)
 out={k:np.concatenate(v,axis=0) for k,v in rows.items()}
 out.update(mu=mu,scale=np.array(s),weight=model.spatial_weight.numpy().copy(),roi=roi)
 for k,v in out.items():
  if v.dtype.kind!='U':assert np.isfinite(v).all(),k
  print(k,v.shape,v.dtype)
 assert out['forecast'].shape==(P['output_count'],4,2,24,32)
 ix=list(zip(out['family'],out['trajectory'],out['stride'],out['spatial_stride']))
 assert len(set(ix))==len(ix)==384
 assert len({sha(x.tobytes()) for x in out['truth']})==384
 # Reject an accidental axis or scale mismatch.
 np.testing.assert_allclose(out['persist'][:,0].astype('f8')*s+mu.reshape(2,1,1),out['history'][:,-1],atol=1e-7)
 dst=ROOT/'poseidon.npz'
 np.savez(dst,**out)
 manifest=dict(protocol_sha256=freeze_hash(),checkpoint_sha256=proof,windows=len(ix),training_grid_step_m=step,input_cropped_sha256={x:json.loads((ROOT/(x+'_source.json')).read_text('utf8'))['raw_sha256'] for x in ('NS-SVS','NS-BB')},numpy_version=np.__version__,torch_version=torch.__version__,arrays={k:dict(shape=list(v.shape),dtype=str(v.dtype),sha256=sha(v.tobytes())) for k,v in out.items()})
 (ROOT/'poseidon_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf8')
if __name__=='__main__':main()