"""Read only the requested trajectories. Run before make_multi.py."""
from pathlib import Path
import hashlib,json,sys,concurrent.futures as cf,argparse
import h5py,numpy as np
HERE=Path(__file__).resolve().parent
planfile=HERE/'plan.json'
PLAN=json.loads(planfile.read_text('utf8'))
def sha(arr):return hashlib.sha256(arr).hexdigest()
digest=sha(planfile.read_text('utf8').encode())
assert digest=='77db1ddcdbe2375ea1ea9d92aa6a5e1c2bbb7cb8044c09e8de6c348a0fc24589'
def arguments():
 ap=argparse.ArgumentParser()
 ap.add_argument('--adaptive',type=Path,default=HERE.parent,help='original v1.1.0 adaptive directory')
 ap.add_argument('--work',type=Path,default=HERE.parent/'multi_work')
 ap.add_argument('--cohort',choices=['original','additional','both'],default='both')
 a=ap.parse_args()
 a.adaptive=a.adaptive.resolve();a.work=a.work.resolve()
 a.work.mkdir(exist_ok=True,parents=True)
 sys.path[:0]=[str(a.adaptive/'fresh'),str(a.adaptive/'codec')]
 return a
def main():
 a=arguments()
 import fetch_poseidon as base
 assert base.P['source']==PLAN['pins']
 base.ROOT=a.work
 sources=[base.Ranges(src) for src in PLAN['pins']]
 for cohort,(lo,hi) in PLAN['cohorts'].items():
  if a.cohort not in (cohort,'both'):continue
  with cf.ThreadPoolExecutor(max_workers=7) as pool:
   tasks=[]
   for item in sources:
    step=8*1024**2
    if cohort=='original':blocks=[(0,32768),(4553179136,4553244672),(4721344512,4721410048)]
    else:blocks=[(0,32768),(4553179136,4553244672)]
    blocks +=[(item.size-(k+1)*step,item.size-k*step) for k in (range(16) if cohort=='original' else range(15,24))]
    for x,y in blocks:tasks.append(pool.submit(item.block,x,y))
   for t in tasks:
    try:t.result()
    except IOError as e:print('Retrying incomplete range',e)
  for item in sources:
   step=8*1024**2
   starts={aa for aa,bb,path in item.ranges}
   for k in (range(16) if cohort=='original' else range(15,24)):
    x=item.size-(k+1)*step
    if x not in starts:item.block(x,x+step)
   with h5py.File(item,'r') as f:
    src=f['velocity']
    assert src.shape==(1177,21,3,128,128) and src.dtype==np.float32
    block=src[lo:hi,:,:2].transpose(0,1,2,4,3).copy()
    assert np.isfinite(block).all()
   raw_hash=sha(block.tobytes())
   if cohort=='original':
    meta=json.loads((a.adaptive/'fresh'/(item.name+'_source.json')).read_text('utf8'))
    assert raw_hash==meta['raw_sha256']
   crop=block[:,:,:,40:88:2,32:96:2].copy()
   assert crop.shape==(hi-lo,21,2,24,32)
   label=cohort+'_'+item.name
   meta=dict(protocol_sha256=digest,source_url=item.url,family=item.name,rows=[lo,hi],raw_sha256=raw_hash,crop_sha256=sha(crop.tobytes()))
   info=HERE/(label+'_source.json')
   if info.exists():assert json.loads(info.read_text('utf8'))==meta
   else:info.write_text(json.dumps(meta,indent=2)+'\n',encoding='utf8')
   np.save(a.work/(label+'.npy'),crop,allow_pickle=False)
   print('SUCCESS',label,crop.shape,raw_hash,flush=True)
if __name__=='__main__':main()