"""Read pinned NetCDF byte ranges. Only local metadata and tail chunks needed for this protocol."""
from pathlib import Path
import os, io, json, hashlib, sys, urllib.request as ur, time, concurrent.futures as cf, threading, collections
import numpy as np,h5py
ROOT=Path(__file__).resolve().parent
PLAN=ROOT/'protocol.json'
def freeze_hash():return hashlib.sha256(PLAN.read_text(encoding='utf8').replace('\n','\r\n').encode('utf8')).hexdigest()
assert freeze_hash()=='e49ec384f4159a03bece18b6de56dc5d91ccb3eef9e58e06dee6019bd77b9043'
P=json.loads(PLAN.read_text(encoding='utf8'))
def sha(data):return hashlib.sha256(data).hexdigest()
class Ranges(io.RawIOBase):
 def __init__(self,src):
  self.src=src;self.name=src['repo'].split('/')[1];self.size=src['file']['size'];self.pos=0
  self.url='https://huggingface.co/datasets/{repo}/resolve/{revision}/velocity_9.nc'.format(**src)
  self.dir=ROOT/'cache'/self.name;self.dir.mkdir(exist_ok=True,parents=True)
  self.ranges=[];self.reads=[]
 def seek(self,pos,whence=0):
  self.pos=(self.pos if whence==1 else self.size if whence==2 else 0)+pos
  return self.pos
 def tell(self):return self.pos
 def block(self,lo,stop):
  stop=min(stop,self.size)
  path=self.dir/f'{lo}-{stop}.bin'
  need=stop-lo
  if not(path.is_file() and path.stat().st_size==need):
   for attempt in range(16):
    try:
     rq=ur.Request(self.url,headers={"Range":f"bytes={lo}-{stop-1}","Accept-Encoding":"identity"})
     with ur.urlopen(rq,timeout=50) as r:
      assert r.status==206 and r.headers.get("Content-Range","").lower()==f"bytes {lo}-{stop-1}/{self.size}",str(r.headers)
      d=r.read(need+1);assert len(d)==need
      p=path.with_suffix('.part')
      p.write_bytes(d); os.replace(p,path)
      print(self.name,lo,stop,round(need/1e6,3),"MB",flush=True)
     break
    except Exception as e:
     print(self.name,'retry',lo,attempt,repr(e)[:140],flush=True);time.sleep(1+min(attempt,3))
   else:raise IOError(f'Cannot fetch {path}')
  self.ranges.append((lo,stop,path))
 def readinto(self,b):
  n=min(len(b),self.size-self.pos)
  if n<=0:return 0
  i=0
  while i<n:
   for lo,stop,path in self.ranges:
    if lo<=self.pos<stop:break
   else:
    # Internal nodes of the chunk-index tree may live well ahead of the requested data.
    lo=(self.pos//65536)*65536;self.block(lo,lo+65536)
    lo,stop,path=self.ranges[-1]
   part=min(n-i,stop-self.pos)
   with path.open('rb') as f:
    f.seek(self.pos-lo);got=f.read(part)
   assert len(got)==part
   b[i:i+part]=got;self.pos+=part;i+=part
  return i
 def prefetch(self):
  # Uncompressed HDF5 (1,1,3,128,128) chunks in the last 32 records plus a metadata margin.
  blocks=[(0,32768)]
  step=8*1024**2
  for i in range(16):blocks.append((self.size-(i+1)*step,self.size-i*step))
  with cf.ThreadPoolExecutor(max_workers=5) as pool:
   jobs=[pool.submit(self.block,a,b) for a,b in blocks]
   for j in jobs:j.result()
 def extract(self):
  self.prefetch()
  with h5py.File(self,'r') as ds:
   e=ds['velocity']
   assert e.shape==(1177,21,3,128,128) and e.chunks==(1,1,3,128,128) and e.dtype==np.float32
   n=P['trajectories_per_family']
   data=e[-n:,:,:2].transpose(0,1,2,4,3).copy()
   assert np.isfinite(data).all()
   name=self.name
   assert len({sha(x.tobytes()) for x in data})==n
  info=dict(family=name,shape_trajectory_t_uv_y_x=list(data.shape),raw_sha256=sha(data.tobytes()),source=self.src,url=self.url,protocol_sha256=freeze_hash(),ranges=[dict(start=a,end_exclusive=b,sha256=sha(p.read_bytes())) for a,b,p in sorted(self.ranges)])
  manifest=ROOT/f'{name}_source.json'
  if manifest.is_file():
   original=json.loads(manifest.read_text(encoding='utf8'))
   if original['raw_sha256']!=info['raw_sha256'] or original['source']!=self.src:
    raise ValueError(f'Frozen data or metadata mismatch for {name}.')
  else:
   (ROOT/f'{name}_source.json').write_text(json.dumps(info,indent=2)+'\n',encoding='utf8')
  np.save(ROOT/'cache'/(self.name+'.npy'),data,allow_pickle=False)
  print(name, data.shape, info['raw_sha256'],flush=True)
if __name__=='__main__':
 for src in P['source']:
  if len(sys.argv)<2 or src['repo'].split('/')[1] in sys.argv[1:]:Ranges(src).extract()