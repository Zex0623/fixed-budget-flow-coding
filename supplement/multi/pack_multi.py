"""Build and decode all ten packets per forecast and budget."""
from fetch_multi import HERE,PLAN,digest,sha,arguments
import numpy as np,gzip,csv,json,os

def track(x,roi,dx):
 dy,dx=dx
 rot=(x[:,1,1:-1,2:]-x[:,1,1:-1,:-2])/(2*dx)-(x[:,0,2:,1:-1]-x[:,0,:-2,1:-1])/(2*dy)
 inner=roi[1:-1,1:-1];iy,ix=np.nonzero(inner)
 mass=rot[:,inner]**2
 if (mass.sum(axis=1)<=0).any():return None
 return (mass@np.column_stack(((ix+1)*dx,(iy+1)*dy)))/mass.sum(axis=1,keepdims=True)
def run(args,group):
 from enum_codec import EnumCodec
 with np.load(args.work/(group+'.npz'),allow_pickle=False) as f:x=dict(f)
 meta=json.loads((HERE/(group+'_manifest.json')).read_text('utf8'))
 assert meta['plan']==digest
 for key in x:assert sha(x[key].tobytes())==meta['arrays'][key]['sha256']
 mu=x['mu'].reshape(2,1,1);scale=x['scale'];root=x['weight'];roi=x['roi']
 W=root.astype('f8')**2;W/=W.mean()
 codec=EnumCodec(x['forecast'].shape[1:],root)
 modes=('m1','m2','m3','m4','adaptive','e1','e2','e3','e4','enum')
 path=HERE/(group+'_packets.csv.gz')
 tmp=args.work/(group+'.partial.csv.gz')
 npack=0;bank=[]
 with gzip.open(tmp,'wt',encoding='utf8',newline='',compresslevel=6) as f:
  wr=csv.writer(f)
  wr.writerow('family trajectory issue B arm m k weighted coding total disp position'.split())
  for i,field in enumerate(x['forecast']):
   y=x['truth'][i];spacing=x['spacing'][i];v=1000/x['speed'][i];L=1000/x['length'][i]
   F=field.astype(float)*scale+mu
   pred=codec.encode_all(field,budgets=tuple(PLAN['budgets']),modes=modes)
   labels=[x[k][i] for k in ('family','trajectory','issue')]
   assert len(pred)==30
   outputs=[]
   for (B,name),packet in pred.items():
    assert len(packet)==B
    info=codec.info(packet)
    dec=codec.decode(packet)
    outputs.append((B,name,info['m'],info['k'],dec))
    npack+=1
   z=np.stack([o[-1] for o in outputs]).astype('f8')*scale+mu
   estimated=track(np.concatenate((y,z.reshape(-1,*y.shape[1:])),axis=0),roi,spacing)
   if estimated is not None:
    delta=(estimated[4:].reshape(len(z),4,2)-estimated[:4])*L
    disp=np.sum((delta[:,-1]-delta[:,0])**2,axis=1)
    pos=np.mean(np.sum(delta**2,axis=2),axis=1)
   else:disp=pos=[None]*len(z)
   e=((z-F)*v)**2
   weighted=(W*e).reshape(len(z),-1).mean(1)
   coding=e.reshape(len(z),-1).mean(1)
   total=((z-y)*v).reshape(len(z),-1)**2
   total=total.mean(1)
   val={}
   for j,(B,name,m,k,_) in enumerate(outputs):
    wr.writerow([*labels,B,name,m,k,weighted[j],coding[j],total[j],disp[j],pos[j]])
    val[B,name]=weighted[j],m
   for b in PLAN['budgets']:
    for arm,pre in [('adaptive','m'),('enum','e')]:
     loss,sel=val[b,arm];all_m=[val[b,pre+str(t)][0] for t in (1,2,3,4)]
     np.testing.assert_allclose(loss,all_m[sel-1],rtol=1e-12)
     if loss>min(all_m)*(1+1e-5)+1e-10:raise RuntimeError((i,b,arm,all_m,loss))
   if i%128==127:print(group,i+1,npack,flush=True)
 os.replace(tmp,path)
 print(group,'checked',npack,'packets',flush=True)
if __name__=='__main__':
 args=arguments()
 for group in PLAN['cohorts']:
  if args.cohort in ('both',group):run(args,group)