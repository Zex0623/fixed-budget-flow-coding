"""Evaluate frozen controls under the original v1.0.2 packet format, all budgets."""
import numpy as np,csv, json,sys
from export_poseidon import release_dir,ROOT,P,sha
def centroid(u,roi,spacing):
 dy,dx=spacing
 dvdx=(u[:,1,1:-1,2:]-u[:,1,1:-1,:-2])/(2*dx)
 dudy=(u[:,0,2:,1:-1]-u[:,0,:-2,1:-1])/(2*dy)
 inner=roi[1:-1,1:-1]; y,x=np.nonzero(inner)
 mass=(dvdx-dudy)[:,inner]**2
 if np.any(mass.sum(axis=1)<=0):return np.full((4,2),np.nan)
 return (mass@np.column_stack(((x+1)*dx,(y+1)*dy)))/mass.sum(axis=1,keepdims=True)
def export(name,rows):
 with (ROOT/name).open('w',encoding='utf8',newline='') as f:
  wr=csv.DictWriter(f,fieldnames=rows[0].keys());wr.writeheader();wr.writerows(rows)
def main():
 src=release_dir()
 from run_temporal_controls import MeanDct
 from windlab.codec_control import TransformCodec
 with np.load(ROOT/'poseidon.npz',allow_pickle=False) as arc:z=dict(arc)
 manifest=json.loads((ROOT/'poseidon_manifest.json').read_text('utf8'))
 assert all(sha(a.tobytes())==manifest['arrays'][n]['sha256'] for n,a in z.items())
 mu=z['mu'].reshape(2,1,1);sigma=float(z['scale'])
 N=len(z['forecast']);shape=z['forecast'].shape[1:]
 root=z['weight']; W=root.astype(float)**2
 M=MeanDct(shape,root);J=TransformCodec('joint_roi_dct',shape,root,'dct',True)
 rr=[];records=[];classes=[]
 for i in range(N):
  row={k:z[k][i].item() for k in ['family','trajectory','stride','spatial_stride']}
  v=1000/z['speed'][i];L=1000/z['length'][i]
  Y=z['truth'][i]
  y=centroid(Y,z['roi'],z['spacing'][i]); valid=np.isfinite(y).all()
  methods=[]
  for pred in ['persist','adv','static','forecast']:
   field=z[pred][i];F=field.astype(float)*sigma+mu
   temporal=np.mean(W*(F-F.mean(axis=0))**2)
   for b in [0,*P['budgets']]:
    results={}
    for method,codec in ([('raw',None)] if not b else [('mean16',M),('joint16',J)]):
     if codec:
      msg=codec.encode(field,b);assert len(msg)==b
      output=codec.decode(msg).astype(float)*sigma+mu
     else:output=F
     coords=centroid(output,z['roi'],z['spacing'][i]);valid=valid and np.isfinite(coords).all()
     w_mse=np.mean(W*(output-F)**2)*v**2/W.mean()
     coding=np.mean((output-F)**2)*v**2
     vel=np.mean((output-Y)**2)*v**2
     disp=np.sum(((coords[-1]-coords[0])-(y[-1]-y[0]))**2)*L**2
     pos=np.mean(np.sum((coords-y)**2,axis=-1))*L**2
     r=dict(row,row=i,predictor=pred,budget=b,method=method,weighted_coding_mse=w_mse,coding_mse=coding,velocity_mse=vel,disp_mse=disp,position_mse=pos)
     results[method]=r;methods.append(r)
    if b and pred=='forecast':
     m=results['mean16'];j=results['joint16']
     score=temporal*v**2/(m['weighted_coding_mse']*W.mean()) if m['weighted_coding_mse'] else 0.
     assert -1e-10<=score<=1+1e-9
     positive=bool(m['coding_mse']>=1.05**2*j['coding_mse'])
     classes.append(dict(row,row=i,budget=b,score=score,select_joint=bool(score>=0.515),requires_joint=positive))
  if not valid:
   for r in methods:r.update(disp_mse=None,position_mse=None)
  rr.extend(methods)
 export('baseline_windows.csv',rr);export('baseline_diagnostic.csv',classes)
 keys=['weighted_coding','coding','velocity','disp','position']
 for fam in ['NS-BB','NS-SVS']:
  for pred in ['persist','adv','static','forecast']:
   for b in [0,*P['budgets']]:
    for name in (['raw'] if not b else ['mean16','joint16']):
     rows=[r for r in rr if r['family']==fam and r['predictor']==pred and r['budget']==b and r['method']==name]
     assert len(rows)==192
     summary=dict(family=fam,predictor=pred,budget=b,method=name,n=len(rows),n_motion=sum(r['disp_mse'] is not None for r in rows))
     for k in keys:summary[k+'_rmse']=np.sqrt(np.mean([r[k+'_mse'] for r in rows if r[k+'_mse'] is not None]))
     records.append(summary)
     if b==288 and (name=='joint16' or pred=='forecast'):print(fam,pred,name,[round(summary[k+'_rmse'],5) for k in keys],summary['n_motion'])
  for b in P['budgets']:
   sub=[r for r in classes if r['family']==fam and r['budget']==b]
   print(fam,b,'tp fp fn tn',*[sum((r['select_joint'],r['requires_joint'])==(sel,lab) for r in sub) for sel,lab in [(1,1),(1,0),(0,1),(0,0)]])
 export('baseline_summary.csv',records)
 paired_summary(rr,classes)
def paired_summary(rr,classes):
 diag=[]; contrasts=[]
 for family in ('NS-BB','NS-SVS'):
  counts=np.random.default_rng(P['bootstrap_seed']).multinomial(32,[1/32]*32,size=10000).astype('f8')
  for b in P['budgets']:
   cf=[r for r in classes if r['family']==family and r['budget']==b]
   for spatial in [0,1,2,4]:
    sel=[r for r in cf if not spatial or r['spatial_stride']==spatial]
    cells=np.array([[sum((r['select_joint'],r['requires_joint'])==(s,l) for r in sel if r['trajectory']==i) for s,l in [(1,1),(1,0),(0,1),(0,0)]] for i in range(1145,1177)])
    tp,fp,fn,tn=map(int,cells.sum(0))
    mixed=np.sum((cells[:,0]+cells[:,2]>0)&(cells[:,1]+cells[:,3]>0))
    r=dict(family=family,budget=b,spatial_stride=spatial or 'all',n=len(sel),mixed_trajectories=int(mixed),tp=tp,fp=fp,fn=fn,tn=tn)
    samples=counts@cells
    for m,t,f in [('sensitivity',0,2),('specificity',3,1)]:
     tot=cells[:,t].sum()+cells[:,f].sum()
     vals=samples[:,t]+samples[:,f]
     r[m]=cells[:,t].sum()/tot if tot else None
     r[m+'_lo'],r[m+'_hi']=np.quantile(samples[vals>0,t]/vals[vals>0],[.025,.975]) if tot else (None,None)
    diag.append(r)
   arrays={}
   for pred in ('persist','adv','static','forecast'):
    for mode in ('mean16','joint16'):
     key=pred+'_'+mode
     subset=[r for r in rr if r['family']==family and r['budget']==b and r['predictor']==pred and r['method']==mode]
     fields=['weighted_coding','coding','velocity','disp','position']
     arrays[key]=np.array([[np.mean([r[k+'_mse'] for r in subset if r['trajectory']==idx]) for k in fields] for idx in range(1145,1177)])
   for x,y in [(p+'_joint16','forecast_joint16') for p in ('persist','adv','static')]+[(p+'_joint16',p+'_mean16') for p in ('adv','static','forecast')]:
    point=np.sqrt(arrays[x].mean(0))-np.sqrt(arrays[y].mean(0))
    boot=np.sqrt(counts@arrays[x]/32)-np.sqrt(counts@arrays[y]/32)
    lo,hi=np.quantile(boot,[.025,.975],axis=0)
    for k,label in enumerate(fields):
     if y=='forecast_joint16' and k<=1:continue
     contrasts.append(dict(family=family,budget=b,A=x,B=y,metric=label,RMSE_A_minus_B=point[k],lo=lo[k],hi=hi[k],trajectories_A_lower=int(np.sum(arrays[x][:,k]<arrays[y][:,k]))))
 export('baseline_classes.csv',diag)
 export('baseline_intervals.csv',contrasts)

if __name__=='__main__':main()