"""Paired analysis of all fixed byte experiments. Python >=3.11, pandas >=2, numpy."""
from pathlib import Path
import numpy as np, pandas as pd
p=Path(__file__).resolve().parent/'results'
d=pd.concat([pd.read_csv(p/(file+suffix+'.csv.gz'),dtype={'stratum':str,'cluster':str}) for file in ('original','external','new') for suffix in ('','_rank')],ignore_index=True)
assert not d.duplicated(['flow','window','predictor','budget','arm']).any()
assert d.budget.gt(0).sum()==104238, d.budget.gt(0).sum()
assert not d[['weighted','coding','total','roi']].isna().any().any()
assert d[d.flow.isin(['NS-BB','NS-SVS','cylinder','airfoil','shear','piv_cylinder_same_acquisition'])][['position','disp']].notna().all().all()
metrics=['weighted','coding','total','disp','position','roi','lead1','lead4']
d['pair']=d.predictor+'_'+d.arm
rows=[];effects=[];cut=[];selections=[];decomp=[]
def sk(v):return int(v) if v.isnumeric() else v
def report(a,b,flow,B,ref,pairs,W,c,idx):
 x,y=pairs[a],pairs[b]
 roots=np.sqrt(np.mean(x,0));rootb=np.sqrt(np.mean(y,0));D=roots-rootb
 diffs=W@(idx@(x-y));tot=W@(idx@y)
 ok=(rootb>0)
 rs=np.sqrt((diffs+tot)/c[:,None]);rb=np.sqrt(tot/c[:,None]);delta=rs-rb
 for j in np.flatnonzero(ok):
  lo,hi=np.quantile(delta[:,j],[.025,.975])
  rel=(rs[:,j]/rb[:,j]-1)*100
  l,h=np.quantile(rel,[.025,.975])
  effects.append([flow,B,a,b,metrics[j],len(x),idx.shape[0],D[j],lo,hi,100*D[j]/rootb[j],l,h,int((idx@(x-y)[:,j]<0).sum())])
for flow,main in d.groupby('flow'):
 seed=20261213 if flow.startswith('NS-') else 20261128
 base=main[main.pair=='full_raw'].sort_values('window')
 n=len(base)
 keys=sorted(set(zip(base.stratum,base.cluster)),key=lambda k:(k[0],sk(k[1])))
 idx=np.array([[st==a and cl==b for st,cl in zip(base.stratum,base.cluster)] for a,b in keys],dtype=float)
 rng=np.random.default_rng(seed)
 draws=[]
 for level in sorted(set(base.stratum)):
  nc=sum(x[0]==level for x in keys)
  draws.append(rng.multinomial(nc,np.full(nc,1/nc),size=10000))
 W=np.concatenate(draws,axis=1).astype('f8');c=W@idx.sum(1)
 assert (c>0).all() and (idx.sum(0)==1).all()
 for B,frame in main.groupby('budget'):
  pairs={};meta={}
  for name,g in frame.groupby('pair'):
   g=g.sort_values('window')
   assert len(g)==n and np.array_equal(g.window,base.window)
   pairs[name]=g[metrics].values
   meta[name]=g
   if name in ('full_adaptive','full_subset','full_enum'):
    selections.append([flow,B,name,n,*[(g.m==m).sum() for m in range(1,5)],*[(g['mask']==m).sum() for m in range(1,16,2)]])
  if B!=0:
   for cid,m,j in [('rule16','full_mean16','full_joint16'),('rulecompact','full_m1','full_m4')]:
    score=meta[m].score.values;assert np.isfinite(score).all()
    pos=(pairs[m][:,1]>=1.05**2*pairs[j][:,1]);sel=score>=.515
    pairs[cid]=np.where(sel[:,None],pairs[j],pairs[m])
    for stride in (['all',1,2,4] if flow.startswith('NS-') else ['all']):
     choose=np.ones(n,bool) if stride=='all' else base.crop.values==stride
     a=pos[choose];b=sel[choose]
     cut.append([flow,B,cid,stride,len(a),a.sum(),(a&b).sum(),(~a).sum(),(~a&~b).sum(),b.sum()])
   for pred in ['full','adv','static']:
    if pred+'_joint16' not in pairs: continue
    M=pairs[pred+'_mean16'];J=pairs[pred+'_joint16'];pos=M[:,1]>=1.05**2*J[:,1]
    G=(M[:,1]-J[:,1]).mean();T=(J[:,2]-M[:,2]).mean()
    decomp.append([flow,B,pred,n,pos.sum(),(J[pos,2]>M[pos,2]).sum(),((J[pos,3]>M[pos,3]).sum() if np.isfinite(M[:,3]).all() else None),G,T,T+G,(T+G)/G if G!=0 else None])
   combos=[('full_adaptive','full_m4'),('full_subset','full_adaptive'),('full_m4','full_joint16'),('full_adaptive','full_joint16'),('full_enum','full_e4'),('full_enum','full_adaptive'),('full_enum','full_joint16'),('full_e4','full_m4'),('full_joint16','full_mean16'),('full_m4','full_m1'),('rule16','full_joint16'),('rulecompact','full_m4')]
   if B==288:
    combos.extend([(i+'_joint16',i+'_mean16') for i in ['static','adv','mix']]+[(i+'_'+m,'full_'+m) for i in ['static','adv','persist','mix'] for m in ['joint16','adaptive']])
    combos+= [('full_joint16','full_raw'),('full_adaptive','full_raw')]
    pairs['full_raw']=base[metrics].values
   for pre,arm in [('m','adaptive'),('e','enum')]:
    cmp=min(range(1,5),key=lambda i:np.mean(pairs['full_'+pre+str(i)][:,0]))
    if cmp!=4:combos.append(('full_'+arm,'full_'+pre+str(cmp)))
   for aa,bb in combos:
    if aa in pairs and bb in pairs:report(aa,bb,flow,B,base,pairs,W,c,idx)
  for k,g in pairs.items():
   if B and k=='full_raw':continue
   rows.append([flow,B,k,n,len(keys),*np.sqrt(np.mean(g,axis=0))])
for label,records,names in [('summary',rows,['flow','B','arm','n','clusters']+metrics),('effects',effects,'flow B arm ref metric n clusters difference lo hi percent pct_lo pct_hi clusters_lower'.split()),('diagnostic',cut,'flow B arm spatial_stride n positive TP negative TN use_joint'.split()),('decomposition',decomp,'flow B predictor n positive total_worse disp_worse gain change cross_increment cross_ratio'.split()),('selected',selections,'flow B arm n m1 m2 m3 m4 mask1 mask3 mask5 mask7 mask9 mask11 mask13 mask15'.split())]:
 pd.DataFrame(records,columns=names).to_csv(p/(label+'.csv'),index=False,float_format='%.11g')
print('rows',len(d),'packets',d.budget.gt(0).sum(),'summaries',len(rows),'contrasts',len(effects))
