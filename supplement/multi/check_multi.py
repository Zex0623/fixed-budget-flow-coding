"""Cross-check repeated-origin coding against overlapping release windows and recompute paired point estimates."""
import csv,gzip,hashlib,json
import numpy as np
from fetch_multi import arguments,HERE,PLAN,digest,sha

def read(path):
 with (gzip.open(path,'rt',encoding='utf8') if path.suffix=='.gz' else path.open(encoding='utf8')) as f:return list(csv.DictReader(f))
a=arguments()
signatures=[];n=0
for c in PLAN['cohorts']:
 for family in PLAN['sources']:
  label=c+'_'+family
  x=np.load(a.work/(label+'.npy'),allow_pickle=False)
  metadata=json.loads((HERE/(label+'_source.json')).read_text('utf8'))
  assert sha(x.tobytes())==metadata['crop_sha256'] and metadata['protocol_sha256']==digest
  signatures.extend([sha(item.tobytes()) for item in x])
 rows=read(HERE/(c+'_packets.csv.gz'));n+=len(rows)
 assert len(set((r['family'],r['trajectory'],r['issue'],r['B'],r['arm']) for r in rows))==len(rows)
 if c=='original':overlap=[r for r in rows if r['issue']=='10']
 for family in PLAN['sources']:
  for b in PLAN['budgets']:
   switches=read(HERE/'switches.csv')
   for arm in ('adaptive','enum'):
    row=next(r for r in switches if r['cohort']==c and r['family']==family and r['arm']==arm and int(r['B'])==b)
    bykey={(int(r['trajectory']),int(r['issue'])):int(r['m']) for r in rows if r['family']==family and r['arm']==arm and int(r['B'])==b}
    changes=sum(v!=bykey[k,t-1] for (k,t),v in bykey.items() if t>5)
    assert changes==int(row['switch_count'])
assert len(signatures)==len(set(signatures))==96
assert n==34560
previous={}
for tag in ('new','new_rank'):
 for r in read(a.adaptive/'results'/(tag+'.csv.gz')):
  if r['predictor']=='full' and r['stride']=='1' and r['crop']=='2' and r['arm'] in ['m1','m2','m3','m4','adaptive','e1','e2','e3','e4','enum']:
   previous[(r['flow'],r['cluster'],r['arm'],r['budget'])]=r
assert len(overlap)==len(previous)==1920
keys=['weighted','coding','total','disp','position']
v=np.array([[[float(row[k]) for k in keys] for row in [r,previous[r['family'],r['trajectory'],r['arm'],r['B']]]] for r in overlap])
np.testing.assert_allclose(v[:,0],v[:,1],rtol=6e-5,atol=5e-8)
result=dict(trajectories=len(signatures),packets=n,issue10_matched_packets=len(v),
            max_absolute_MSE_difference=dict(zip(keys,np.max(np.abs(v[:,0]-v[:,1]),axis=0).tolist())))
print(result)
(HERE/'checks.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')