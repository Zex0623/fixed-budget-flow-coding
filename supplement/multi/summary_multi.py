"""Trajectory-preserving paired summaries of real, decoded packets (no re-fitting)."""
from pathlib import Path
import csv, gzip, json
import numpy as np
root=Path(__file__).resolve().parent
plan=json.loads((root/'plan.json').read_text(encoding='utf8'))
metrics=('weighted','coding','total','disp','position')

def write(name,rows):
 with (root/name).open('w',newline='',encoding='utf8') as f:
  wr=csv.DictWriter(f,fieldnames=list(rows[0]))
  wr.writeheader();wr.writerows(rows)
def argmin(a):return 3-np.argmin(a[...,::-1],axis=-1)
def make_array(rows,base,chosen,family,b,lo,hi):
 # trajectory x issue x prefix x metric
 d=np.full((hi-lo,12,5,5),np.nan)
 m=np.zeros((hi-lo,12),int)
 arms=[base+str(i) for i in range(1,5)]+[chosen]
 for r in rows:
  if r['family']!=family or int(r['B'])!=b or r['arm'] not in arms:continue
  k=arms.index(r['arm'])
  i=int(r['trajectory'])-lo;j=int(r['issue'])-5
  assert not np.isfinite(d[i,j,k,0])
  d[i,j,k,:]=np.array([float(r[g]) for g in metrics])
  if k==4:m[i,j]=int(r['m'])
 assert np.isfinite(d).all() and (m>0).all()
 np.testing.assert_array_equal(d[np.arange(hi-lo)[:,None],np.arange(12)[None,:],m-1],d[:,:,4,:])
 return d,m-1
def ci(x):
 lo,hi=np.quantile(x,[.025,.975],axis=0)
 return lo,hi
def policies(d,prior_group,other,selected):
 n,t=selected.shape
 loss=d[:,:,:4,0]
 mu=loss.mean(1)
 # Reference policies are indexed from zero, add one at export.
 fixed=argmin(mu.mean(0))
 cross=argmin(other[:,:,:4,0].mean(axis=(0,1)))
 same=argmin(prior_group[:,:,:4,0].mean(axis=(0,1)))
 # Calibrated with the earlier study's single issue (t=10, offset 5) in the other family.
 lookup=argmin(other[:,5,:4,0].mean(0))
 same_lookup=argmin(prior_group[:,5,:4,0].mean(0))
 loo=argmin(mu.sum(0,keepdims=True)-mu)
 hindsight=argmin(mu)
 first=np.full((n,1),3,dtype=int)
 previous=np.hstack((first,selected[:,:-1]))
 running=np.hstack((first,argmin(np.cumsum(loss,axis=1)[:,:-1])))
 # Exploratory calibration of a schedule at the same issue across all other trajectories.
 loo_schedule=argmin(loss.sum(0,keepdims=True)-loss)
 ref={'fixed_'+str(i):i-1 for i in range(1,5)}
 ref.update(best_family=fixed,other_family=cross,other_issue10=lookup,original_family=same,
            original_issue10=same_lookup,leave_out=loo[:,None],per_trajectory=hindsight[:,None],
            previous=previous,past_best=running,leave_out_schedule=loo_schedule)
 return {k:np.broadcast_to(x,(n,t)) for k,x in ref.items()}
def analyse():
 data={}
 for group,(lo,hi) in plan['cohorts'].items():
  with gzip.open(root/(group+'_packets.csv.gz'),'rt',encoding='utf8') as f:
   rows=list(csv.DictReader(f))
  assert len(rows)==2*(hi-lo)*12*3*10
  for family in plan['sources']:
   for b in plan['budgets']:
    for base,chosen in [('m','adaptive'),('e','enum')]:
     data[group,family,b,chosen]=make_array(rows,base,chosen,family,b,lo,hi)
 summary=[];details=[];switches=[];optim=[];trajectory=[]
 for (group,family,b,arm),(d,m) in data.items():
  label=dict(cohort=group,family=family,B=b,arm=arm)
  n,t=m.shape
  oth='NS-SVS' if family=='NS-BB' else 'NS-BB'
  refs=policies(d,data['original',family,b,arm][0],data['original',oth,b,arm][0],m)
  W=np.random.default_rng(20261213).multinomial(n,np.full(n,1/n),size=10000).astype(float)/n
  changes=(np.diff(m,axis=1)!=0).sum(1)
  rate=100*changes/(t-1)
  rate_ci=ci(W@rate)
  mode_counts=np.bincount(m.ravel(),minlength=4)
  switches.append(dict(label,trajectories=n,windows=n*t,transitions=n*(t-1),switch_count=changes.sum(),
                trajectories_switching=(changes>0).sum(),switch_pct=rate.mean(),lo=rate_ci[0],hi=rate_ci[1],
                m1=mode_counts[0],m2=mode_counts[1],m3=mode_counts[2],m4=mode_counts[3]))
  start=plan['cohorts'][group][0]
  for ix,seq in enumerate(m):
   trajectory.append(dict(label,trajectory=start+ix,switches=changes[ix],
                          selected_m_by_issue_5_to_16='-'.join(str(x+1) for x in seq)))
  full=d[:,:,4]
  # Retrospective fixed-prefix benchmark re-selected within each bootstrap draw.
  draw_loss=W@d[:,:,:4,0].mean(1)
  general=argmin(draw_loss)
  gain=100*(1-np.sqrt((W@full[:,:,0].mean(1))/draw_loss.min(1)))
  q=ci(gain)
  optim.append(dict(label,reselect_lo=q[0],reselect_hi=q[1],**{'draw_m'+str(i+1):int((general==i).sum()) for i in range(4)}))
  for key,policy in refs.items():
   # Do not present the same-family calibration trained on the original group as held out there.
   if key in ('original_family','original_issue10') and group=='original':continue
   ref=d[np.arange(n)[:,None],np.arange(t)[None,:],policy]
   for first in ([0,1] if key in ('previous','past_best') else [0]):
    x=full[:,first:].mean(1)
    y=ref[:,first:].mean(1)
    a=np.sqrt(x.mean(0));z=np.sqrt(y.mean(0));delta=a-z;pct=100*(1-a/z)
    draw=np.sqrt(W@x);baseline=np.sqrt(W@y)
    lo,hi=ci(draw-baseline)
    pl,ph=ci(100*(1-draw/baseline))
    same=(policy[:,first:]==m[:,first:])
    unique=np.unique(policy[:,first:])
    fixed=int(unique[0]+1) if len(unique)==1 else ''
    desc=dict(label,policy=key,first_issue=first+5,windows=n*(t-first),trajectories=n,
             fixed_m=fixed,same_windows=same.sum(),same_pct=100*same.mean())
    summary.append(dict(desc,adaptive_weighted=a[0],reference_weighted=z[0],gain_pct=pct[0],
                        gain_lo=pl[0],gain_hi=ph[0],adaptive_total=a[2],reference_total=z[2],
                        adaptive_disp=a[3],reference_disp=z[3],adaptive_position=a[4],reference_position=z[4]))
    for j,metric in enumerate(metrics):
     details.append(dict(label,policy=key,first_issue=first+5,metric=metric,adaptive_rmse=a[j],reference_rmse=z[j],
                    rmse_delta=delta[j],delta_lo=lo[j],delta_hi=hi[j],reduction_pct=pct[j],
                    reduction_lo=pl[j],reduction_hi=ph[j],trajectories_lower=(x[:,j]<y[:,j]).sum()))
 write('comparisons.csv',summary);write('intervals.csv',details)
 write('switches.csv',switches);write('selection_by_trajectory.csv',trajectory);write('reselected.csv',optim)
if __name__=='__main__':analyse()