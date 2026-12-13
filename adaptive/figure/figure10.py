"""Paired effect of retaining temporal variation at fixed 288-byte packets.
Run from the released figure/ directory with sibling results/ or specify --results PATH.
"""
from pathlib import Path
import os, argparse, csv, gzip
from collections import defaultdict
here=Path(__file__).resolve().parent
for key in ('TEMP','TMP','TMPDIR','XDG_CACHE_HOME','MPLCONFIGDIR'):
 os.environ.setdefault(key,str(here))
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
FLOW={'cylinder':('Cylinder wake',144,48),'airfoil':('Airfoil wake',870,214),'shear':('Shear flow',288,8),'NS-BB':('NS-BB',192,32),'NS-SVS':('NS-SVS',192,32)}
PRED={'adv':'Frozen advection','static':'Static calibration','full':'Neural correction'}
ARMS=('mean16','joint16')
METRICS=('total','disp')
def read(folder):
 rows={key:defaultdict(dict) for key in FLOW}
 for filename in ('external.csv.gz','new.csv.gz'):
  with gzip.open(folder/filename,'rt',encoding='utf-8-sig',newline='') as f:
   for r in csv.DictReader(f):
    if r['budget']!='288' or r['arm'] not in ARMS or r['predictor'] not in PRED:continue
    key=(r['stratum'],int(r['cluster']),int(r['window']))
    target=rows[r['flow']][key];kind=(r['predictor'],r['arm'])
    assert kind not in target
    target[kind]=[float(r[k]) for k in METRICS]
 return rows
def summarize(flow,pairs):
 # Pool squared errors over windows. Rows within each cluster stay together.
 assert len(pairs)==FLOW[flow][1]
 groups=defaultdict(lambda:defaultdict(list))
 for (stratum,cluster,_),pair in sorted(pairs.items()):
  groups[stratum][cluster].append(np.array([[pair[p,m] for m in ARMS] for p in PRED]))
 ncluster=sum(len(x) for x in groups.values())
 assert ncluster==FLOW[flow][2], (flow,ncluster)
 seed=20261213 if flow.startswith('NS-') else 20261128
 rng=np.random.default_rng(seed)
 sums=np.zeros((10001,len(PRED)*len(ARMS)*len(METRICS)+1))
 for stratum in sorted(groups):
  pool=groups[stratum]
  stats=np.array([np.r_[np.sum(pool[c],axis=0).ravel(),len(pool[c])] for c in sorted(pool)])
  n=len(pool)
  resample=rng.multinomial(n,np.full(n,1/n),size=10000)
  sums[0]+=stats.sum(0); sums[1:]+=resample@stats
 assert sums[0,-1]==len(pairs) and np.all(np.isfinite(sums)) and np.all(sums>0)
 rms=np.sqrt(sums[:,:-1]/sums[:,[-1]]).reshape(len(sums),len(PRED),len(ARMS),len(METRICS))
 pct=100*(rms[:,:,1,:]/rms[:,:,0,:]-1.0)
 lo,hi=np.quantile(pct[1:],[.025,.975],axis=0)
 out=[]
 for i,p in enumerate(PRED):
  for j,k in enumerate(METRICS):
   out.append(dict(flow=flow,predictor=p,metric=k,windows=len(pairs),clusters=ncluster,seed=seed,mean_rmse=rms[0,i,0,j],joint_rmse=rms[0,i,1,j],change_pct=pct[0,i,j],lo_pct=lo[i,j],hi_pct=hi[i,j]))
 return out
def prepare(folder):
 out=[r for key,pairs in read(folder).items() for r in summarize(key,pairs)]
 assert len(out)==30
 with (here/'Figure_10.csv').open('w',encoding='utf-8',newline='') as f:
  writer=csv.DictWriter(f,fieldnames=list(out[0]));writer.writeheader();writer.writerows(out)
 return out
def draw(data):
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 from matplotlib.lines import Line2D
 from matplotlib.ticker import FuncFormatter
 plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,
  'pdf.fonttype':42,'ps.fonttype':42,'axes.linewidth':.65,'axes.unicode_minus':True,
  'xtick.labelsize':8.6,'xtick.major.width':.65,'xtick.major.size':2.7,'xtick.major.pad':3.0,
  'figure.facecolor':'white','savefig.facecolor':'white'})
 colors={'adv':'#D55E00','static':'#008967','full':'#0072B2'}
 markers={'adv':'s','static':'^','full':'o'}
 lookup={(r['flow'],r['predictor'],r['metric']):r for r in data}
 fig=plt.figure(figsize=(7.4,5.03))
 panels=[(['cylinder','airfoil','shear'],.532,.393,
          [(-20,10,[-20,-15,-10,-5,0,5,10]),(-68,132,[-60,-30,0,30,60,90,120])]),
         (['NS-BB'],.336,.131,
          [(-1.85,.15,[-1.8,-1.5,-1.2,-.9,-.6,-.3,0]),(-20,2,[-20,-15,-10,-5,0])]),
         (['NS-SVS'],.139,.131,
          [(-.05,.175,[-.05,0,.05,.1,.15]),(-1.8,1.8,[-1.5,-1,-.5,0,.5,1,1.5])])]
 for block,(flows,bottom,height,limits) in enumerate(panels):
  for column,metric in enumerate(METRICS):
   ax=fig.add_axes([(.166,.606)[column],bottom,.367,height])
   a,b,ticks=limits[column]
   ax.set_ylim(len(flows)-.5,-.5)
   ax.set_xlim(a,b)
   ax.set_xticks(ticks)
   ax.xaxis.set_major_formatter(FuncFormatter(lambda x,pos:f'{x:g}'.replace('-','\N{MINUS SIGN}')))
   ax.set_yticks([])
   for side in ['left','right','top']:ax.spines[side].set_visible(False)
   ax.spines['bottom'].set_color('#52565B')
   ax.tick_params(axis='x',colors='#262B30')
   ax.grid(axis='x',color='#E2E5E7',linewidth=.5,zorder=0)
   ax.axvline(0,color='#656D73',linewidth=.92,zorder=1)
   for y,flow in enumerate(flows):
    if y:ax.axhline(y-.5,color='#CDD1D3',linewidth=.5,zorder=1)
    if column==0:ax.text(-.055,y,FLOW[flow][0],ha='right',va='center',transform=ax.get_yaxis_transform(),fontsize=9.0)
    for k,p in enumerate(PRED):
     r=lookup[flow,p,metric]
     est,lo,hi=(r[n] for n in ('change_pct','lo_pct','hi_pct'))
     assert a<lo<est<hi<b
     isfull=p=='full'
     c=colors[p]
     ax.errorbar(est,y+(k-1)*.26,xerr=[[est-lo],[hi-est]],fmt=markers[p],
      color=c,mfc=c if isfull else 'white',ms=5.1 if isfull else 4.3,mew=1.0,
      capsize=2.1,elinewidth=1.38 if isfull else 1.0,capthick=1.0,zorder=3)
   if block==0:
    ax.set_title(('(a) End-to-end velocity','(b) Centroid displacement')[column],fontsize=10.3,fontweight='bold',loc='left',pad=7)
 fig.text(.570,.064,'Change in RMSE relative to temporal-mean coding (%)',ha='center',va='center',fontsize=9.5)
 handles=[Line2D([0],[0],marker=markers[p],color=colors[p],markerfacecolor=colors[p] if p=='full' else 'white',lw=1.4 if p=='full' else 1.0,ms=5 if p=='full' else 4.4,label=PRED[p]) for p in PRED]
 fig.legend(handles=handles,loc='center',bbox_to_anchor=(.529,.023),ncol=3,frameon=False,fontsize=8.8,columnspacing=2.6,handlelength=2.0,handletextpad=.65,borderaxespad=0)
 fig.savefig(here/'Figure_10.pdf',metadata={'Creator':'Matplotlib','Title':'Fixed-length joint versus temporal-mean coding at 288 bytes','CreationDate':None})
 fig.savefig(here/'Figure_10.png',dpi=400)
 plt.close(fig)
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__); p.add_argument('--results',type=Path,default=here.parent/'results')
 draw(prepare(p.parse_args().results))
