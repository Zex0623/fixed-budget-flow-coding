"""Rate-distortion curves and spatial-stride dependence of the selected prefix.
Run in the figure/ directory with sibling results/ or supply --results PATH.
"""
from pathlib import Path
import os, csv, gzip, argparse
from collections import defaultdict
here = Path(__file__).resolve().parent
for k in ('TEMP','TMP','TMPDIR','MPLCONFIGDIR','XDG_CACHE_HOME'):
 os.environ.setdefault(k, str(here))
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np

FAMILIES=('NS-BB','NS-SVS')
BUDGETS=(160,288,544)
ARMS=('m4','adaptive','e4','enum')
STRIDES=(1,2,4)

def compute(folder):
 # Retain all frozen forecasts and match on trajectory, stride, crop and window.
 arms=defaultdict(dict)
 for file in ('new.csv.gz','new_rank.csv.gz'):
  with gzip.open(folder/file,'rt',encoding='utf-8-sig',newline='') as f:
   for r in csv.DictReader(f):
    if r['predictor']!='full' or r['arm'] not in ARMS:continue
    flow=r['flow']; b=int(r['budget']);arm=r['arm']
    assert flow in FAMILIES and b in BUDGETS
    ix=tuple(int(r[k]) for k in ('cluster','stride','crop','window'))
    assert ix[1] in (1,2) and ix[2] in STRIDES
    key=(flow,b,arm)
    assert ix not in arms[key]
    arms[key][ix]=(float(r['weighted']),int(r['m']))
 with (folder/'summary.csv').open(encoding='utf-8-sig',newline='') as f:
  aggregate={(r['flow'],int(r['B']),r['arm']):r for r in csv.DictReader(f)}
 with (folder/'selected.csv').open(encoding='utf-8-sig',newline='') as f:
  selected={(r['flow'],int(r['B']),r['arm']):r for r in csv.DictReader(f)}
 rows=[]
 for family in FAMILIES:
  index=set(arms[family,288,'adaptive'])
  assert len(index)==192 and len({k[0] for k in index})==32
  assert len({k[:3] for k in index})==192 and len({k[3] for k in index})==192
  for arm in ARMS:
   for b in BUDGETS:
    d=arms[family,b,arm]
    assert set(d)==index
    arr=np.array([d[ix][0] for ix in sorted(index)])
    value=np.sqrt(np.mean(arr))
    official=aggregate[family,b,'full_'+arm]
    assert int(official['n'])==192 and int(official['clusters'])==32
    np.testing.assert_allclose(value,float(official['weighted']),rtol=1e-9,atol=1e-10)
    rows.append(dict(flow=family,arm=arm,bytes=b,spatial_stride='all',n=192,trajectories=32,
                     weighted_rmse=value,m='',count='',frequency_pct=''))
  ref=arms[family,288,'adaptive']
  totals=np.zeros(4,dtype=int)
  for stride in STRIDES:
   ids=[k for k in index if k[2]==stride]
   assert len(ids)==64 and len({k[0] for k in ids})==32
   counts=np.bincount([ref[ix][1] for ix in ids],minlength=5)[1:]
   assert counts.sum()==64
   totals+=counts
   for m,count in enumerate(counts,1):
    rows.append(dict(flow=family,arm='adaptive',bytes=288,spatial_stride=stride,n=64,trajectories=32,
                     weighted_rmse='',m=m,count=count,frequency_pct=100*count/64))
  np.testing.assert_array_equal(totals,[int(selected[family,288,'full_adaptive'][f'm{i}']) for i in range(1,5)])
 assert len(rows)==48
 with (here/'Figure_11.csv').open('w',encoding='utf8',newline='') as f:
  writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
 return rows
def draw(rows):
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 from matplotlib.colors import LinearSegmentedColormap
 from matplotlib.ticker import NullLocator,StrMethodFormatter
 plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,
  'pdf.fonttype':42,'ps.fonttype':42,'axes.linewidth':.68,'axes.unicode_minus':True,
  'xtick.labelsize':8.9,'xtick.major.width':.68,'xtick.major.size':3,'xtick.major.pad':3.0,
  'ytick.labelsize':8.9,'ytick.major.width':.68,'ytick.major.size':3,'ytick.major.pad':3.0,
  'figure.facecolor':'white','savefig.facecolor':'white'})
 legend={'m4':'Fixed width, four modes','adaptive':'Fixed width, adaptive',
         'e4':'Enumerative, four modes','enum':'Enumerative, adaptive'}
 style={'m4':('#D55E00','s','--'),'adaptive':('#0072B2','o','-'),
        'e4':('#914E96','D',':'),'enum':('#008266','^','-.')}
 colormap=LinearSegmentedColormap.from_list('frequency',['#F2F5F7','#B9DAE7','#68AAC5','#206F9A','#06466F'])
 rates={(r['flow'],r['bytes'],r['arm']):r['weighted_rmse'] for r in rows if r['m']==''}
 frequency={(r['flow'],r['spatial_stride'],r['m']):r['frequency_pct'] for r in rows if r['m']!=''}
 fig=plt.figure(figsize=(7.4,5.98))
 x=np.array(BUDGETS)
 for j,family in enumerate(FAMILIES):
  left=(.098,.566)[j]
  ax=fig.add_axes([left,.548,.40,.385])
  ax.set_title(('(a) ','(b) ')[j]+family,fontweight='bold',fontsize=10.5,loc='left',pad=6)
  ax.set_yscale('log')
  ax.set_ylim(4.4,26.4)
  ax.set_yticks([5,7,10,15,20,25])
  ax.yaxis.set_major_formatter(StrMethodFormatter('{x:g}'))
  ax.yaxis.set_minor_locator(NullLocator())
  ax.set_xticks(x); ax.set_xlim(135,569)
  ax.grid(axis='y',color='#D9DDE0',lw=.52)
  for spine in ('top','right'):ax.spines[spine].set_visible(False)
  ax.set_xlabel('Packet size (bytes)',fontsize=9.6,labelpad=3)
  if j==0:ax.set_ylabel(r'Weighted RMSE ($10^{-3}$ native units)',fontsize=9.3,labelpad=5)
  handles=[]
  for arm in ARMS:
   val=[rates[family,b,arm] for b in BUDGETS]
   color,marker,ls=style[arm]
   adaptive=arm in ('adaptive','enum')
   line=ax.plot(x,val,color=color,marker=marker,lw=1.30 if adaptive else 1.15,
        ls=ls,ms=3.45 if adaptive else 3.60,mew=.81,
        markerfacecolor=color if adaptive else 'white',label=legend[arm])[0]
   handles.append(line)
  if j==0:
   fig.legend(handles=handles,loc='center',bbox_to_anchor=(.530,.405),frameon=False,ncol=2,
              fontsize=9.2,columnspacing=3.3,handlelength=2.8,handletextpad=.75,labelspacing=.55)
  tile=fig.add_axes([left,.093,.40,.198])
  tile.set_title(('(c) ','(d) ')[j]+family+', fixed width at 288 bytes',fontweight='bold',fontsize=10.0,loc='left',pad=6)
  tile.set_xlim(0,4);tile.set_ylim(3,0)
  tile.set_xticks(np.arange(4)+.5,['1','2','3','4'])
  tile.set_yticks(np.arange(3)+.5,['1','2','4'])
  tile.tick_params(axis='both',length=0,pad=5)
  tile.set_xlabel('Temporal prefix length, $m$',fontsize=9.6,labelpad=4)
  if j==0:tile.set_ylabel('Spatial stride',fontsize=9.6,labelpad=7)
  for spine in tile.spines.values():spine.set_visible(False)
  for i,s in enumerate(STRIDES):
   for k in range(4):
    p=frequency[family,s,k+1]
    tile.add_patch(plt.Rectangle((k,i),1,1,ec='white',lw=1.45,fc=colormap(p/100)))
    label=f'{p:.0f}%' if p==int(p) else f'{p:.1f}%'
    tile.text(k+.5,i+.5,label,va='center',ha='center',color='white' if p>=60 else '#243643',
              fontsize=9.1,fontweight='bold' if p>=60 else 'normal')
 fig.savefig(here/'Figure_11.pdf',metadata={'Title':'Weighted coding error and temporal prefix selection for NS-BB and NS-SVS','CreationDate':None,'Creator':'Matplotlib'})
 fig.savefig(here/'Figure_11.png',dpi=400)
 plt.close(fig)
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--results',type=Path,default=here.parent/'results')
 draw(compute(p.parse_args().results))
