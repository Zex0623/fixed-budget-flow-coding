"""Draw Figure 1 from the NS-SVS trial using the supplied floating-point predictions and packet records."""
from pathlib import Path
import sys,math,csv,gzip
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch
from matplotlib.colors import LinearSegmentedColormap
from precision import PrecisionCodec
root=Path(__file__).resolve().parent
data=Path(sys.argv[1])
out=Path(sys.argv[2]) if len(sys.argv)>2 else root
out.mkdir(exist_ok=True,parents=True)
with np.load(data,allow_pickle=False) as f:
 j,=np.flatnonzero((f['family']=='NS-SVS')&(f['issue']==10)&(f['trajectory']==1129))
 codec=PrecisionCodec((4,2,24,32),f['weight'])
 F=f['forecast'][j]
 mu=f['mu'].reshape(1,-1,1,1)
 H=f['history'][j]
 S=f['scale']
 forecast=F*S+mu
 packet=codec.encode(F,288)
 rec=codec.decode(packet)*S+mu
 idx,q,m,p=codec.unpack(packet)
 k=len(idx);nb=codec.sizes[288,m,p][1]
 assert (m,p,k)==(2,10,128)
 table=np.full((4,5),np.nan)
with gzip.open(root/'results/additional.csv.gz','rt') as fp:
 for r in csv.DictReader(fp):
    if int(r['window'])==j and int(r['B'])==288 and r['method'].startswith('m'):
        table[int(r['m'])-1,[6,8,10,12,16].index(int(r['p']))]=float(r['weighted'])**.5
assert np.isfinite(table).all() and np.argmin(table)==7
print('Rank bits',nb,'padding',2048-nb-p*k,table)
mpl.rcParams.update({'font.family':'DejaVu Sans','mathtext.fontset':'dejavusans','pdf.fonttype':42,'axes.unicode_minus':False})
navy='#16304a';teal='#007873';blue='#216491';orange='#b86914';light='#d1e0e5'
fig=plt.figure(figsize=(9.6,5.9))
ax=fig.add_axes([0,0,1,1]);ax.set(xlim=(0,720),ylim=(0,443));ax.set_axis_off()
def box(x,y,b,h,color,line='none',lw=.9):
 ax.add_patch(Rectangle((x,y),b,h,facecolor=color,edgecolor=line,lw=lw))
def txt(x,y,s,c=navy,size=11,weight='normal',ha='center'):
 ax.text(x,y,s,ha=ha,va='center',color=c,fontsize=size,fontweight=weight)
def arrow(x1,y,x2):
 ax.add_patch(FancyArrowPatch((x1,y),(x2,y),arrowstyle='-|>',mutation_scale=12,color='#507188',lw=1.3))
def title(y,n,s):
 txt(8,y,'('+n+')',teal,13,'bold','left');txt(42,y,s,navy,13,'bold','left')
def hline(y):ax.plot([9,711],[y,y],color=light,lw=.85)
norm=np.max(np.abs(np.concatenate((H[:,0],forecast[:,0],rec[:,0]))))
cmap=LinearSegmentedColormap.from_list('velocity',['#24458a','#3698ba','#d9f1ef','#fff2cc','#ec984c','#9e4138'])
def stack(field,x,y,dx=7):
 for i,d in enumerate(field):
  x0=x+i*dx;y0=y-i*3
  ax.imshow(d[0],extent=(x0,x0+61,y0,y0+46),interpolation='nearest',origin='lower',cmap=cmap,vmin=-norm,vmax=norm,zorder=2*i+2,aspect='auto')
  ax.add_patch(Rectangle((x0,y0),61,46,edgecolor='white',lw=.75,fill=False,zorder=2*i+3))
title(425,'a','Forecast from six observed velocity fields')
stack(H,15,369);txt(63,339,'Observations',size=10.5,weight='bold')
arrow(117,380,150)
box(152,352,187,56,'#e9f2f8')
txt(245.5,394,'Four candidates',blue,11.4,'bold')
txt(245.5,378,'Persistence, advection and',size=10)
txt(245.5,363,'two incremental forecasts',size=10)
arrow(342,380,372)
box(374,352,197,56,'#e3f4f0')
txt(472.5,394,'Spectral calibration',teal,11.4,'bold')
txt(472.5,378,'Weighted cosine transform',size=10)
txt(472.5,363,'and calibrated combination',size=10)
arrow(573,380,611)
stack(forecast,618,362,8);txt(659,339,'Four forecasts',size=10.5,weight='bold')
hline(324)
title(305,'b','Joint choice of temporal modes and amplitude precision')
txt(206,279,'Amplitude width, p (bits)',blue,11,'bold')
x0=79;y0=232;dx=51;dy=22
for i,val in enumerate([6,8,10,12,16]):txt(x0+i*dx+25,258,str(val),size=10.2,weight='bold')
txt(34,258,'Modes',size=10.2,weight='bold')
for h in range(4):
 y=y0-h*dy
 txt(36,y,'m = '+str(h+1),size=10.2)
 for i in range(5):
  v=table[h,i];x=x0+i*dx;highlight=(h,i)==(1,2)
  if highlight:fill=teal
  else:fill=mpl.colormaps['Blues'](.045+.28*(1-(v-table.min())/(table.max()-table.min())))
  box(x,y-dy/2+1,dx-2,dy-2,fill)
  txt(x+24.5,y,f'{v:.2f}','white' if highlight else navy,10.5,'bold' if highlight else 'normal')
txt(175,138,'Weighted coding RMSE',size=10.5)
arrow(343,200,379)
txt(391,279,'One packet of 288 bytes',teal,11.5,'bold','left')
for y,x,term,val in [(250,391,'Temporal modes','2 of 4'),(226,391,'Amplitude precision','10 bits'),(202,391,'Retained coefficients','128'),(178,391,'Weighted error',f'{table.min():.3f}')]:
 txt(x,y,term,navy,10.5,'normal','left');txt(694,y,val,teal,11,'bold','right')
 ax.plot([391,694],[y-11,y-11],color=light,lw=.65)
txt(391,141,'Minimum error among 20 combinations',teal,10.5,'bold','left')
hline(121)
title(103,'c','Transmission and reconstruction')
start=12;length=400
for bits,col,lab in [(256,'#44759b','Header'),(nb,'#087d78','Position rank'),(p*k,'#86551e','Amplitudes'),(2048-nb-p*k,'#b4c6ce','')]:
 width=length*bits/2304
 box(start,48,width,34,col,'white',.5)
 if lab:txt(start+width/2,65,lab,'white',9.45 if lab=='Header' else 10.5,'bold')
 if lab:txt(start+width/2,36,str(bits)+' bits',navy,9.5)
 start+=width
txt(12,14,'Padding: '+str(2048-nb-p*k)+' bits',size=9.5,ha='left')
arrow(416,65,448)
box(451,40,139,50,'#e9f2f8')
txt(520.5,75,'Recover indices',blue,10.5,'bold')
txt(520.5,55,'Invert transform',navy,10.5)
arrow(592,65,612)
stack(rec,618,46,8)
txt(661,20,'Decoded fields',size=10.5,weight='bold')
fig.savefig(out/'Figure_1.pdf',metadata={'Title':'Joint allocation under a fixed budget','Creator':'Matplotlib','CreationDate':None})
fig.savefig(out/'Figure_1.png',dpi=400)
