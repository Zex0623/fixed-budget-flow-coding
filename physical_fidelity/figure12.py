"""Render Figure 12 directly from the three reported tables. No external fonts."""
import argparse, csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D

root = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument('output',type=Path,help='Directory for Figure_12.pdf and Figure_12.png')
ap.add_argument('--results',type=Path,default=root/'results')
args = ap.parse_args()
out=args.output
out.mkdir(parents=True,exist_ok=True)
def read(path):
    with path.open(encoding='utf-8-sig',newline='') as handle:
        return list(csv.DictReader(handle))
summary={(r['cohort'],r['flow'],int(r['B']),r['method']):r for r in read(args.results/'summary.csv')}
paired={(r['flow'],int(r['B']),r['vs'],r['metric']):r for r in read(args.results/'paired.csv')
        if r['method']=='joint' and r['cohort'] in ('source','external')}
times={(int(r['B']),r['arm']):float(r['total_median_ms']) for r in read(root/'timing_summary.csv') if r['family']=='both'}
assert len(summary)==108
ink='#172E41'; grid='#DDE6EA'
colors=['#556B87','#C37B2A','#007977']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.25,'axes.labelsize':8.25,
    'pdf.fonttype':42,'ps.fonttype':42,'text.color':ink,'axes.labelcolor':ink,
    'axes.edgecolor':'#A3B3C0','axes.linewidth':.65,'xtick.color':ink,'ytick.color':ink,
    'axes.spines.right':False,'axes.spines.top':False,
    'xtick.major.size':2.5,'ytick.major.size':2.5,'legend.frameon':False,'lines.solid_capstyle':'round'})
fig=plt.figure(figsize=(7.65,5.36),facecolor='white')
def panel(x,y,w,h,title):
    ax=fig.add_axes([x,y,w,h])
    ax.set_axisbelow(True)
    ax.grid(axis='y',color=grid,lw=.55)
    ax.set_title(title,loc='left',pad=8,fontweight='bold',fontsize=9.35)
    return ax
a=panel(.102,.615,.36,.288,'(a)  Forecast coding at 288 bytes')
b=panel(.609,.615,.36,.288,'(b)  Encoding and decoding')
c=panel(.102,.116,.36,.308,'(c)  Atmospheric errors at 288 bytes')
d=panel(.609,.116,.36,.308,'(d)  Wake displacement errors')
names=['Half','Fixed','Joint']; ms=['o','s','D']; lengths=(160,288,544)
legend=[]
for i,(name,met,tim,col,mark) in enumerate(zip(names,['enum16','calibrated','joint'],['enum16','joint_table','joint'],colors,ms)):
    numbers=[float(summary['additional',s,288,met]['weighted']) for s in ('NS-BB','NS-SVS')]
    bars=a.bar(np.array([0,1])+.27*(i-1),numbers,.249,color=col,edgecolor='none')
    a.bar_label(bars,fmt='%.3f',padding=2,fontsize=7.25,color=ink)
    b.plot(lengths,[times[k,tim] for k in lengths],lw=1.55,marker=mark,color=col,ms=4.9,mec='white',mew=.6)
    legend.append(Line2D([],[],color=col,marker=mark,ms=5.1,lw=1.6,label=name))
fig.legend(handles=legend,loc='upper center',bbox_to_anchor=(.532,1.009),ncol=3,columnspacing=2.3,handletextpad=.65,fontsize=8.8)
a.set(ylabel='Weighted RMSE (10⁻³ velocity units)',xticks=[0,1],xticklabels=['NS-BB','NS-SVS'],ylim=(0,9.35),yticks=[0,2,4,6,8],xlim=(-.51,1.51))
a.tick_params(axis='x',length=0,pad=5)
b.set(xlim=(125,580),ylim=(0,12.65),xticks=lengths,yticks=[0,3,6,9,12],ylabel='Median time (ms)',xlabel='Packet length (bytes)')
cases=['awesco_c0','awesco_c1','awesco_c2','palm_1d_lsm']
z=np.array([[float(paired[x,288,'enum16',k]['percent']) for k in ['energy_pct','spectrum','vort','div']] for x in cases])
c.grid(False)
cmap=LinearSegmentedColormap.from_list('changes',['#238D8C','#F5F8F9','#D18C43'])
c.imshow(z,aspect='auto',norm=Normalize(-26,26),cmap=cmap,interpolation='nearest')
for sp in c.spines.values(): sp.set_visible(False)
for x in [.5,1.5,2.5]:
    c.axhline(x,color='white',lw=1.5)
    c.axvline(x,color='white',lw=1.5)
for (y,x),v in np.ndenumerate(z):
    c.text(x,y,('%+.1f'%v).replace('-','−'),ha='center',va='center',color=ink,fontsize=8.2,fontweight='normal')
c.set(xticks=np.arange(4),yticks=np.arange(4),xticklabels=['Energy','Spectrum','Vorticity','Divergence'],yticklabels=['AWESCO c0','AWESCO c1','AWESCO c2','PALM'],xlabel='Joint relative to Half (%)')
c.tick_params(length=0,pad=5,labelsize=7.35)
d.grid(False)
d.axhline(2.5,color=grid,lw=.8)
d.axvline(0,color=ink,lw=.7,ls='--')
d.grid(axis='x',color=grid,lw=.5)
ticks=[]
for j,flow in enumerate(('cylinder','airfoil')):
    for k,B in enumerate(lengths):
        y=5-3*j-k
        ticks.append(flow.capitalize()+'  '+str(B)+' B')
        for i,ref in enumerate(('enum16','calibrated')):
            p=paired[flow,B,ref,'disp']
            delta,lo,hi=[float(p[m]) for m in ('difference','lo','hi')]
            d.errorbar(delta,y+.16*(-1)**i,xerr=[[delta-lo],[hi-delta]],capsize=1.9,elinewidth=1.15,capthick=.95,fmt=ms[i],ms=4.0,color=colors[i],markeredgewidth=.65)
d.set(yticks=np.arange(5,-1,-1),yticklabels=ticks,ylim=(-.51,5.53),xlim=(-.62,.13),xticks=[-.6,-.4,-.2,0,.1],xlabel='Joint minus reference (mm)')
d.tick_params(axis='y',length=0,pad=5,labelsize=7.20)
d.tick_params(axis='x',labelsize=7.6)
d.legend(handles=legend[:2],loc='upper left',bbox_to_anchor=(.025,1.015),borderaxespad=0,fontsize=7.4,handlelength=1.4,labelspacing=.4,handletextpad=.45)
fig.savefig(out/'Figure_12.pdf',metadata={'Title':'Coding error, processing time and physical fidelity','CreationDate':None})
fig.savefig(out/'Figure_12.png',dpi=600,facecolor='white')
plt.close(fig)