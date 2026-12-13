"""Shared data selection for the independent packet audit and the CPU benchmark."""
import os
for _x in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS',
           'NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[_x] = '1'
import argparse
from collections import defaultdict
import csv
from hashlib import sha256
import gzip
import math
from pathlib import Path
import sys
import numpy as np

BUDGETS=(160,288,544)
FAMILIES=('NS-BB','NS-SVS')
ISSUE=10
ARMS=('direct4','direct_table','direct_adaptive','enum16','joint_table','joint')
M=(1,2,3,4)
P=(6,8,10,12,16)

def cli(title, benchmark=False):
    a=argparse.ArgumentParser(description=title)
    a.add_argument('--followup',type=Path,required=True,help='Folder containing precision.py and both binary16 modules.')
    a.add_argument('--multi',type=Path,required=True,help='Folder containing additional.npz.')
    a.add_argument('--packets',type=Path,help='Path to original_packets.csv.gz for the table. Defaults to --multi or its deliver subfolder.')
    a.add_argument('--joint-packets',type=Path,help='Original-trajectory fixed (m,p) losses. Default --followup/results/original.csv.gz.')
    a.add_argument('--out',type=Path,default=Path(__file__).resolve().parent)
    if benchmark:
        a.add_argument('--warmups',type=int,default=2)
        a.add_argument('--repeats',type=int,default=7)
        a.add_argument('--seed',type=int,default=20261213)
        a.add_argument('--core',type=int,default=None,help='Optional logical CPU for process affinity (requires psutil).')
    args=a.parse_args()
    if not args.packets:
        args.packets=args.multi/'original_packets.csv.gz'
        if not args.packets.is_file():
            args.packets=args.multi/'deliver/original_packets.csv.gz'
    if not args.joint_packets:
        args.joint_packets=args.followup/"results/original.csv.gz"
    args.out.mkdir(exist_ok=True,parents=True)
    return args

def save_csv(path,rows):
    with (gzip.open if str(path).endswith('.gz') else open)(path,'wt',encoding='utf-8',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def load(args):
    sys.path.insert(0,str(args.followup.resolve()))
    import adaptive_codec, enum_codec, precision
    objects={}
    with np.load(args.multi/'additional.npz',allow_pickle=False) as z:
        w=z['weight']
        a=np.flatnonzero(z['issue']==ISSUE)
        assert w.shape==(24,32) and len(a)==32
        assert np.all(z['stride'][a]==1) and np.all(z['spatial_stride'][a]==2)
        x=z['forecast'][a]
        for fam,tid,f in zip(z['family'][a],z['trajectory'][a],x):
            assert f.shape==(4,2,24,32) and f.dtype==np.float32 and np.isfinite(f).all()
            objects[str(fam),int(tid)]=f
    assert set(objects)=={(f,t) for f in FAMILIES for t in range(1129,1145)}
    # All fit decisions use only the 32 earlier-study trajectory IDs per family.
    samples=defaultdict(dict)
    with gzip.open(args.packets,'rt',encoding='utf-8',newline='') as fp:
        for row in csv.DictReader(fp):
            if row['arm'] not in ('m1','m2','m3','m4'):
                continue
            key=row['family'],int(row['B']),int(row['m'])
            tid=int(row['trajectory']),int(row['issue'])
            assert tid not in samples[key]
            samples[key][tid]=float(row['weighted'])
    expected={(t,i) for t in range(1145,1177) for i in range(5,17)}
    assert all(set(samples[f,b,m])==expected for f in FAMILIES for b in BUDGETS for m in M)
    table={(f,b):min(M,key=lambda m:(math.fsum(samples[f,b,m].values()),-m)) for f in FAMILIES for b in BUDGETS}
    joint=defaultdict(dict)
    with gzip.open(args.joint_packets,'rt',encoding='utf-8',newline='') as fp:
        for row in csv.DictReader(fp):
            if not row['method'].startswith('m'):
                continue
            key=row['flow'],int(row['B']),int(row['m']),int(row['p'])
            tid=int(row['cluster']),int(row['issue'])
            assert row['method']=='m%dp%d'%key[-2:] and tid not in joint[key]
            joint[key][tid]=float(row['weighted'])
    options=[(m,p) for m in M for p in P]
    assert all(set(joint[f,b,m,p])==expected for f in FAMILIES for b in BUDGETS for m,p in options)
    paired={(f,b):min(options,key=lambda mp:(math.fsum(joint[f,b,*mp].values()),-mp[0],-mp[1])) for f in FAMILIES for b in BUDGETS}
    coders=tuple(cls(x.shape[1:],w) for cls in (adaptive_codec.AdaptiveCodec,enum_codec.EnumCodec,precision.PrecisionCodec))
    provenance={
      'codec_sha256':{Path(mod.__file__).name:sha256(Path(mod.__file__).read_bytes()).hexdigest()
                      for mod in (adaptive_codec,enum_codec,precision)},
      'issue':ISSUE,'space_stride':2,'time_stride':1,'target_ids':[1129,1144],'table_ids':[1145,1176],
      'fields':len(objects),'shape':list(x.shape[1:]),'budgets_bytes':list(BUDGETS),
      'table_issues':[5,16], 'joint_table':{f:[paired[f,b] for b in BUDGETS] for f in FAMILIES},
      'direct_table':{f:[table[f,b] for b in BUDGETS] for f in FAMILIES},
      'forecast_sha256_sorted_by_family_and_id':sha256(b''.join(objects[t].tobytes() for t in sorted(objects))).hexdigest(),
      'root_weight_sha256':sha256(w.tobytes()).hexdigest()
    }
    return objects, w, table, paired, coders, provenance

def fixed_pair(codec,F,b,m,p):
    '''Evaluate a single (m,p). Keep all temporal DCT rows in the first
    projection as in the direct codec, then only m spatial transforms.'''
    from adaptive_codec import _top, _finite_half
    k=codec.sizes[b,m,p][0]
    c=codec._forward(F,m).reshape(m,-1)
    ids=np.stack([_top(abs(t),k) for t in c])+np.arange(m)[:,None]*codec.n
    x=c.ravel()[ids].astype(float)
    peaks=_finite_half(np.max(np.abs(x),axis=1)).astype(float)
    codes,q=codec.quant(x,p,peaks)
    gains=(2*x*q-q*q).ravel()
    keep=_top(gains,k)
    config=(gains[keep].sum(),ids.ravel()[keep],codes.ravel()[keep],np.pad(peaks,(0,4-m)))
    return codec.pack((b,m,p),config)
