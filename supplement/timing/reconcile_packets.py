"""Reconcile the packet audit, actual CPU output and the multi-issue loss files."""
from audit_inputs import ARMS, BUDGETS, ISSUE
import argparse
import csv
import gzip
import json
from pathlib import Path
from collections import Counter
import numpy as np

def table(path):
    with gzip.open(path,'rt',encoding='utf-8',newline='') as fp:
        return [r for r in csv.DictReader(fp) if int(r['issue'])==ISSUE]

def key(row):
    return tuple(row[f] for f in ('family','trajectory','issue','B','arm','m','p','k'))

def main():
    if not __debug__:
        raise RuntimeError('This script requires assertions.')
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument('--multi',type=Path,required=True,help='Directory containing additional.npz')
    args.add_argument('--direct',type=Path,required=True,help='Path to additional_packets.csv.gz')
    args.add_argument('--joint',type=Path,required=True,help='Path to followup/results/additional.csv.gz')
    args.add_argument('--out',type=Path,default=Path(__file__).resolve().parent,help='Folder with audit and timing outputs.')
    a=args.parse_args()
    d=a.out
    audit=json.loads((d/'audit.json').read_text('utf-8'))
    run=json.loads((d/'timing.json').read_text('utf-8'))
    for tag in ('forecast_sha256_sorted_by_family_and_id','root_weight_sha256','joint_table','direct_table'):
        assert audit[tag]==run[tag]
    rows=table(d/'audit_packets.csv.gz')
    bp={key(r):r['packet_sha256'] for r in rows}
    tt=table(d/'timing_raw.csv.gz')
    assert len(rows)==len(bp)==len(ARMS)*len(BUDGETS)*audit['fields']
    assert len(tt)==len(bp)*run['measured_passes']
    counts=Counter(key(r) for r in tt)
    assert all(counts[k]==run['measured_passes'] for k in bp)
    for r in tt:
        assert bp[key(r)]==r['packet_sha256']
        assert int(r['encode_ns'])+int(r['decode_ns'])==int(r['total_ns'])
    with np.load(a.multi/'additional.npz',allow_pickle=False) as z:
        factor={(f,t):float((1000*z['scale']/s)**2)
                for f,t,s,i in zip(z['family'],z['trajectory'],z['speed'],z['issue']) if i==ISSUE}
    baseline={(r['family'],r['trajectory'],r['B'],r['arm']):r for r in table(a.direct)}
    joint={(r['flow'],r['cluster'],r['B'],r['method']):r for r in table(a.joint)}
    errors={}
    for row in rows:
        t=row['family'],row['trajectory'],row['B']
        arm=row['arm']
        translated={'direct4':'m4','direct_table':'m'+row['m'],'direct_adaptive':'adaptive',
                    'enum16':'enum16','joint':'joint','joint_table':'m'+row['m']+'p'+row['p']}[arm]
        orig=(baseline if arm.startswith('direct') else joint)[*t,translated]
        assert row['m']==orig['m'] and row['k']==orig.get('K',orig.get('k'))
        assert row['p']==orig.get('p','16')
        scaled=float(row['weighted_mse_normalized'])*factor[t[0],int(t[1])]
        errors[arm]=max(errors.get(arm,0.),abs(scaled/float(orig['weighted'])-1))
    assert max(errors.values())<1e-10
    result=dict(status='PASS',timing_packet_hash_matches=len(tt),cases_checked_against_loss_files=len(rows),
                max_relative_mse_difference=errors,identical_source_hashes=audit['codec_sha256']==run['codec_sha256'])
    (d/'reconciliation.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,indent=2))

if __name__=='__main__':
    main()