"""Replay Appendix B from the local v1.0.2 archive and four supplemental checkpoints."""
from pathlib import Path
import argparse, hashlib, json, math, os, sys
from collections import defaultdict
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
P = json.loads((HERE/'reference.json').read_text(encoding='utf-8'))
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--archive',type=Path,default=HERE.parent/'base/WindField_Code_Data_Results.zip')
parser.add_argument('--scratch',type=Path,default=HERE/'.work')
parser.add_argument('--summary-only',action='store_true',help='Use the stored case-level data, without running the simulator.')
args = parser.parse_args()
work = args.scratch.resolve()
work.mkdir(parents=True,exist_ok=True)
for key in ('TMP','TEMP','TMPDIR','XDG_CACHE_HOME','MPLCONFIGDIR','TORCH_HOME',
            'HF_HOME','CUDA_CACHE_PATH','TRITON_CACHE_DIR','TORCHINDUCTOR_CACHE_DIR'):
    os.environ[key]=str(work)
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
sys.dont_write_bytecode=True
import numpy as np


def need(flag, message):
    if not flag:
        raise ValueError(message)


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def summarize(records):
    table={}
    for name,rows in records.items():
        keys=[r['index'] for r in rows]
        need(keys==P['test']['indices'] and len(set(keys))==24,'Missing or reordered case')
        common=P['models'][name]
        mean=float(np.mean([r['true_penalized_regret'] for r in rows]))
        agree=sum(int(r['chosen']==r['oracle']) for r in rows)
        bad=sum(int(r['true_violation']) for r in rows)
        need((agree,bad)==(common['oracle_agreement'],common['violations']),name+' event count')
        np.testing.assert_allclose(mean,common['mean_regret'],rtol=1e-7,atol=1e-9)
        table[name]=dict(mean_regret=mean,agreement=agree,violations=bad)
    intervals=[]
    for item in P['bootstrap']['comparisons']:
        comp,ctrl=item['model'],item['reference']
        groups=defaultdict(list)
        for left,right in zip(records[comp],records[ctrl],strict=True):
            for k in ('index','forecast_time','query_seed','oracle','true_oracle_cost'):
                need(left[k]==right[k],'Unmatched query')
            tb=math.floor(left['forecast_time']/item['block_seconds'])
            groups[tb].append(left['true_penalized_regret']-right['true_penalized_regret'])
        sums=np.asarray([sum(a) for a in groups.values()])
        sizes=np.asarray([len(a) for a in groups.values()])
        n=len(groups)
        need(n==item['blocks'] and sizes.sum()==item['queries'],'Block membership mismatch')
        trial=np.random.default_rng(P['bootstrap']['seed']).integers(n,size=(P['bootstrap']['draws'],n))
        replicate=sums[trial].sum(axis=1)/sizes[trial].sum(axis=1)
        delta=float(sums.sum()/sizes.sum())
        bounds=np.quantile(replicate,[.025,.975])
        np.testing.assert_allclose([delta,*bounds],[item['mean_difference'],*item['interval_95']],rtol=1e-7,atol=1e-9)
        intervals.append(dict(model=comp,reference=ctrl,seconds=item['block_seconds'],
                              blocks=n,difference=delta,interval=bounds.tolist()))
    return {'table_B1':table,'paired_differences':intervals}


def replay():
    need(digest(args.archive)==P['base_sha256'],'Expected the original v1.0.2 archive.')
    with ZipFile(args.archive) as z:
        for n in z.namelist():
            if (n.startswith('windlab/') and n.endswith('.py')) or n.startswith(('data/awesco/','study/20261123/model_awesco/')) or n=='runs/awesco_primary_20261123/selected_on_validation.json':
                need((work/n).resolve().is_relative_to(work),'Unsafe member')
                z.extract(n,work)
    need(digest(work/'data/awesco/local.json')==P['manifest_sha256'],'Data manifest mismatch')
    need(digest(work/'windlab/planning.py')==P['simulator_sha256'],'Simulator mismatch')
    sys.path.insert(0,str(work))
    from windlab import runtime
    runtime.configure()
    import torch
    from windlab.engine import NEURAL,_restore_model,_linear_type,seed_everything
    from windlab.data import WindData,Windows
    from windlab.planning import evaluate_sample
    seed_everything(P['forecast_seed'],2)
    selected=runtime.read_json(work/'runs/awesco_primary_20261123/selected_on_validation.json')
    need(selected['method']=='sparse_no_physics' and not selected['test_outcomes_used'],'Selection mismatch')
    norm=runtime.read_json(work/'study/20261123/model_awesco/normalization.json')
    data=WindData(work/'data/awesco/local.json')
    test=Windows(data,'test',P['history'],P['horizon'],norm,stride=P['stride'])
    val=Windows(data,'val',P['history'],P['horizon'],norm,stride=P['stride'])
    need(data.geometry=='volume' and data.spec['units']=={'length':'m','time':'s','velocity':'m/s'},'Check grid units')
    need(len(test)==43 and len(val)==30,'Window count')
    for split,cases,offset in ((test,[r['index'] for r in P['initial']['cases']],P['initial']['seed_offset']),
                               (val,P['validation']['indices'],P['validation']['seed_offset']),
                               (test,P['test']['indices'],P['test']['seed_offset'])):
        np.testing.assert_array_equal(cases,np.linspace(0,len(split)-1,len(cases),dtype=int))

    def trial(dataset,i,forecast,offset,compensate):
        h,y=dataset.raw(i)
        # For feasibility-only checks the predicted branch is immaterial.
        result=evaluate_sample(y if forecast is None else forecast,y,h[-1],data.spacing,data.dt,
                               queries=1,query_seed=offset+i,fluid_mask=data.mask,use_start_wind=compensate)
        need(result['applicable'] and len(result['rows'])==1,'Invalid trajectory simulation')
        r=result['rows'][0]
        need(r['candidate_count']==82 and r['query_seed']==offset+i,'Candidate protocol mismatch')
        return r

    for expected in P['initial']['cases']:
        i=expected['index']
        case=trial(test,i,None,P['initial']['seed_offset'],False)
        need(case['oracle']==expected['oracle'] and case['oracle_infeasible']==expected['infeasible'],'Initial feasibility')
    val_ok=sum(not trial(val,i,None,P['validation']['seed_offset'],True)['oracle_infeasible'] for i in P['validation']['indices'])
    need(val_ok==P['validation']['valid_oracle_queries']==12,'Validation feasibility')
    offset=np.asarray(norm['mean'],np.float32).reshape(1,3,1,1,1)
    shared={}
    results={}
    for name,record in P['models'].items():
        source=work if name==selected['method'] else HERE
        model_file=source/record['path']
        sha=record['checkpoint_sha256']
        need(digest(model_file)==sha,'Checkpoint mismatch: '+name)
        if name in NEURAL:
            item=torch.load(model_file,map_location='cpu',weights_only=True)
            model=_restore_model(item['model_config'])
            model.load_state_dict(item['state'])
            model.eval()
        else:
            model=_linear_type(name).load(model_file)
        model.bind_codec_id(sha)
        rows=[]
        for expected in record['cases']:
            i=expected['index']
            hist,_=test[i]
            with torch.inference_mode():
                if name in NEURAL:
                    packet=model.compress(hist[None])
                    forecast=model.decompress(packet)[0].numpy()
                else:
                    packet=model.pack(model.encode(hist[None].numpy())[0])
                    forecast=model.decode(model.unpack(packet))[0]
            need(len(packet)==P['packet_bytes'],'Unequal packet length')
            case=trial(test,i,forecast*norm['scale']+offset,P['test']['seed_offset'],True)
            same=(case['query'],case['controls'],case['true_candidates'],case['oracle'])
            need(not case['oracle_infeasible'] and shared.setdefault(i,same)==same,'Reference or feasible set changed')
            case.update(index=i,forecast_time=test.info(i)['forecast_time'])
            for key,value in expected.items():
                if key in ('true_chosen_cost','true_oracle_cost','true_penalized_regret'):
                    np.testing.assert_allclose(case[key],value,rtol=1e-7,atol=1e-9)
                else:
                    need(case[key]==value,f'{name}, window {i}, mismatch in {key}')
            rows.append({key:case[key] for key in expected})
        results[name]=rows
    return results


if __name__=='__main__':
    rows=({name:item['cases'] for name,item in P['models'].items()} if args.summary_only else replay())
    out=summarize(rows)
    out['simulation_replayed']=not args.summary_only
    if not args.summary_only:
        out['initial_infeasible']=sum(c['infeasible'] for c in P['initial']['cases'])
        out['feasible_validation']=P['validation']['valid_oracle_queries']
        out['feasible_test']=len(P['test']['indices'])
    print(json.dumps(out,indent=2))
