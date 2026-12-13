"""Wall-clock packet latency for six codecs on identical warm CPU inputs."""
from audit_inputs import ARMS, BUDGETS, FAMILIES, ISSUE, cli, fixed_pair, load, save_csv
import gc
import hashlib
import json
import platform
import time
from time import perf_counter_ns
import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits

def cpu_name():
    if platform.system()=='Windows':
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,r'HARDWARE\DESCRIPTION\System\CentralProcessor\0') as key:
            return winreg.QueryValueEx(key,'ProcessorNameString')[0].strip()
    if platform.system()=='Linux':
        with open('/proc/cpuinfo','rt',encoding='utf-8') as f:
            for line in f:
                if line.startswith('model name'):
                    return line.partition(':')[-1].strip()
    return platform.processor()

def main():
    args=cli(__doc__,benchmark=True)
    if args.warmups<1 or args.repeats<1:
        raise ValueError('At least one warm-up and one measured pass are required.')
    if args.core is not None:
        import psutil
        proc=psutil.Process()
        proc.cpu_affinity([args.core])
        if proc.cpu_affinity()!=[args.core]:
            raise RuntimeError('CPU affinity not set as requested.')
    cases,w,table,paired,(d,e,j),log=load(args)
    rng=np.random.default_rng(args.seed)
    jobs=[(family,tid,b,arm) for family,tid in sorted(cases) for b in BUDGETS for arm in ARMS]
    orders=[rng.permutation(len(jobs)) for _ in range(args.warmups+args.repeats)]
    codecs={
        'direct4':(lambda f,x,b:d.encode(x,b,'m4'),d.decode),
        'direct_table':(lambda f,x,b:d.encode(x,b,'m%d'%table[f,b]),d.decode),
        'direct_adaptive':(lambda f,x,b:d.encode(x,b,'adaptive'),d.decode),
        'enum16':(lambda f,x,b:e.encode(x,b,'enum'),e.decode),
        'joint_table':(lambda f,x,b:fixed_pair(j,x,b,*paired[f,b]),j.decode),
        'joint':(lambda f,x,b:j.encode(x,b),j.decode),
    }
    first={}
    timings=[]
    with threadpool_limits(limits=1):
        pools=[{k:a.get(k) for k in ('user_api','internal_api','num_threads','version','architecture')}
               for a in threadpool_info()]
        if any(a['num_threads']!=1 for a in pools):
            raise RuntimeError('Expected one thread for all numerical libraries.')
        gc.collect()
        gc.disable()
        try:
            for r,order in enumerate(orders,1-args.warmups):
                for slot,job in enumerate(order):
                    family,tid,b,arm=jobs[job]
                    x=cases[family,tid]
                    encode,decode=codecs[arm]
                    t0=perf_counter_ns()
                    packet=encode(family,x,b)
                    t1=perf_counter_ns()
                    y=decode(packet)
                    t2=perf_counter_ns()
                    # Verify deterministic packet identity outside timed regions.
                    if job not in first:
                        if len(packet)!=b or y.shape!=x.shape or not np.isfinite(y).all():
                            raise ValueError('Unexpected packet length or reconstruction.')
                        first[job]=packet
                    elif first[job]!=packet:
                        raise RuntimeError('Nondeterministic packet output.')
                    if r>0:
                        timings.append((r,slot,int(job),t1-t0,t2-t1,t2-t0))
                    del packet,y
        finally:
            gc.enable()
    log.update(python=platform.python_version(),numpy=np.__version__,os=platform.system(),
               cpu=cpu_name(),pinned_logical_cpu=args.core,pools=pools,seed=args.seed,
               warmup_passes=args.warmups,measured_passes=args.repeats,timer='perf_counter_ns',
               timer_resolution_s=time.get_clock_info('perf_counter').resolution,
               jobs_per_pass=len(jobs),measured_roundtrips=len(timings),
               timing_units='nanoseconds in raw data, milliseconds in summary',
               timing_scope='One forecast to bytes and bytes to an array, excluding data loading, forecast generation, object construction and verification.')
    records=[]
    for r,slot,job,enc,dec,total in timings:
        family,tid,b,arm=jobs[job]
        packet=first[job]
        selector=int.from_bytes(packet[10:12],'little')
        m,p=(selector,packet[5]) if packet[:4]==b'WAP1' else (selector.bit_count(),16)
        k=int.from_bytes(packet[8:10],'little')
        records.append(dict(family=family,trajectory=tid,issue=ISSUE,B=b,arm=arm,m=m,p=p,k=k,
                            cycle=r,slot=slot,encode_ns=enc,decode_ns=dec,total_ns=total,
                            packet_sha256=hashlib.sha256(packet).hexdigest()))
    rows=[]
    for family in ('both',*FAMILIES):
        for b in BUDGETS:
            for arm in ARMS:
                data=[a for a in records if a['B']==b and a['arm']==arm and (family=='both' or family==a['family'])]
                z=dict(family=family,B=b,arm=arm,fields=len(data)//args.repeats,observations=len(data))
                for name in ('encode','decode','total'):
                    nums=np.array([a[name+'_ns'] for a in data],dtype=float)/1e6
                    q=np.percentile(nums,[25,50,75])
                    z.update({name+'_'+s+'_ms':float(v) for s,v in zip(('q25','median','q75'),q)})
                rows.append(z)
                if family=='both':
                    print(b,arm,' '.join(f"{z[t+'_median_ms']:.6f}" for t in ('encode','decode','total')),flush=True)
    save_csv(args.out/'timing_raw.csv.gz',records)
    save_csv(args.out/'timing_summary.csv',rows)
    (args.out/'timing.json').write_text(json.dumps(log,indent=2)+'\n',encoding='utf-8')

if __name__=='__main__':
    main()