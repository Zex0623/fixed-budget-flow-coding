"""Companion study. No network access is needed when using the attached inputs."""
import os,sys,subprocess as sp,hashlib,json,shutil,zipfile,argparse
from pathlib import Path
here=Path(__file__).resolve().parent
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
arg=argparse.ArgumentParser(description=__doc__)
arg.add_argument('stage',choices=['verify','tables','full'])
arg.add_argument('--release',type=Path,help='complete outer v1.1.0 ZIP, required for full')
arg.add_argument('--work',type=Path,default=here.parent/'recomputed')
arg.add_argument('--scientific',action='store_true',help='also run external libraries in full replay')
args=arg.parse_args()
manifest=json.loads((here/'manifest.json').read_text('utf8'))
for n,h in manifest.items():
    if sha(here/n)!=h:raise ValueError('SHA-256 mismatch: '+n)
print('Verified',len(manifest),'files.',flush=True)
if args.stage=='verify':sys.exit()
work=args.work.resolve()
if work.is_relative_to(here):raise ValueError('Choose a directory outside this package.')
if not __debug__:raise ValueError('Use normal Python with assertions enabled.')
cache=work/'cache'
cache.mkdir(exist_ok=True,parents=True)
for key in ('TEMP','TMP','TMPDIR','MPLCONFIGDIR','XDG_CACHE_HOME','TORCH_HOME','PIP_CACHE_DIR','HF_HOME','NUMBA_CACHE_DIR','CUDA_CACHE_PATH','TRITON_CACHE_DIR','TORCHINDUCTOR_CACHE_DIR'):
    os.environ[key]=str(cache)
os.environ.update(OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',PYTHONUTF8='1')
for name in ['multi','followup','scientific','timing']:
    shutil.copytree(here/name,work/name,dirs_exist_ok=True)
def run(n,*extra):
    path=work/n
    print('Running',n,flush=True)
    sp.run([sys.executable,'-B',str(path),*map(str,extra)],cwd=path.parent,check=True)
def compare(n):
    import pandas as pd
    a,b=(pd.read_csv(p/n) for p in (here,work))
    pd.testing.assert_frame_equal(a,b,check_exact=False,check_dtype=False,rtol=2e-5,atol=2e-9)
    print('Matched',n,len(a),'rows',flush=True)
if args.stage=='full':
    if not args.release or sha(args.release)!='e2645cccceaf1864c9df5e88f4b83c44aec2ffe9f6b26a7e4292598cc1c4839a':
        raise ValueError('Supply the unmodified v1.1.0 release asset')
    release=args.release.resolve()
    with zipfile.ZipFile(release) as arc:
        for n in arc.namelist():
            if n.startswith(('base/','adaptive/','inputs/')):
                assert (work/n).resolve().is_relative_to(work)
                arc.extract(n,work)
    raw=work/'raw'
    shutil.copytree(here/'crops',raw,dirs_exist_ok=True)
    multi=['--adaptive',work/'adaptive','--work',raw]
    run('multi/make_multi.py','--release',release,*multi)
    run('multi/pack_multi.py',*multi)
    run('multi/summary_multi.py')
    run('multi/check_multi.py',*multi)
    os.environ['MULTI_DIR']=str(raw)
    os.environ.pop('CASES',None)
    common=[work/'base/WindField_Code_Data_Results.zip','--piv',work/'inputs','--other',work/'inputs','--fresh',work/'adaptive/fresh/poseidon.npz']
    run('followup/experiment.py',*common)
    run('followup/seed_followup.py',*common)
    run('followup/check_sampling.py',release)
    run('followup/figure1.py',raw/'additional.npz',work)
    for name in ['original','additional','poseidon','external','source','seed_windows']:
        compare('followup/results/'+name+'.csv.gz')
    if args.scientific:
        for name in ['run_scientific','run_sensitivity','run_axes']:
            run('scientific/'+name+'.py',release)
        run('scientific/analyse.py')
        run('scientific/run_heldout.py',raw/'additional.npz','--followup',work/'followup')
        compare('scientific/results/heldout_summary.csv')
run('multi/summary_multi.py')
run('followup/summarize.py')
for n in ['multi/comparisons.csv','followup/results/summary.csv','followup/results/contrasts.csv']:
    compare(n)
run('followup/model.py',here/'example.npz')
print('Completed in',work)
