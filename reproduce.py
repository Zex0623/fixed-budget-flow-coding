"""Offline replay of the v1.1.0 packet experiments. Run from an extracted release."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parent
BASE = ROOT / 'base' / 'WindField_Code_Data_Results.zip'
REF = ROOT / 'adaptive'
IN = ROOT / 'inputs'
BASE_DIGEST = 'c2317f2c86601f3a80c7c987cf0e78e24e38f004fd265b26023fe661cc1fa7e2'

def verify():
    paths = set()
    for line in (ROOT/'SHA256SUMS.txt').read_text('utf-8').splitlines():
        expected, name = line.split('  ',1)
        path = (ROOT/name).resolve()
        if not path.is_relative_to(ROOT) or path in paths:
            raise ValueError(name)
        paths.add(path)
        with path.open('rb') as fd:
            if hashlib.file_digest(fd, 'sha256').hexdigest()!=expected:
                raise ValueError('SHA-256 mismatch: '+name)
    with zipfile.ZipFile(BASE) as z:
        hashes=json.loads(z.read('SHA256SUMS.json'))
        if set(z.namelist()) != set(hashes) | {'SHA256SUMS.json'}:
            raise ValueError('Unexpected v1.0.2 file list')
        for name, digest in hashes.items():
            if hashlib.sha256(z.read(name)).hexdigest()!=digest:
                raise ValueError('Invalid base component: '+name)
    print(f'Verified {len(paths)} package files and {len(hashes)} nested files.',flush=True)

def compare(produced, reference):
    import pandas as pd
    def read(file):
        return pd.read_csv(file,low_memory=False)
    left,right=read(produced),read(reference)
    pd.testing.assert_frame_equal(left,right,check_exact=False,check_dtype=False,
                                  rtol=2e-5,atol=2e-9)
    print('Matched', reference.name, len(right), 'rows',flush=True)

def replay(action, work):
    if not __debug__:
        raise ValueError('Keep Python assertions enabled.')
    work=work.resolve()
    if work==ROOT or any(work.is_relative_to(ROOT/f) for f in ('adaptive','planning','inputs','base')):
        raise ValueError('Choose a separate working folder.')
    study=work/'adaptive'
    cache=work/'cache'
    cache.mkdir(exist_ok=True,parents=True)
    for k in ('TEMP','TMP','TMPDIR','MPLCONFIGDIR','TORCH_HOME','HF_HOME','XDG_CACHE_HOME',
              'PIP_CACHE_DIR','TORCHINDUCTOR_CACHE_DIR','CUDA_CACHE_PATH','NUMBA_CACHE_DIR','TRITON_CACHE_DIR'):
        os.environ[k]=str(cache)
    os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
                      PYTHONDONTWRITEBYTECODE='1',PYTHONUTF8='1')
    with BASE.open('rb') as fd:
        if hashlib.file_digest(fd,'sha256').hexdigest()!=BASE_DIGEST:
            raise ValueError('The inner v1.0.2 archive was changed.')
    def run(*args):
        print('Running',*args,flush=True)
        subprocess.run([sys.executable,'-B',*map(str,args)],cwd=study,check=True)
    for src in REF.rglob('*.py'):
        dest=study/src.relative_to(REF)
        dest.parent.mkdir(exist_ok=True,parents=True)
        shutil.copyfile(src,dest)
    results=study/'results'
    results.mkdir(exist_ok=True)
    common=[BASE,'--piv',IN,'--other',IN,'--fresh',REF/'fresh/poseidon.npz']
    if action=='full':
        for extra in ([],['--rank'],['--part','scale']):
            run('run.py',*common,*extra)
        for src in sorted((REF/'results').glob('*.csv.gz')):
            compare(results/src.name,src)
        compare(results/'scale.csv',REF/'results/scale.csv')
        run('seeds/run_seeds.py',*common)
        for name in ('seed_windows.csv.gz','seed_summary.csv','seed_effects.csv','seed_ranges.csv'):
            compare(study/'seeds/results'/name,REF/'seeds/results'/name)
    else:
        for src in (REF/'results').glob('*.csv.gz'):
            shutil.copyfile(src,results/src.name)
    run('analyse.py')
    for name in ('summary','effects','decomposition','diagnostic','selected'):
        name+='.csv'
        compare(results/name,REF/'results'/name)
    for n in (10,11):
        run('figure/figure%d.py'%n)
        name='Figure_%d.csv'%n
        compare(study/'figure'/name,REF/'figure'/name)
    print('Replay completed:',study)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('verify','tables','full'))
    parser.add_argument('--work',type=Path,default=ROOT/'rerun')
    args=parser.parse_args()
    verify()
    if args.action!='verify':
        replay(args.action,args.work)
