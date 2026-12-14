"""Run from the extracted v1.5.0 release attachment with 64-bit Python 3.12."""
from pathlib import Path
import argparse
import hashlib
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parent
PRIOR = ROOT / 'prior' / 'v1.1.0' / 'WindField_Code_Data_Results.zip'


def check():
    files = (ROOT / 'SHA256SUMS.txt').read_text(encoding='utf-8').splitlines()
    for row in files:
        digest, name = row.split('  ', 1)
        path = (ROOT / name).resolve()
        if not path.is_relative_to(ROOT):
            raise ValueError(name)
        with path.open('rb') as f:
            if hashlib.file_digest(f, 'sha256').hexdigest() != digest:
                raise ValueError('Checksum mismatch: ' + name)
    with zipfile.ZipFile(PRIOR) as z:
        rows = z.read('SHA256SUMS.txt').decode('utf-8-sig').splitlines()
        for row in rows:
            digest, name = row.split('  ', 1)
            with z.open(name) as f:
                if hashlib.file_digest(f, 'sha256').hexdigest() != digest:
                    raise ValueError('Invalid prior file: ' + name)
    print(f'Checked {len(files)} files and {len(rows)} embedded files.', flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('action', choices=['verify', 'example', 'tables', 'full', 'fidelity'])
    ap.add_argument('--work', type=Path, default=ROOT.parent / 'windfield-rerun')
    ap.add_argument('--scientific', action='store_true',
                    help='run ZFP, SZ3 and SPERR comparisons in full mode')
    args = ap.parse_args()
    if not __debug__:
        ap.error('Use normal Python with numerical assertions enabled.')
    if args.scientific and args.action != 'full':
        ap.error('--scientific requires full')
    check()
    if args.action == 'fidelity':
        output = args.work.resolve()
        if output.is_relative_to(ROOT) or ROOT.is_relative_to(output) or (output.exists() and any(output.iterdir())):
            ap.error('Use a new directory outside the extracted package.')
        data = ROOT / 'physical_fidelity'
        def run(script, *argv):
            print('Running', script, flush=True)
            subprocess.run([sys.executable, '-B', str(data / script), *map(str, argv)], cwd=ROOT, check=True)
        run('verify.py')
        run('calibration/calibrate.py', ROOT, '--scratch', output/'validation', '--output', output/'calibration')
        run('prepare.py', ROOT, output/'replay')
        run('evaluate.py', output/'replay', output/'results', '--validation', output/'calibration/calibrated_pairs.csv')
        run('analyze.py', output/'results')
        run('verify.py', '--compare', output/'results')
        run('figure12.py', output/'plots', '--results', output/'results')
        print('Physical fidelity replay complete.', output, flush=True)
        return
    if args.action == 'verify':
        subprocess.run([sys.executable, '-B', str(ROOT/'physical_fidelity/verify.py')], check=True)
    study = ROOT / 'supplement'
    if args.action == 'example':
        call = ['followup/model.py', 'example.npz']
    else:
        call = ['replay.py', args.action]
        if args.action != 'verify':
            output = args.work.resolve()
            if output.is_relative_to(ROOT) or ROOT.is_relative_to(output):
                ap.error('Use a separate directory outside the extracted package.')
            if output.exists() and any(output.iterdir()):
                ap.error('Choose an empty work directory.')
            call += ['--work', str(output)]
        if args.action == 'full':
            call += ['--release', str(PRIOR)]
            if args.scientific:
                call.append('--scientific')
    subprocess.run([sys.executable, '-B', *call], cwd=study, check=True)
    if args.action in ('tables', 'full'):
        command = [sys.executable, '-B', str(ROOT / 'analysis' / 'replay.py'),
                   '--work', str(output / 'analysis')]
        if args.scientific:
            command.extend(['--raw', str(output / 'raw')])
        subprocess.run(command, cwd=ROOT, check=True)
        subprocess.run([sys.executable, '-B', str(ROOT / 'analysis' / 'allocation_checks.py'),
                        '--work', str(output / 'controls')], cwd=ROOT, check=True)


if __name__ == '__main__':
    main()
