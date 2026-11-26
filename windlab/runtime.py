"""Configure writable paths before loading scientific libraries."""
from pathlib import Path
import hashlib
import json
import os
import sys

ROOT = Path(__file__).resolve().parents[1]


def configure():
    sys.dont_write_bytecode = True
    for key, sub in {'TEMP': 'tmp', 'TMP': 'tmp', 'TMPDIR': 'tmp',
                     'MPLCONFIGDIR': 'matplotlib', 'XDG_CACHE_HOME': 'cache',
                     'TORCH_HOME': 'torch', 'HF_HOME': 'huggingface',
                     'PIP_CACHE_DIR': 'pip', 'NUMBA_CACHE_DIR': 'numba',
                     'CUDA_CACHE_PATH':'cuda','TRITON_CACHE_DIR':'triton',
                     'TORCHINDUCTOR_CACHE_DIR':'inductor','UV_CACHE_DIR':'uv'}.items():
        path = ROOT / '.runtime' / sub
        path.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(path)
    os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
    os.environ.setdefault('OMP_NUM_THREADS', '2')
    os.environ.setdefault('MKL_NUM_THREADS', '2')
    os.environ.setdefault('OPENBLAS_NUM_THREADS', '2')


def resolve(path):
    p = Path(path).expanduser()
    return p.resolve() if p.is_absolute() else (ROOT / p).resolve()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


configure()
