"""Streaming importer for official nbl_windfarm multi-time HDF5 cutouts.

The complete velocity volume (three components) is required. An XY slice must
not be passed off as a 2-D incompressible flow. No spatial/time random splitting
is performed here: the user supplies three disjoint chronological blocks.
"""
from . import runtime
from pathlib import Path
import re
import numpy as np


def _scan(path, h5py):
    with h5py.File(path, 'r') as f:
        dataset_name = f.attrs.get('dataset', '')
        if isinstance(dataset_name, bytes):
            dataset_name = dataset_name.decode()
        if str(dataset_name) != 'nbl_windfarm':
            raise ValueError(f'{path}: metadata is for {dataset_name}, not nbl_windfarm.')
        coords, variables = {}, []
        def visitor(name, obj):
            if not isinstance(obj, h5py.Dataset):
                return
            key = name.split('/')[-1]
            match = re.fullmatch(r'velocity_(\d+)', key)
            if match:
                variables.append((int(match.group(1)), name, tuple(obj.shape)))
            if key in ('xcoor', 'ycoor', 'zcoor'):
                if key in coords:
                    raise ValueError(f'{path}: ambiguous coordinate {key}.')
                coords[key] = np.asarray(obj, dtype=np.float64)
        f.visititems(visitor)
        if not variables or len(coords) != 3:
            raise ValueError(f'{path}: requires velocity_#### and xcoor/ycoor/zcoor. See docs/数据下载指南.txt.')
        if any(key not in f.attrs for key in ('t_start','t_end','t_step')):
            raise ValueError(f'{path}: missing official temporal metadata.')
        start,stop,step=(int(f.attrs[k]) for k in ('t_start','t_end','t_step'))
        if step != 1 or start > stop or sorted(i for i,_,_ in variables) != list(range(start,stop+1,step)):
            raise ValueError(f'{path}: time attributes do not match velocity frame keys.')
        expected = (len(coords['zcoor']), len(coords['ycoor']), len(coords['xcoor']), 3)
        if min(expected[:3]) < 4 or any(shape != expected for _, _, shape in variables):
            raise ValueError(f'{path}: requires full volume [z,y,x,3], minimum 4 nodes per axis; expected {expected}.')
        for key, step in [('zcoor', 5.), ('ycoor', 19.6875), ('xcoor', 18.375)]:
            c = coords[key]
            ideal = c[0] + np.arange(len(c))*step
            if not np.allclose(c, ideal, rtol=0, atol=.003):
                raise ValueError(f'{path}: unexpected {key} spacing. Use spatial stride 1 for this preset.')
        return coords, variables, bool(dataset_name)


def prepare_jhtdb(raw, output, min_gap_seconds=5.):
    try:
        import h5py
    except ImportError as e:
        raise RuntimeError('HDF5 import needs h5py: install requirements-data.txt in the project environment.') from e
    raw, output = runtime.resolve(raw), runtime.resolve(output)
    if (output/'manifest.json').exists():
        raise FileExistsError('Prepared manifest already exists. Use a new output directory to preserve evidence.')
    specs, coordinates, seen_times = {}, None, set()
    source_files = []
    for split in ('train', 'val', 'test'):
        files = sorted(set((raw/split).glob('*.h5')) | set((raw/split).glob('*.hdf5')) | set((raw/split).glob('*.nc')))
        if not files:
            raise ValueError(f'No HDF5 cutouts in {raw/split}. Download all three disjoint blocks first.')
        records = []
        for path in files:
            coords, variables, has_metadata = _scan(path, h5py)
            if coordinates is None:
                coordinates = coords
            if any(v.shape != coordinates[k].shape or not np.allclose(v, coordinates[k], rtol=0, atol=.003) for k,v in coords.items()):
                raise ValueError('All splits/chunks must cover the exact same spatial grid.')
            source_files.append({'path': str(path.relative_to(raw)), 'sha256': runtime.sha256(path),
                                 'bytes': path.stat().st_size, 'dataset_metadata_present': has_metadata})
            for index, key, shape in variables:
                if not 1 <= index <= 7197 or index in seen_times:
                    raise ValueError(f'Duplicate, overlapping or out-of-range time index {index}.')
                seen_times.add(index)
                records.append((index, path, key))
        records.sort(key=lambda x:x[0])
        indices = np.asarray([r[0] for r in records])
        if len(indices) < 10 or not np.all(np.diff(indices) == 1):
            raise ValueError(f'{split}: need at least 10 complete consecutive frames, temporal stride 1.')
        specs[split] = records
    for first, second in [('train','val'), ('val','test')]:
        gap = .5*(specs[second][0][0]-specs[first][-1][0])
        if gap < min_gap_seconds:
            raise ValueError('Chronological order/gap invalid; do not interleave or shuffle source frames.')
    output.mkdir(parents=True, exist_ok=True)
    spatial_shape = [len(coordinates[k]) for k in ('zcoor','ycoor','xcoor')]
    segments = []
    for split, records in specs.items():
        dest = output/f'{split}.npy'
        array = np.lib.format.open_memmap(dest, mode='w+', dtype=np.float32, shape=(len(records), 3, *spatial_shape))
        handle, current_path = None, None
        try:
            for i, (index,path,key) in enumerate(records):
                if path != current_path:
                    if handle is not None:
                        handle.close()
                    handle, current_path = h5py.File(path, 'r'), path
                field = np.asarray(handle[key], dtype=np.float32)
                if not np.isfinite(field).all() or np.any(field == np.float32(-999.9)):
                    raise ValueError(f'{path}/{key}: missing/nonfinite wind is not supported silently.')
                array[i] = np.moveaxis(field, -1, 0)
            array.flush()
        finally:
            if handle is not None:
                handle.close()
            del array
        segments.append({'path': dest.name, 'case_id': f'nbl_{split}', 'group_id': 'nbl_windfarm_same_LES_run',
                         'split': split, 'start': 0, 'stop': len(records),
                         'time_origin': .5*(records[0][0]-1), 'sha256': runtime.sha256(dest)})
    manifest = output/'manifest.json'
    runtime.write_json(manifest, {'schema_version':1,'dataset_id':'jhtdb_nbl_windfarm_cutout',
        'source_kind':'LES','source_description':'Public wind-farm LES; simulation, not field measurement. Same LES run in three separated chronological blocks.',
        'source_url':'https://turbulence.idies.jhu.edu/datasets/windfarms/neutralWindfarm',
        'spatial_shape':spatial_shape,'channels':3,'spacing':[5.,19.6875,18.375],'dt':.5,
        'geometry':'volume','incompressible':True,'units':{'length':'m','time':'s','velocity':'m/s'},
        'coordinate_origin_zyx':[float(coordinates[k][0]) for k in ('zcoor','ycoor','xcoor')],
        'split_policy':'chronological_blocks','minimum_split_gap_s':float(min_gap_seconds),
        'independence_warning':'Time windows and spatial cells from one LES run are correlated, not independent wind realizations. Use contiguous time-block uncertainty; seek additional runs for external generalization.',
        'segments':segments,'source_files':source_files})
    from .data import WindData
    WindData(manifest)
    return manifest
