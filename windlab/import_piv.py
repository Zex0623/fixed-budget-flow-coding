"""Prepare the measured Shang–Tu cylinder PIV plane without interpolating labels."""
from __future__ import annotations

from . import runtime

import hashlib
from pathlib import Path
import numpy as np

URL = "https://doi.org/10.5281/zenodo.20765567"
MD5 = "4cc876439c48f7970afa477ea17d217a"
# Locked after checking geometry and whether the first 500 frames are measured.
CROP_X = slice(8,40)
CROP_Y = slice(25,49)
BLOCKS = (
    ("train","train",0,3000),
    ("validation","val",3400,4400),
    ("test_early","test",5000,6500),
    ("test_late","test",7000,8000),
)


def prepare_cylinder(source, output):
    from scipy.io import loadmat, whosmat

    source=runtime.resolve(source)
    output=runtime.resolve(output)
    if not output.is_relative_to(runtime.ROOT):
        raise ValueError("Store processed PIV arrays in this project")
    manifest=output/"manifest.json"
    if manifest.exists():
        from .data import WindData
        WindData(manifest)
        return manifest
    with source.open("rb") as stream:
        if hashlib.file_digest(stream,"md5").hexdigest()!=MD5:
            raise ValueError("Shang–Tu official PIV file checksum mismatch")
    variables={name:shape for name,shape,_ in whosmat(source)}
    if variables!={"u":(135,80,8000),"v":(135,80,8000),"x":(135,80),"y":(135,80)}:
        raise ValueError("Unexpected PIV array schema")
    grid=loadmat(source,variable_names=["x","y"])
    x=grid["x"][CROP_X,CROP_Y][::-1,0].copy()
    y=grid["y"][CROP_X,CROP_Y][0,:].copy()
    if not (np.allclose(grid["x"],grid["x"][:,0:1]) and np.allclose(grid["y"],grid["y"][0:1,:])):
        raise ValueError("Non-rectilinear coordinates")
    dx,dy=float(np.mean(np.diff(x))),float(np.mean(np.diff(y)))
    if min(dx,dy)<=0 or not np.allclose(np.diff(x),dx,atol=2e-8,rtol=0) or not np.allclose(np.diff(y),dy,atol=2e-8,rtol=0):
        raise ValueError("Incorrect PIV axis orientation or grid spacing")
    output.mkdir(parents=True,exist_ok=True)
    temporary={}
    for case,split,start,stop in BLOCKS:
        p=output/f"{case}.incomplete.npy"
        temporary[case]=p
        array=np.lib.format.open_memmap(p,mode="w+",dtype="float32",shape=(stop-start,2,len(y),len(x)))
        del array
    # Only one source component (about 660 MiB uncompressed) is loaded at a time.
    for component,name in enumerate(("u","v")):
        values=loadmat(source,variable_names=[name],verify_compressed_data_integrity=True)[name]
        for case,split,start,stop in BLOCKS:
            p=temporary[case]
            array=np.lib.format.open_memmap(p,mode="r+")
            array[:,component]=values[CROP_X,CROP_Y,start:stop][::-1].transpose(2,1,0)
            array.flush()
            del array
        del values
    segments=[]
    for case,split,start,stop in BLOCKS:
        path=output/f"{case}.npy"
        array=np.load(temporary[case],mmap_mode="r")
        if not np.isfinite(array).all() or np.any(np.all(array==0,axis=(0,1))):
            raise ValueError("This preset expects a finite crop with no permanently masked PIV node")
        del array
        temporary[case].replace(path)
        segments.append({"path":path.name,"case_id":case,"group_id":"piv_cylinder_same_acquisition",
                         "split":split,"start":0,"stop":stop-start,"time_origin":start*.05,
                         "sha256":runtime.sha256(path),"original_frame_range_half_open":[start,stop]})
    spec={
        "schema_version":1,"dataset_id":"shang_tu_measured_piv_cylinder","source_kind":"measurement",
        "source_description":"Time-resolved two-component PIV in the mid-span plane of finite cylinder flow in a water channel, Re=413.",
        "source_url":URL,"license_metadata_url":"https://zenodo.org/records/20765567",
        "source_files":[{"name":source.name,"publisher_md5":MD5,"sha256":runtime.sha256(source),"bytes":source.stat().st_size}],
        "spatial_shape":[len(y),len(x)],"channels":2,"spacing":[dy,dx],"dt":.05,"geometry":"slice","incompressible":False,
        "units":{"length":"m","time":"s","velocity":"m/s"},"coordinate_origin_yx":[float(y[0]),float(x[0])],
        "coordinates_yx":[y.tolist(),x.tolist()],"original_crop_xy_half_open":[[CROP_X.start,CROP_X.stop],[CROP_Y.start,CROP_Y.stop]],
        "split_policy":"chronological_blocks","minimum_split_gap_s":15,"segments":segments,
        "measurement_scope":"External measured modality separately fitted on its training blocks. No planar divergence term or flight planning applied.",
    }
    runtime.write_json(manifest,spec)
    from .data import WindData
    WindData(manifest)
    return manifest

