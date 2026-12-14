"""Choose frozen (mode count, amplitude bits) pairs on original validation histories.
Run with the extracted v1.5.0 root or the original v1.4.0 attachment. The three binnings are those of Table 1.
Only the six observed velocity fields enter forecast formation. No forecast verification
targets are used. The loss compares each decoded packet to its own uncompressed forecast.
"""
import argparse
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import sys
import zipfile

REGISTRY = {
    "awesco_c0": ("data/awesco/local.json", "model_awesco", [(420,484),(516,548),(548,596)], 4, 30),
    "palm_1d_lsm": ("data/palm_les/manifest.json", "supplement/model_palm", [(320,404)], 4, 19),
    "piv_cylinder_same_acquisition": ("data/piv_cylinder/grid/manifest.json", "model_piv", [(3400,4400)], 8, 124),
}
RELEASE_HASH = "297633d403371c96d36e4d86f50e2a4d3b30248af26a9635dca64bf766ccc28a"
BUDGETS = (160, 288, 544)

def safe_extract(z, names, root):
    for name in names:
        dst = (root / name).resolve()
        if not dst.is_relative_to(root):
            raise ValueError(name)
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(z.read(name))

def load_zip(member, parent):
    return zipfile.ZipFile(io.BytesIO(parent.read(member)))

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path, help="Extracted v1.5.0 directory or original v1.4.0 ZIP")
    p.add_argument("--scratch", type=Path, required=True, help="new working directory")
    p.add_argument("--output", type=Path, required=True, help="output directory")
    args = p.parse_args()
    root = args.scratch.resolve()
    args.output.mkdir(exist_ok=True,parents=True)
    root.mkdir(parents=True,exist_ok=True)
    if any(root.iterdir()):
        raise ValueError("Specify an empty scratch directory")
    if not __debug__:
        raise ValueError("Python assertions must remain enabled")
    for v in ("TEMP","TMP","TMPDIR","MPLCONFIGDIR","XDG_CACHE_HOME","PIP_CACHE_DIR","PYTHONPYCACHEPREFIX",
              "UV_CACHE_DIR","TORCH_HOME","HF_HOME","TORCHINDUCTOR_CACHE_DIR","NUMBA_CACHE_DIR",
              "CUDA_CACHE_PATH","TRITON_CACHE_DIR"):
        os.environ[v] = str(root)
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[v] = "1"
    sys.dont_write_bytecode = True
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    from study_inputs import inputs as open_inputs
    with open_inputs(args.archive) as v14:
        safe_extract(v14, ["supplement/followup/" + n for n in ("precision.py","adaptive_codec.py","enum_codec.py")], root)
        with load_zip("prior/v1.1.0/WindField_Code_Data_Results.zip",v14) as v11:
            z = load_zip("base/WindField_Code_Data_Results.zip",v11)
    packages = tuple("study/20261123/"+spec[1]+"/" for spec in REGISTRY.values())
    safe_extract(z, [n for n in z.namelist() if n.startswith(packages)
                     or (n.startswith("windlab/") and n.endswith(".py"))
                     or n=="scripts/run_codec_control.py"], root)
    sys.path[:0]=[str(root/"scripts"),str(root/"supplement/followup"),str(root)]
    from run_codec_control import read_frozen, dense_forecast, seed_everything
    from precision import PrecisionCodec
    import numpy as np
    import torch
    seed_everything(11,threads=2)
    summaries=[]
    winners=[]
    inputs=[]
    with torch.inference_mode(), (args.output/"validation_packets.csv").open("w",newline="",encoding="utf8") as fp:
        output=csv.writer(fp,lineterminator="\n")
        output.writerow(("flow","case","window","forecast_frame","B","m","p","K","weighted_mse","velocity_unit"))
        for flow,(manifest,model_path,ranges,stride,n) in REGISTRY.items():
            model,config,norm,_,signature=read_frozen(root/"study/20261123"/model_path)
            assert config["history"]==6 and config["horizon"]==4 and config["seed"]==11
            assert config["eval_stride"]==stride and not config.get("max_val_windows")
            assert norm["fitted_split"]=="train"
            spec=json.loads(z.read(manifest))
            assert norm["manifest_sha256"]==hashlib.sha256(z.read(manifest)).hexdigest()
            segments=[s for s in spec["segments"] if s["split"]=="val"]
            assert len(segments)==len(ranges)
            scale=float(norm["scale"])
            mean=np.array(norm["mean"],dtype="f4").reshape(-1,*([1]*len(spec["spatial_shape"])))
            factor=1000 if flow=="piv_cylinder_same_acquisition" else 1
            unit="mm/s" if factor==1000 else "m/s"
            histories=[]
            meta=[]
            for seg,(start,stop) in zip(segments,ranges):
                assert round(seg["time_origin"]/spec["dt"])==start
                assert seg["start"]==0 and seg["stop"]==stop-start
                path=manifest.rsplit("/",1)[0]+"/"+seg["path"]
                data=z.read(path)
                assert hashlib.sha256(data).hexdigest()==seg["sha256"]
                frames=np.load(io.BytesIO(data),allow_pickle=False)
                assert len(frames)==stop-start
                for t in range(seg["start"],seg["stop"]-6-4+1,stride):
                    x=frames[t:t+6].astype("f4")
                    histories.append((x-mean)/scale)
                    meta.append((seg["case_id"],start+t+5))
                inputs.append({"flow":flow,"model_sha256":signature,"path":path,"sha256":seg["sha256"],
                               "start":start,"stop":stop,"stride":stride})
            assert len(meta)==n
            root_weight=model.spatial_weight.numpy()
            weight=root_weight.astype(float)**2
            observations=torch.from_numpy(np.stack(histories))
            losses={}
            codec=None
            for i in range(0,n,6):
                predictions=dense_forecast(model,observations[i:i+6]).numpy()
                for local,F in enumerate(predictions):
                    if codec is None:
                        codec=PrecisionCodec(F.shape,root_weight)
                    assert np.isfinite(F).all()
                    pool=codec.candidates(F)
                    assert len(pool)==60
                    case,issue=meta[i+local]
                    F64=F.astype(float)
                    for key,candidate in pool.items():
                        B,m,bits=key
                        packet=codec.pack(key,candidate)
                        assert len(packet)==B
                        recon=codec.decode(packet).astype(float)
                        err=(recon-F64)*(scale*factor)
                        loss=float((weight*(err*err)).mean()/weight.mean())
                        assert math.isfinite(loss)
                        losses.setdefault(key,[]).append(loss)
                        output.writerow((flow,case,i+local,issue,B,m,bits,len(candidate[1]),loss,unit))
            for B in BUDGETS:
                records=[]
                for (b,m,bits),values in sorted(losses.items()):
                    if b!=B:continue
                    assert len(values)==n
                    mse=math.fsum(values)/n
                    records.append((flow,B,m,bits,n,mse,math.sqrt(mse),unit))
                assert len(records)==20
                best=min(records,key=lambda row:(row[5],-row[2],-row[3]))
                print(best,flush=True)
                summaries.extend(records)
                winners.append(best)
    z.close()
    for filename,rows in [("validation_summary.csv",summaries),("calibrated_pairs.csv",winners)]:
        with (args.output/filename).open("w",newline="",encoding="utf8") as f:
            wr=csv.writer(f,lineterminator="\n")
            wr.writerow(("flow","B","m","p","windows","weighted_mse","weighted_rmse","velocity_unit"))
            wr.writerows(rows)
    (args.output/"validation_inputs.json").write_text(json.dumps(
        {"archive_sha256":RELEASE_HASH,"predictor_seed":11,"numpy":np.__version__,"torch":torch.__version__,
         "fit_metric":"mean weighted coding MSE against each uncompressed forecast",
         "tie_break":"larger mode count, then larger amplitude precision","inputs":inputs},
        indent=2)+"\n",encoding="utf8")
if __name__=="__main__":
    main()
