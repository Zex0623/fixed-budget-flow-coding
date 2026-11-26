"""python -m windlab: one entry point for preparation, fitting and evaluation."""
from . import runtime
import argparse
import json
import sys


def main():
    for stream in (sys.stdout,sys.stderr):
        if hasattr(stream,'reconfigure'):
            stream.reconfigure(encoding='utf-8')
    p=argparse.ArgumentParser(description='WindLab V3: portable wind forecast/codec research runner')
    sub=p.add_subparsers(dest='command',required=True)
    d=sub.add_parser('prepare-demo');d.add_argument('--output',default='data/demo_final');d.add_argument('--ndim',type=int,choices=[2,3],default=2);d.add_argument('--grid',type=int,default=16);d.add_argument('--seed',type=int,default=20261009)
    j=sub.add_parser('prepare-jhtdb');j.add_argument('--raw',default='data/raw/jhtdb');j.add_argument('--output',default='data/jhtdb_nbl')
    piv=sub.add_parser('prepare-piv');piv.add_argument('--source',default='data/piv_cylinder/cylinder_vel.mat');piv.add_argument('--output',default='data/piv_cylinder/grid')
    check=sub.add_parser('check-data');check.add_argument('--manifest',required=True)
    for command in ('train','suite'):
        item=sub.add_parser(command);item.add_argument('--config',required=True);item.add_argument('--device',choices=['cpu','cuda','auto']);item.add_argument('--resume',action='store_true')
        if command=='suite':
            item.add_argument('--train-only',action='store_true',help='Select on validation without running test prediction.')
    e=sub.add_parser('evaluate');e.add_argument('--run',required=True);e.add_argument('--device',choices=['cpu','cuda','auto']);e.add_argument('--external')
    export=sub.add_parser('export');export.add_argument('--run',required=True);export.add_argument('--output',required=True)
    selected=sub.add_parser('export-selected');selected.add_argument('--suite',required=True);selected.add_argument('--output',required=True)
    infer=sub.add_parser('infer');infer.add_argument('--run',required=True);infer.add_argument('--input',required=True);infer.add_argument('--output',required=True);infer.add_argument('--device',choices=['cpu','cuda','auto'])
    args=p.parse_args()
    if args.command=='prepare-demo':
        from .data import prepare_demo
        value={'manifest':str(prepare_demo(args.output,seed=args.seed,ndim=args.ndim,grid=args.grid))}
    elif args.command=='prepare-jhtdb':
        from .import_jhtdb import prepare_jhtdb
        value={'manifest':str(prepare_jhtdb(args.raw,args.output))}
    elif args.command=='prepare-piv':
        from .import_piv import prepare_cylinder
        value={'manifest':str(prepare_cylinder(args.source,args.output))}
    elif args.command=='check-data':
        from .data import WindData
        data=WindData(args.manifest)
        value={'manifest':str(data.path),'source_kind':data.spec['source_kind'],'spatial_shape':data.shape,
               'channels':data.channels,'spacing':data.spacing,'dt':data.dt,'segments':len(data.segments),
               'split_policy':data.spec['split_policy'],'hashes_valid':True}
    else:
        from . import engine
        if args.command in ('train','suite'):
            config=engine.load_config(args.config)
            value=(engine.suite(config,args.device,args.resume,train_only=args.train_only)
                   if args.command=='suite' else engine.train(config,args.device,args.resume))
        elif args.command=='evaluate':
            value=engine.evaluate(args.run,args.device,external_manifest=args.external)
        elif args.command=='export':
            value={'export':str(engine.export_run(args.run,args.output))}
        elif args.command=='export-selected':
            value={'export':str(engine.export_selected(args.suite,args.output))}
        else:
            value=engine.infer(args.run,args.input,args.output,args.device)
    print(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False))


if __name__=='__main__':
    main()
