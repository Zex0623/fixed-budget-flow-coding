"""Train/validate first, freeze, then evaluate. No test-based model selection."""
from . import runtime
from copy import deepcopy
from pathlib import Path
from time import perf_counter
import contextlib
import json
import math
import os
import random
import platform
import numpy as np
import torch
from torch.utils.data import DataLoader
from .data import WindData, Windows
from .model import WindForecastCodec
from .predictive_codec import PredictiveWindCodec
from .residual_model import ResidualWindForecastCodec
from .sparse_codec import SparseWindForecastCodec
from .physics import divergence_loss, divergence_and_mask

JOINT = {'predictive_joint', 'joint_static', 'joint_uniform', 'joint_energy',
         'joint_no_transport', 'joint_no_attention', 'joint_no_physics',
         'joint_no_roi', 'joint_advection', 'joint_persistence'}
SPARSE = {'sparse_forecast','sparse_static','sparse_persistence','sparse_advection',
          'sparse_no_calibration','sparse_no_transport','sparse_no_attention','sparse_no_physics',
          'sparse_no_roi','sparse_no_time'}
FIXED_JOINT = {'joint_static', 'joint_advection', 'joint_persistence',
               'sparse_static','sparse_persistence','sparse_advection'}
NEURAL = {'physics_transformer', 'no_attention', 'no_physics', 'no_roi', 'uniform_transformer'} | JOINT | SPARSE
LINEAR = {'pod_ridge', 'roi_pod_ridge', 'roi_pod_last', 'persistence'}


def device_for(request):
    if request not in ('cpu', 'cuda', 'auto'):
        raise ValueError('device must be cpu, cuda or auto')
    if request == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA explicitly required but unavailable. Run scripts/doctor.py --device cuda; no silent CPU fallback.')
    return torch.device('cuda' if request != 'cpu' and torch.cuda.is_available() else 'cpu')


def seed_everything(seed, threads=2):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(int(threads))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)


def load_config(path):
    config = runtime.read_json(runtime.resolve(path))
    for field in ('data', 'run_dir', 'history', 'horizon', 'method'):
        if field not in config:
            raise ValueError(f'Configuration missing {field}')
    if config['method'] not in NEURAL | LINEAR:
        raise ValueError(f'Unknown method {config["method"]}')
    return config


def _config_digest(config):
    import hashlib
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()


def _window_sets(data, config, norm, test=False):
    if test:
        return Windows(data, 'test', config['history'], config['horizon'], norm,
                       stride=config.get('eval_stride', 1), limit=config.get('max_test_windows'))
    return (Windows(data, 'train', config['history'], config['horizon'], norm,
                    stride=config.get('train_stride', 1), limit=config.get('max_train_windows')),
            Windows(data, 'val', config['history'], config['horizon'], norm,
                    stride=config.get('eval_stride', 1), limit=config.get('max_val_windows')))


def _mse(prediction, target, mask):
    # denominator counts all B,H,C elements and all valid spatial nodes.
    error = (prediction.float()-target.float()).square()
    return (error * mask).sum() / (mask.sum() * math.prod(error.shape[:3]))


def _weights(config):
    roi = float(config.get('roi_loss_weight', 1.))
    physics = float(config.get('physics_loss_weight', .05))
    if config['method'] in ('no_roi', 'uniform_transformer', 'joint_no_roi','sparse_no_roi'):
        roi = 0.
    if config['method'] in ('no_physics', 'uniform_transformer', 'joint_no_physics','sparse_no_physics'):
        physics = 0.
    return roi, physics


def _model(config, data):
    method=config['method']
    if method in SPARSE:
        return SparseWindForecastCodec(
            data.shape, channels=data.channels, history=int(config['history']), horizon=int(config['horizon']),
            latent_dim=int(config.get('latent_dim',16)), width=int(config.get('width',8)),
            temporal='none' if method=='sparse_no_attention' else 'transformer',
            quant_bits=int(config.get('quant_bits',32)), dt=data.dt, spacing=data.spacing,
            transport='off' if method=='sparse_no_transport' else config.get('transport','estimated'),
            predictor={'sparse_advection':'advection','sparse_persistence':'persistence'}.get(method,'mixture'),
            adaptive=method not in FIXED_JOINT, gate_fraction=float(config.get('gate_fraction',.25)),
            frequency_calibration=method!='sparse_no_calibration',
            roi_strength=0. if method=='sparse_no_roi' else float(config.get('roi_strength',.5)),
            temporal_transform=method!='sparse_no_time')
    if method in JOINT:
        return PredictiveWindCodec(
            data.shape, channels=data.channels, history=int(config['history']), horizon=int(config['horizon']),
            latent_dim=int(config.get('latent_dim',16)), width=int(config.get('width',8)),
            temporal='none' if method=='joint_no_attention' else 'transformer',
            quant_bits=int(config.get('quant_bits',32)), dt=data.dt, spacing=data.spacing,
            allocation={'joint_uniform':'uniform','joint_energy':'energy'}.get(method,config.get('allocation','skill')),
            transport='off' if method=='joint_no_transport' else config.get('transport','estimated'),
            predictor={'joint_advection':'advection','joint_persistence':'persistence'}.get(method,'mixture'),
            adaptive=method not in FIXED_JOINT, gate_fraction=float(config.get('gate_fraction',.25)))
    architecture=config.get('architecture','scratch')
    if architecture not in ('scratch','roi_residual'):
        raise ValueError('architecture must be scratch or roi_residual')
    cls=ResidualWindForecastCodec if architecture=='roi_residual' else WindForecastCodec
    extra={'residual_fraction':float(config.get('residual_fraction',.25))} if architecture=='roi_residual' else {}
    return cls(data.shape, channels=data.channels,
        history=int(config['history']), horizon=int(config['horizon']),
        latent_dim=int(config.get('latent_dim', 32)), width=int(config.get('width', 16)),
        temporal='none' if config['method'] == 'no_attention' else 'transformer',
        quant_bits=int(config.get('quant_bits', 32)),**extra)


def _restore_model(model_config):
    cls={'roi_residual':ResidualWindForecastCodec,'predictive_joint':PredictiveWindCodec,
         'sparse_forecast':SparseWindForecastCodec}.get(
        model_config.get('model_type'),WindForecastCodec)
    return cls(**model_config)


def _linear_type(method):
    from .baselines import PODRidge,PODLast,Persistence
    return {'persistence':Persistence,'roi_pod_last':PODLast}.get(method,PODRidge)


def _sync(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def _hardware(device):
    return {'device':str(device),'platform':platform.system(),'processor':platform.processor(),
            'torch_version':str(torch.__version__),
            'cuda_device':torch.cuda.get_device_name(device) if device.type=='cuda' else None}


def _validation(model, loader, mask, roi, select_roi_weight, device):
    global_mse,roi_mse=_validation_components(model,loader,mask,roi,device)
    return global_mse+select_roi_weight*roi_mse


def _validation_components(model, loader, mask, roi, device):
    model.eval()
    total_global, total_roi, n = 0., 0., 0
    with torch.inference_mode():
        for x,y in loader:
            x,y=x.to(device),y.to(device)
            pred=model(x)
            total_global+=float(_mse(pred,y,mask))*len(x)
            total_roi+=float(_mse(pred,y,roi))*len(x)
            n+=len(x)
    return total_global/n,total_roi/n


def _save_checkpoint(path, value):
    tmp=path.with_suffix('.tmp')
    torch.save(value,tmp)
    os.replace(tmp,path)


def _verify_inputs(run,config):
    frozen=runtime.read_json(run/'input_freeze.json')
    for path,digest in [(runtime.resolve(config['data']),frozen['data_manifest_sha256']),
                        (run/'normalization.json',frozen['normalization_sha256']),
                        (run/'roi.npy',frozen['roi_sha256'])]:
        if runtime.sha256(path)!=digest:
            raise ValueError(f'Frozen input changed: {path}. Use a fresh run for new data.')
    data=WindData(config['data'])  # also verifies the actual case-array hashes
    for key in ('fluid_mask','roi_mask'):
        if data.spec.get(key) and runtime.sha256(data.root/data.spec[key])!=frozen['mask_hashes'].get(key):
            raise ValueError(f'Frozen {key} changed.')
    return data


def train(config, device_override=None, resume=False):
    config=deepcopy(config)
    run=runtime.resolve(config['run_dir'])
    digest=_config_digest(config)
    if (run/'training_summary.json').exists():
        saved=runtime.read_json(run/'training_summary.json')
        if saved['config_digest'] != digest:
            raise ValueError('Run already contains a different experiment. Choose a new run_dir.')
        _verify_inputs(run,config)
        if runtime.sha256(run/saved['model_file'])!=saved['model_sha256']:
            raise ValueError('Completed checkpoint hash changed.')
        print(f'REUSE completed training {run.name}',flush=True)
        return saved
    run.mkdir(parents=True,exist_ok=True)
    if (run/'config.json').exists() and _config_digest(runtime.read_json(run/'config.json')) != digest:
        raise ValueError('Existing incomplete run uses a different config; use a fresh directory.')
    if (run/'last.pt').exists() and not resume:
        raise ValueError('Incomplete checkpoint exists; add --resume or select a new run_dir.')
    runtime.write_json(run/'config.json',config)
    seed_everything(int(config.get('seed',11)),config.get('cpu_threads',2))
    device=device_for(device_override or config.get('device','cpu'))
    if (run/'input_freeze.json').exists():
        data=_verify_inputs(run,config)
        norm=runtime.read_json(run/'normalization.json')
        roi_np=np.load(run/'roi.npy',allow_pickle=False)
    else:
        data=WindData(config['data'])
        norm=data.normalization()
        runtime.write_json(run/'normalization.json',norm)
        roi_np=data.roi(config.get('roi_fractions'))
        np.save(run/'roi.npy',roi_np,allow_pickle=False)
        runtime.write_json(run/'input_freeze.json',{'data_manifest_sha256':runtime.sha256(data.path),
            'normalization_sha256':runtime.sha256(run/'normalization.json'),'roi_sha256':runtime.sha256(run/'roi.npy'),
            'mask_hashes':{k:runtime.sha256(data.root/data.spec[k]) for k in ('fluid_mask','roi_mask') if data.spec.get(k)}})
    train_set,val_set=_window_sets(data,config,norm)
    runtime.write_json(run/'data_spec.json',{k:v for k,v in data.spec.items() if k not in ('segments','source_files')})
    started=perf_counter()
    common={'method':config['method'],'seed':config.get('seed',11),'config_digest':digest,
        'data_manifest_sha256':runtime.sha256(data.path),'source_kind':data.spec['source_kind'],
        'training_windows':len(train_set),'validation_windows':len(val_set),
        'selection_metric':'normalized global MSE + fixed selection_roi_weight * normalized ROI MSE',
        'selection_roi_weight':config.get('selection_roi_weight',1.),'device':str(device),
        'torch_version':str(torch.__version__),'numpy_version':np.__version__,
        'requested_device':str(device_override or config.get('device','cpu')),
        'training_time_scope':'Elapsed time of this invocation after dataset setup; resumed runs are explicitly marked.',
        'resumed':bool(resume),
        'test_used_for_training_or_selection':False}
    if config['method'] in LINEAR:
        common['compute_backend']='cpu_numpy_torch_pca'
        common['device']='cpu'
        linear_type=_linear_type(config['method'])
        x,y=train_set.arrays(config.get('baseline_max_windows',1024))
        vx,vy=val_set.arrays()
        if config['method']=='persistence':
            model=linear_type(config['history'],config['horizon']).fit(x,y)
        else:
            model=linear_type(config['history'],config['horizon'],rank=config.get('latent_dim',32),
                roi_weight=config.get('roi_loss_weight',1.) if config['method'] in ('roi_pod_ridge','roi_pod_last') else 0.,
                ridge_alpha=config.get('ridge_alpha',.01),quant_bits=config.get('quant_bits',32),seed=config.get('seed',11)).fit(x,y,roi=roi_np)
        pred,code=model.predict(vx)
        error=(pred-vy)**2
        score=float(error[...,data.mask].mean()+config.get('selection_roi_weight',1.)*error[...,roi_np.astype(bool)].mean())
        model.save(run/'model.npz')
        common.update(best_epoch=None,best_validation_score=score,training_seconds=perf_counter()-started,
                      best_validation_global_rmse=float(np.sqrt(error[...,data.mask].mean())*norm['scale']),
                      best_validation_roi_rmse=float(np.sqrt(error[...,roi_np.astype(bool)].mean())*norm['scale']),
                      baseline_fit_windows=len(x),model_file='model.npz',model_sha256=runtime.sha256(run/'model.npz'),
                      wire_bytes=model.wire_bytes,decoder_parameter_bytes=model.decoder_parameter_bytes())
    elif config['method'] in FIXED_JOINT:
        model=_model(config,data).to(device)
        roi_weight,_=_weights(config)
        x,y=train_set.arrays(config.get('baseline_max_windows',512))
        dictionary=model.fit_dictionary(x,y,roi_np,data.mask,norm,roi_weight=roi_weight,seed=config.get('seed',11))
        val_loader=DataLoader(val_set,batch_size=config.get('batch_size',4),num_workers=0)
        mask=torch.as_tensor(data.mask,device=device,dtype=torch.float32)
        roi=torch.as_tensor(roi_np,device=device)
        global_mse,roi_mse=_validation_components(model,val_loader,mask,roi,device)
        score=global_mse+config.get('selection_roi_weight',1.)*roi_mse
        if not math.isfinite(score):
            raise FloatingPointError('Nonfinite fixed-method validation score.')
        _save_checkpoint(run/'model.pt',{'model_config':model.config(),'state':model.state_dict(),
                                        'epoch':None,'validation_score':score})
        common.update(model_config=model.config(),dictionary=dictionary,best_epoch=None,
            best_validation_score=score,training_seconds=perf_counter()-started,
            best_validation_global_rmse=math.sqrt(global_mse)*norm['scale'],
            best_validation_roi_rmse=math.sqrt(roi_mse)*norm['scale'],
            model_file='model.pt',model_sha256=runtime.sha256(run/'model.pt'),
            wire_bytes=model.wire_bytes,decoder_parameter_bytes=model.decoder_parameter_bytes(),
            compute_backend='torch_'+str(device))
    else:
        common['compute_backend']='torch_'+str(device)
        model=_model(config,data).to(device)
        mask=torch.as_tensor(data.mask,device=device,dtype=torch.float32)
        roi=torch.as_tensor(roi_np,device=device)
        mean=torch.as_tensor(norm['mean'],device=device,dtype=torch.float32).reshape(1,1,-1,*([1]*len(data.shape)))
        scale=float(norm['scale'])
        roi_weight,physics_weight=_weights(config)
        if physics_weight and (not data.spec.get('incompressible',False) or data.geometry=='slice'):
            raise ValueError('Physics regularization requires declared incompressible true 2D/3D volumes, not slices.')
        if physics_weight:
            _,valid=divergence_and_mask(torch.zeros(1,1,data.channels,*data.shape,device=device),data.spacing,mask,data.geometry)
            if not valid.any():
                raise ValueError('No valid fluid interior stencils; a zero physics loss would be misleading.')
            common['physics_valid_stencil_count']=int(valid.sum())
        common.update(model_config=model.config(),parameters=sum(p.numel() for p in model.parameters()),
                      wire_bytes=model.wire_bytes,decoder_parameter_bytes=model.decoder_parameter_bytes(),
                      effective_roi_weight=roi_weight,effective_physics_weight=physics_weight)
        epochs=int(config.get('epochs',30)); batch=int(config.get('batch_size',8)); accumulation=int(config.get('gradient_accumulation',1))
        if min(epochs,batch,accumulation)<1:
            raise ValueError('epochs, batch_size and gradient_accumulation must be positive.')
        optimizer=torch.optim.AdamW(model.parameters(),lr=config.get('learning_rate',.002),weight_decay=config.get('weight_decay',1e-4))
        scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=epochs)
        amp=device.type=='cuda' and config.get('amp',True)
        amp_dtype=torch.bfloat16 if device.type=='cuda' and torch.cuda.is_bf16_supported() else torch.float16
        scaler=torch.amp.GradScaler('cuda',enabled=amp and amp_dtype==torch.float16)
        best=float('inf'); best_epoch=-1; start_epoch=0; stale=0
        if resume and (run/'last.pt').exists():
            state=torch.load(run/'last.pt',map_location=device,weights_only=True)
            model.load_state_dict(state['state']); optimizer.load_state_dict(state['optimizer']); scheduler.load_state_dict(state['scheduler'])
            scaler.load_state_dict(state['scaler'])
            start_epoch=state['epoch']+1;best=state['best'];best_epoch=state['best_epoch'];stale=state['stale']
            if state.get('rng') is not None:
                torch.set_rng_state(state['rng'].cpu())
            if device.type=='cuda' and state.get('cuda_rng') is not None:
                torch.cuda.set_rng_state_all([x.cpu() for x in state['cuda_rng']])
        val_loader=DataLoader(val_set,batch_size=batch,shuffle=False,num_workers=0)
        if isinstance(model,(ResidualWindForecastCodec,PredictiveWindCodec)):
            initial_path=run/'initialization.json'
            if start_epoch==0:
                x_init,y_init=train_set.arrays(config.get('baseline_max_windows',1024))
                dictionary=None
                if isinstance(model,PredictiveWindCodec):
                    dictionary=model.fit_dictionary(x_init,y_init,roi_np,data.mask,norm,
                        roi_weight=roi_weight,seed=config.get('seed',11))
                else:
                    from .baselines import PODRidge
                    initializer=PODRidge(config['history'],config['horizon'],rank=config.get('latent_dim',32),
                        roi_weight=roi_weight,ridge_alpha=config.get('ridge_alpha',.01),
                        quant_bits=config.get('quant_bits',32),seed=config.get('seed',11)).fit(x_init,y_init,roi=roi_np)
                    target_code=initializer._frame_codes(y_init).reshape(len(y_init),model.horizon,model.latent_dim)
                    model.initialize_from_baseline(initializer,np.std(target_code,axis=0))
                    del target_code,initializer
                best=_validation(model,val_loader,mask,roi,float(config.get('selection_roi_weight',1.)),device)
                if not math.isfinite(best):
                    raise FloatingPointError('Nonfinite initial validation score.')
                initialization={'initial_validation_score':best,'initialization_fit_windows':len(x_init),
                    'initialization_roi_weight':roi_weight,'initial_checkpoint_epoch':-1,
                    'initial_checkpoint_in_validation_selection':True}
                if dictionary is not None:
                    initialization['dictionary']=dictionary
                else:
                    initialization['code_scale_source']='Standard deviation of training target POD coefficients only'
                runtime.write_json(initial_path,initialization)
                _save_checkpoint(run/'model.pt',{'model_config':model.config(),'state':model.state_dict(),
                    'epoch':-1,'validation_score':best})
                print(f'INITIAL {run.name} val={best:.5f}',flush=True)
                del x_init,y_init
            common.update(runtime.read_json(initial_path))
        gradient_clip=float(config.get('gradient_clip',1.))
        physics_scale=(float(np.mean(data.spacing))/scale)**2
        log_path=run/'history.jsonl'
        epoch=start_epoch-1
        stop_epoch=start_epoch if stale>=int(config.get('early_stopping_patience',20)) else epochs
        for epoch in range(start_epoch,stop_epoch):
            generator=torch.Generator().manual_seed(int(config.get('seed',11))+epoch*1009)
            loader=DataLoader(train_set,batch_size=batch,shuffle=True,generator=generator,
                              num_workers=int(config.get('num_workers',0)),pin_memory=device.type=='cuda')
            model.train();optimizer.zero_grad(set_to_none=True);loss_sum=0.;seen=0
            tick=perf_counter()
            for step,(x,y) in enumerate(loader):
                x,y=x.to(device,non_blocking=True),y.to(device,non_blocking=True)
                with torch.autocast(device_type=device.type,dtype=amp_dtype,enabled=amp):
                    pred=model(x)
                    loss=_mse(pred,y,mask)+roi_weight*_mse(pred,y,roi)
                if physics_weight:
                    physical=pred.float()*scale+mean
                    loss=loss+physics_weight*physics_scale*divergence_loss(physical,data.spacing,mask,data.geometry)
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite training loss; failed run is retained, never silently skipped.')
                group_start=(step//accumulation)*accumulation
                group_size=min(accumulation,len(loader)-group_start)
                scaler.scale(loss/group_size).backward()
                if (step+1)%accumulation==0 or step+1==len(loader):
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(),gradient_clip,error_if_nonfinite=True)
                    scaler.step(optimizer);scaler.update();optimizer.zero_grad(set_to_none=True)
                loss_sum+=float(loss.detach())*len(x);seen+=len(x)
            score=_validation(model,val_loader,mask,roi,float(config.get('selection_roi_weight',1.)),device)
            if not math.isfinite(score):
                raise FloatingPointError('Nonfinite validation score; model selection aborted.')
            scheduler.step()
            if score<best:
                best,best_epoch,stale=score,epoch,0
                _save_checkpoint(run/'model.pt',{'model_config':model.config(),'state':model.state_dict(),'epoch':epoch,'validation_score':score})
            else:
                stale+=1
            record={'epoch':epoch,'training_loss':loss_sum/seen,'validation_score':score,'best_validation_score':best,
                    'lr_next':optimizer.param_groups[0]['lr'],'epoch_seconds':perf_counter()-tick}
            with log_path.open('a',encoding='utf-8') as f:
                f.write(json.dumps(record,allow_nan=False)+'\n')
            _save_checkpoint(run/'last.pt',{'model_config':model.config(),'state':model.state_dict(),'optimizer':optimizer.state_dict(),
                'scheduler':scheduler.state_dict(),'scaler':scaler.state_dict(),'epoch':epoch,'best':best,'best_epoch':best_epoch,'stale':stale,
                'rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all() if device.type=='cuda' else None})
            print(f'TRAIN {run.name} epoch {epoch+1}/{epochs} loss={record["training_loss"]:.5f} val={score:.5f}',flush=True)
            if stale>=int(config.get('early_stopping_patience',20)):
                break
        if not (run/'model.pt').exists():
            raise RuntimeError('No valid trained checkpoint produced.')
        selected=torch.load(run/'model.pt',map_location=device,weights_only=True)
        model.load_state_dict(selected['state'])
        global_mse,roi_mse=_validation_components(model,val_loader,mask,roi,device)
        common.update(best_epoch=best_epoch,best_validation_score=best,training_seconds=perf_counter()-started,
                      best_validation_global_rmse=math.sqrt(global_mse)*norm['scale'],
                      best_validation_roi_rmse=math.sqrt(roi_mse)*norm['scale'],
                      model_file='model.pt',model_sha256=runtime.sha256(run/'model.pt'),
                      completed_epoch=epoch,amp_used=amp,amp_dtype=str(amp_dtype) if amp else None)
    common['normalizer_file_bytes']=(run/'normalization.json').stat().st_size
    common['model_file_bytes']=(run/common['model_file']).stat().st_size
    runtime.write_json(run/'training_summary.json',common)
    if not config.get('keep_last_checkpoint',True):
        (run/'last.pt').unlink(missing_ok=True)
    return common


def evaluate(run_path,device_override=None,external_manifest=None):
    run=runtime.resolve(run_path)
    config=runtime.read_json(run/'config.json');fit=runtime.read_json(run/'training_summary.json')
    if _config_digest(config)!=fit['config_digest']:
        raise ValueError('Saved experiment configuration changed after training.')
    model_path=run/fit['model_file']
    if runtime.sha256(model_path)!=fit['model_sha256']:
        raise ValueError('Trained model changed after selection.')
    training_data=_verify_inputs(run,config)
    norm=runtime.read_json(run/'normalization.json')
    if runtime.sha256(training_data.path)!=norm['manifest_sha256']:
        raise ValueError('Data manifest changed since normalization/training.')
    data=training_data
    if external_manifest is not None:
        data=WindData(external_manifest)
        keys=('spatial_shape','spacing','channels','dt','geometry','units','coordinate_origin_zyx')
        if any(data.spec.get(k)!=training_data.spec.get(k) for k in keys):
            raise ValueError('External evaluation requires the trained grid, units, time step and coordinate frame.')
        reference=[x for x in training_data.spec['segments'] if x['split']!='test']
        passed=[x for x in data.spec['segments'] if x['split']!='test']
        if reference!=passed or not np.array_equal(data.mask,training_data.mask):
            raise ValueError('External manifest must reference the same frozen train and validation data.')
        seen={x['group_id'] for x in training_data.segments}
        if seen & {x['group_id'] for x in data.segments if x['split']=='test'}:
            raise ValueError('External evaluations must use held-out source groups.')
        run=run/'external'/runtime.sha256(data.path)[:16]
        run.mkdir(parents=True,exist_ok=True)
    device=device_for(device_override or config.get('device','cpu'))
    actual_device=device if config['method'] in NEURAL else torch.device('cpu')
    hardware=_hardware(actual_device)
    if (run/'test_metrics.json').exists():
        cached=runtime.read_json(run/'test_metrics.json')
        if cached['model_sha256']!=fit['model_sha256']:
            raise ValueError('Cached test results belong to a different model.')
        if cached.get('evaluation_hardware')!=hardware:
            raise ValueError('Existing evaluation belongs to different hardware/software. Preserve it and use a fresh run_dir for new timing; CPU timing is not silently reused as GPU timing.')
        return cached
    seed_everything(config.get('seed',11),config.get('cpu_threads',2))
    dataset=_window_sets(data,config,norm,test=True)
    roi=np.load(runtime.resolve(run_path)/'roi.npy',allow_pickle=False).astype(bool)
    if config['method'] in NEURAL:
        state=torch.load(model_path,map_location=device,weights_only=True)
        model=_restore_model(state['model_config']).to(device);model.load_state_dict(state['state']);model.eval()
    else:
        model=_linear_type(config['method']).load(model_path)
    model.bind_codec_id(fit['model_sha256'])
    mean=np.asarray(norm['mean'],np.float32).reshape(1,-1,*([1]*len(data.shape)));scale=float(norm['scale'])
    records=[];plan_records=[];unit_si=data.spec.get('units')=={'length':'m','time':'s','velocity':'m/s'}
    planning_count=min(int(config.get('planning_samples',0)),len(dataset))
    selected_planning=set(np.linspace(0,len(dataset)-1,planning_count,dtype=int).tolist()) if planning_count else set()
    first_input=dataset[0][0][None]
    with torch.inference_mode():
        # Explicit warm-up excluded from per-snapshot compute; all methods receive it.
        if config['method'] in NEURAL:
            model(first_input.to(device))
        else:
            model.predict(first_input.numpy())
        _sync(device)
        for i in range(len(dataset)):
            x,y=dataset[i]
            _sync(device);tick=perf_counter()
            if config['method'] in NEURAL:
                code=model.encode(x[None].to(device))
                packet=model.pack(code[0])
                received=model.unpack(packet,device=device)
                prediction=model.decode(received)[0].float().cpu().numpy()
            else:
                code=model.encode(x[None].numpy())
                packet=model.pack(code[0]);received=model.unpack(packet)
                prediction=model.decode(received)[0]
            _sync(device);elapsed=perf_counter()-tick
            if len(packet)!=model.wire_bytes:
                raise AssertionError('Serialized message byte count does not match advertised budget.')
            physical=prediction*scale+mean
            last,truth=dataset.raw(i);last=last[-1]
            difference=physical-truth
            if not np.isfinite(difference).all():
                raise FloatingPointError('Nonfinite heldout predictions; failed cases cannot be filtered.')
            row={**dataset.info(i),'index':i,'global_mse':float((difference[...,data.mask]**2).mean()),
                 'roi_mse':float((difference[...,roi]**2).mean()),'wire_bytes':len(packet),'compute_seconds':elapsed,
                 'global_mse_per_lead':(difference[...,data.mask]**2).mean(axis=(1,2)).tolist(),
                 'roi_mse_per_lead':(difference[...,roi]**2).mean(axis=(1,2)).tolist(),
                 'full_float32_forecast_bytes':32+truth.size*4}
            if data.spec.get('incompressible') and data.geometry!='slice':
                pv=torch.from_numpy(physical[None]);tv=torch.from_numpy(truth[None]);mask=torch.from_numpy(data.mask)
                row['divergence_mse']=float(divergence_loss(pv,data.spacing,mask,data.geometry))
                row['truth_discrete_divergence_mse']=float(divergence_loss(tv,data.spacing,mask,data.geometry))
            records.append(row)
            if i in selected_planning:
                if not unit_si or data.geometry=='slice':
                    plan_records.append({'index':i,'applicable':False,'reason':'Planning requires SI units and a true 2D/3D volume.'})
                else:
                    from .planning import evaluate_sample
                    plan_records.append({'index':i,**dataset.info(i),**evaluate_sample(physical,truth,last,data.spacing,data.dt,
                        query_seed=int(config.get('planning_seed',20261008))+i,queries=int(config.get('planning_queries',2)),fluid_mask=data.mask)})
            if i==0:
                np.savez_compressed(run/'example_prediction.npz',history=dataset.raw(i)[0],target=truth,
                    prediction=physical,code=np.asarray(received.cpu() if torch.is_tensor(received) else received),
                    wire=np.frombuffer(packet,dtype=np.uint8))
            if (i+1)%50==0:
                print(f'EVALUATE {run.name} {i+1}/{len(dataset)}',flush=True)
    summary={'method':config['method'],'seed':config.get('seed',11),'latent_dim':config.get('latent_dim'),
        'source_kind':data.spec['source_kind'],'model_sha256':fit['model_sha256'],'windows':len(records),
        'evaluation_data_sha256':runtime.sha256(data.path),'external_no_refit':external_manifest is not None,
        'source_groups':len({r['group_id'] for r in records}),
        'global_rmse':float(np.sqrt(np.mean([r['global_mse'] for r in records]))),
        'roi_rmse':float(np.sqrt(np.mean([r['roi_mse'] for r in records]))),
        'mean_wire_bytes':float(np.mean([r['wire_bytes'] for r in records])),
        'full_float32_forecast_bytes':records[0]['full_float32_forecast_bytes'],
        'decoder_tensor_bytes':model.decoder_parameter_bytes(),'normalizer_file_bytes':fit['normalizer_file_bytes'],
        'evaluation_device':str(device) if config['method'] in NEURAL else 'cpu',
        'evaluation_hardware':hardware,
        'compute_backend':'torch_'+str(device) if config['method'] in NEURAL else 'cpu_numpy',
        'mean_compute_ms':1000*float(np.mean([r['compute_seconds'] for r in records])),
        'p95_compute_ms':1000*float(np.quantile([r['compute_seconds'] for r in records],.95)),
        'units':data.spec.get('units'),'split_policy':data.spec['split_policy'],
        'uncertainty_scope':'Descriptive test means. Same-source time windows are correlated; no per-window IID significance claim.',
        'timing_scope':'Warm local single-snapshot encoding, actual serialization/deserialization and decoding, including device transfer. No real network, upstream sensing or downstream planner time.',
        'no_posthoc_failure_filter':True,'test_used_for_selection':False}
    summary['global_rmse_per_lead']=np.sqrt(np.mean([r['global_mse_per_lead'] for r in records],axis=0)).tolist()
    summary['roi_rmse_per_lead']=np.sqrt(np.mean([r['roi_mse_per_lead'] for r in records],axis=0)).tolist()
    summary['group_metrics']={}
    for group in sorted({r['group_id'] for r in records}):
        part=[r for r in records if r['group_id']==group]
        summary['group_metrics'][group]={'windows':len(part),
            'global_rmse':float(np.sqrt(np.mean([r['global_mse'] for r in part]))),
            'roi_rmse':float(np.sqrt(np.mean([r['roi_mse'] for r in part])))}
    for key in ('divergence_mse','truth_discrete_divergence_mse'):
        if key in records[0]:
            summary[key]=float(np.mean([r[key] for r in records]))
    runtime.write_json(run/'test_records.json',records)
    runtime.write_json(run/'planning_records.json',plan_records)
    runtime.write_json(run/'test_metrics.json',summary)
    print(f'TEST {run.name} RMSE={summary["global_rmse"]:.5f} ROI={summary["roi_rmse"]:.5f} bytes={summary["mean_wire_bytes"]:.0f}',flush=True)
    return summary


def suite(config,device_override=None,resume=False,train_only=False):
    base=deepcopy(config);root=runtime.resolve(base['run_dir']);root.mkdir(parents=True,exist_ok=True)
    jobs=[]
    for seed in base.get('seeds',[11,29,47]):
        for rank in base.get('ranks',[base.get('latent_dim',32)]):
            for method in base.get('methods',['persistence','pod_ridge','roi_pod_ridge','no_attention','no_physics','no_roi','physics_transformer']):
                if method=='persistence' and rank!=base.get('ranks',[rank])[0]:
                    continue
                job={k:v for k,v in base.items() if k not in ('methods','seeds','ranks')}
                job.update(seed=seed,latent_dim=rank,method=method,run_dir=str(root/f'{method}_r{rank}_s{seed}'))
                train(job,device_override,resume)
                jobs.append(job)
    # Every model is trained and validation-selected before any suite test read.
    freezes={str(runtime.resolve(j['run_dir']).relative_to(root)):
        runtime.read_json(runtime.resolve(j['run_dir'])/'training_summary.json')['model_sha256'] for j in jobs}
    freeze_path=root/'models_before_test.json'
    if freeze_path.exists() and runtime.read_json(freeze_path)!=freezes:
        raise ValueError('Previously frozen suite differs. Use a fresh suite run_dir.')
    runtime.write_json(freeze_path,freezes)
    design={'configuration_sha256':_config_digest(base),
        'training_evaluation_manifest_sha256':runtime.sha256(runtime.resolve(base['data'])),
        'tests_read_after_checkpoint_freeze':True,'seeds':base.get('seeds',[11,29,47]),
        'methods':base.get('methods'),'ranks':base.get('ranks'),
        'source_sha256':{p.name:runtime.sha256(p) for p in sorted(Path(__file__).parent.glob('*.py'))}}
    protocol_path=root/'study_protocol.json'
    if not protocol_path.exists():
        runtime.write_json(protocol_path,design)
    groups={}
    max_bytes=base.get('selection_max_wire_bytes',32+base['horizon']*max(base.get('ranks',[base.get('latent_dim',32)]))*4)
    for job in jobs:
        fit=runtime.read_json(runtime.resolve(job['run_dir'])/'training_summary.json')
        if fit['wire_bytes']<=max_bytes:
            groups.setdefault((job['method'],job['latent_dim']),[]).append((job,fit))
    if not groups:
        raise ValueError('No candidate meets the predeclared deployment wire budget.')
    key=min(groups,key=lambda key:(np.mean([f['best_validation_score'] for _,f in groups[key]]),groups[key][0][1]['wire_bytes'],key))
    selected_job=min(groups[key],key=lambda pair:pair[0]['seed'])[0]
    selection={'method':key[0],'latent_dim':key[1],'wire_budget':max_bytes,
        'mean_validation_score':float(np.mean([f['best_validation_score'] for _,f in groups[key]])),
        'representative_seed':selected_job['seed'],'selected_run':str(runtime.resolve(selected_job['run_dir']).relative_to(root)),
        'rule':'Mean validation score across configured seeds at each method/rank within fixed wire budget; smallest configured seed exported, not best test or seed.',
        'test_outcomes_used':False}
    old_selection=root/'selected_on_validation.json'
    if old_selection.exists() and runtime.read_json(old_selection)!=selection:
        raise ValueError('Validation selection changed in an already frozen suite.')
    runtime.write_json(old_selection,selection)
    if train_only:
        rows=[{'run':str(runtime.resolve(j['run_dir']).relative_to(root)),
                **runtime.read_json(runtime.resolve(j['run_dir'])/'training_summary.json')} for j in jobs]
        runtime.write_json(root/'validation_comparison.json',rows)
        return rows
    results=[{'run_dir':str(runtime.resolve(j['run_dir']).relative_to(root)),**evaluate(j['run_dir'],device_override)} for j in jobs]
    runtime.write_json(root/'suite_metrics.json',results)
    from .reporting import report_suite
    report_suite(root,results,base)
    return results


def export_run(run_path,output):
    import shutil
    run=runtime.resolve(run_path);out=runtime.resolve(output)
    fit=runtime.read_json(run/'training_summary.json')
    _verify_inputs(run,runtime.read_json(run/'config.json'))
    if runtime.sha256(run/fit['model_file'])!=fit['model_sha256']:
        raise ValueError('Cannot export a modified checkpoint.')
    if out.exists() and any(out.iterdir()):
        raise FileExistsError('Export directory must be empty, to preserve earlier deployments.')
    out.mkdir(parents=True,exist_ok=True)
    files=['config.json','training_summary.json','normalization.json','roi.npy','data_spec.json',fit['model_file']]
    for name in files:
        shutil.copy2(run/name,out/name)
    runtime.write_json(out/'deployment_manifest.json',{'schema':1,'method':fit['method'],'source_kind':fit['source_kind'],
        'model_sha256':fit['model_sha256'],'files':{name:runtime.sha256(out/name) for name in files},
        'scope':'Inference package. No training/test data required for inference. This export does not establish real-data or flight validity.'})
    return out


def export_selected(suite_path,output):
    root=runtime.resolve(suite_path)
    selection=runtime.read_json(root/'selected_on_validation.json')
    if selection.get('test_outcomes_used') is not False:
        raise ValueError('Only pre-test validation selections can be exported here.')
    run=(root/selection['selected_run']).resolve()
    if root not in run.parents:
        raise ValueError('Selected run must be inside its suite.')
    frozen=runtime.read_json(root/'models_before_test.json')
    fit=runtime.read_json(run/'training_summary.json')
    if frozen.get(selection['selected_run'])!=fit['model_sha256']:
        raise ValueError('Selected checkpoint does not match pre-test freeze.')
    return export_run(run,output)


def infer(run_path,input_path,output_path,device_override=None):
    run=runtime.resolve(run_path);config=runtime.read_json(run/'config.json');fit=runtime.read_json(run/'training_summary.json')
    for name in ('deployment_manifest.json',):
        if (run/name).exists():
            for file,digest in runtime.read_json(run/name)['files'].items():
                if runtime.sha256(run/file)!=digest:
                    raise ValueError(f'Deployment file mismatch: {file}')
    if runtime.sha256(run/fit['model_file'])!=fit['model_sha256']:
        raise ValueError('Model checksum mismatch.')
    norm=runtime.read_json(run/'normalization.json');spec=runtime.read_json(run/'data_spec.json')
    p=runtime.resolve(input_path)
    if p.suffix=='.npz':
        with np.load(p,allow_pickle=False) as f:
            x=np.array(f['history'],dtype=np.float32)
    else:
        x=np.load(p,allow_pickle=False).astype(np.float32)
    expected=(config['history'],spec['channels'],*spec['spatial_shape'])
    if x.shape==expected:
        x=x[None]
    if x.shape[1:]!=expected or not np.isfinite(x).all():
        raise ValueError(f'Input requires finite [B,{expected}] in source physical units.')
    mean=np.asarray(norm['mean'],np.float32).reshape(1,1,-1,*([1]*len(spec['spatial_shape'])))
    normalized=(x-mean)/float(norm['scale'])
    device=device_for(device_override or config.get('device','cpu'))
    seed_everything(config.get('seed',11),config.get('cpu_threads',2))
    if config['method'] in NEURAL:
        saved=torch.load(run/fit['model_file'],map_location=device,weights_only=True)
        model=_restore_model(saved['model_config']).to(device);model.load_state_dict(saved['state']);model.eval()
    else:
        model=_linear_type(config['method']).load(run/fit['model_file'])
    model.bind_codec_id(fit['model_sha256'])
    predictions=[];packets=[]
    with torch.inference_mode():
        for sample in normalized:
            if config['method'] in NEURAL:
                packet=model.compress(torch.from_numpy(sample[None]).to(device))
                pred=model.decompress(packet).cpu().float().numpy()
            else:
                packet=model.pack(model.encode(sample[None])[0]);pred=model.decode(model.unpack(packet))
            predictions.append(pred[0]);packets.append(np.frombuffer(packet,dtype=np.uint8))
    prediction=np.stack(predictions)*float(norm['scale'])+mean
    target=runtime.resolve(output_path);target.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(target,prediction=prediction,wire=np.stack(packets),dt=np.array(spec['dt']),
        future_offsets=np.arange(1,config['horizon']+1)*spec['dt'],spacing=np.asarray(spec['spacing']),
        checkpoint_sha256=np.array(fit['model_sha256']))
    return {'output':str(target),'prediction_shape':list(prediction.shape),'bytes_per_forecast':len(packets[0]),
            'source_kind':spec['source_kind'],'truth_input_read':False}
