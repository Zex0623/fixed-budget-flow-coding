"""Transport-conditioned sparse coding of all forecast times in one packet."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .model import _HEADER, _WireCast
from .predictive_codec import PredictiveWindCodec, time_cosines


_ENTRY = np.dtype([("index", "<u2"), ("value", "<f2")])
_MAGIC = b"WLS4"


class SparseWindForecastCodec(PredictiveWindCodec):
    """Send support indices and binary16 coefficients within one fixed budget.

    A fixed separable transform makes each retained coefficient's contribution
    to weighted squared forecast distortion additive. Forecast coefficients
    come from causal transport and temporal tendency, optionally calibrated
    by spatial frequency, with a bounded CNN/Transformer mixture correction.
    """

    def __init__(
        self, spatial_shape, channels=3, history=6, horizon=4, latent_dim=16,
        width=8, temporal="transformer", quant_bits=32, spacing=(10., 10., 10.),
        dt=1., transport="estimated", predictor="mixture", adaptive=True,
        gate_fraction=.25, frequency_calibration=True, roi_strength=.5,
        temporal_transform=True, model_type="sparse_forecast",
    ):
        if model_type != "sparse_forecast" or quant_bits != 32:
            raise ValueError("A sparse packet entry always occupies 32 bits")
        if not np.isfinite(roi_strength) or roi_strength < 0:
            raise ValueError("ROI strength must be finite and nonnegative")
        self.frequency_calibration = bool(frequency_calibration)
        self.roi_strength = float(roi_strength)
        self.temporal_transform = bool(temporal_transform)
        super().__init__(
            spatial_shape, channels, history, horizon, latent_dim, width, temporal,
            quant_bits, spacing, dt, "skill", transport, predictor, adaptive, gate_fraction,
        )
        del self.means, self.spatial_modes, self.band, self.gain, self.weight, self.mix
        if not self.temporal_transform:
            self.cosines.copy_(torch.eye(horizon))
        self.total_coefficients = int(horizon * channels * np.prod(spatial_shape))
        self.entries = horizon * latent_dim
        if self.total_coefficients > 2**16 or self.entries > self.total_coefficients:
            raise ValueError("This packet requires a grid with at most 65,536 candidate coefficients")
        for axis, size in enumerate(spatial_shape):
            self.register_buffer(f"spatial_cosine_{axis}", time_cosines(size))
        self.register_buffer("spatial_weight", torch.ones(tuple(spatial_shape)))
        # Buckets share statistical strength across approximately equal physical wavenumbers.
        lengths = np.asarray(spacing) * np.asarray(spatial_shape)
        frequencies = [torch.arange(n).float() * float(lengths.min()/ell) for n,ell in zip(spatial_shape,lengths)]
        radius = sum(a.square() for a in torch.meshgrid(*frequencies,indexing="ij")).sqrt()
        edges = torch.tensor([.01, 1.25, 2.5, 5., 9.])
        shells = len(edges)+1 if self.frequency_calibration else 1
        shell = torch.bucketize(radius.contiguous(),edges) if self.frequency_calibration else torch.zeros_like(radius,dtype=torch.long)
        offset = torch.arange(horizon*channels).reshape(horizon, channels, *((1,) * self.ndim)) * shells
        self.register_buffer("bucket", (offset+shell).reshape(horizon,-1))
        self.register_buffer("calibration", torch.zeros(horizon*channels*shells, 4))

    def config(self):
        config = super().config()
        config.pop("allocation",None)
        return {
            **config, "model_type": "sparse_forecast",
            "frequency_calibration":self.frequency_calibration, "roi_strength":self.roi_strength,
            "temporal_transform":self.temporal_transform,
        }

    def _spatial_transform(self, tensor, inverse=False):
        for axis in range(self.ndim):
            dim = tensor.ndim-self.ndim+axis
            cos = getattr(self,f"spatial_cosine_{axis}")
            matrix = cos if inverse else cos.T
            tensor = (tensor.movedim(dim,-1) @ matrix).movedim(-1,dim)
        return tensor

    def _spectra(self, histories):
        b = len(histories)
        candidates = self.candidates(histories).reshape(b,4,self.horizon,self.channels,*self.spatial_shape)
        return self._spatial_transform(candidates * self.spatial_weight).flatten(3)

    def _offset_spectra(self, spectra):
        anchor = spectra[:,2]
        offsets = torch.stack((spectra[:,0]-anchor, spectra[:,1]-anchor, spectra[:,3]-anchor, anchor),dim=1)
        return anchor, offsets

    def _weight_region(self, roi):
        coords = np.nonzero(roi)
        spread = [.5*(x.max()-x.min()+1) for x in coords]
        centers = [.5*(x.max()+x.min()) for x in coords]
        axes = np.meshgrid(*[np.arange(size) for size in self.spatial_shape],indexing="ij")
        radius = sum(((axis-center)/width)**2 for axis,center,width in zip(axes,centers,spread))
        values = np.sqrt(1+self.roi_strength*np.exp(-.75*radius)).astype(np.float32)
        return torch.from_numpy(values).to(self.spatial_weight.device)

    @torch.no_grad()
    def fit_dictionary(self, x, y, roi, mask, norm, *, roi_weight=1., seed=11, fit_batch=8):
        """Calibrate in orthogonal frequency buckets using only training labels."""
        device = self.calibration.device
        if not np.all(mask):
            raise ValueError("Sparse transport expects a fluid crop without internal solid cells")
        np_roi = np.asarray(roi,bool)
        self.velocity_mean.copy_(torch.as_tensor(norm["mean"],device=device))
        self.velocity_scale.fill_(float(norm["scale"]))
        self.spatial_weight.copy_(self._weight_region(np_roi))
        if self.predictor == "mixture":
            x,y=np.asarray(x,np.float32),np.asarray(y,np.float32)
            count=len(self.calibration)
            gram=torch.zeros(count,16,device=device,dtype=torch.float64)
            rhs=torch.zeros(count,4,device=device,dtype=torch.float64)
            bucket=self.bucket.flatten()
            for start in range(0,len(x),fit_batch):
                hist=torch.from_numpy(x[start:start+fit_batch]).to(device)
                future=torch.from_numpy(y[start:start+fit_batch]).to(device)
                target=self._spatial_transform(future*self.spatial_weight).flatten(2)
                target=torch.einsum("kh,bhd->bkd",self.cosines,target)
                anchor,delta=self._offset_spectra(self._spectra(hist))
                product=torch.einsum("bpkd,bqkd->kdpq",delta,delta).reshape(-1,16).double()
                cross=torch.einsum("bpkd,bkd->kdp",delta,target-anchor).reshape(-1,4).double()
                gram.index_add_(0,bucket,product)
                rhs.index_add_(0,bucket,cross)
            gram=gram.reshape(count,4,4)
            # Shrink corrections to the advection anchor. Spectral scaling is
            # conservative in low-energy bins, where a small dataset has little support.
            energy=gram.diagonal(dim1=-1,dim2=-2).sum(-1)
            penalty=(energy*.03+energy.max()*.00005).clamp_min(1e-8)
            regularized=gram+torch.eye(4,device=device,dtype=torch.float64)[None]*penalty[:,None,None]
            fitted=torch.linalg.solve(regularized,rhs.unsqueeze(-1)).squeeze(-1).clamp(-1.,1.5)
            self.calibration.copy_(fitted.float())
        self.initialized.fill_(True)
        return {
            "training_windows":len(x), "model":"sparse_forecast", "calibration_buckets":len(self.calibration),
            "frequency_calibration":self.frequency_calibration, "roi_strength":self.roi_strength,
            "mode_budget":self.entries, "entries":"uint16 index plus IEEE binary16 value",
            "solver_scope":"ROI geometry and causal history/target windows from training only",
        }

    def forecast_spectrum(self, history):
        spectra = self._spectra(history)
        if self.predictor == "persistence":
            return spectra[:,0]
        anchor,offsets = self._offset_spectra(spectra)
        if self.predictor == "advection":
            return anchor
        coefficients = self.calibration[self.bucket]
        estimate=anchor+torch.einsum("kdp,bpkd->bkd",coefficients,offsets)
        if self.adaptive:
            b=len(history)
            frames=self.encoder(history.reshape(b*self.history,self.channels,*self.spatial_shape))
            tokens=self.token_projection(frames.flatten(1)).reshape(b,self.history,self.token_width)
            tokens=self.time_model(tokens+self.time_position)
            correction=self.gate(tokens.flatten(1)).reshape(b,self.horizon,3).float().tanh()*self.gate_fraction
            with torch.autocast(device_type=history.device.type,enabled=False):
                estimate=estimate+torch.einsum("bkp,bpkd->bkd",correction,offsets[:,:3])
        return estimate

    def encode(self, history):
        if not bool(self.initialized):
            raise RuntimeError("Fit or load the encoder calibration before inference")
        with torch.autocast(device_type=history.device.type,enabled=False):
            estimate=self.forecast_spectrum(history.float()).flatten(1)
            rounded=_WireCast.apply(estimate,16)
            importance=(2*estimate*rounded-rounded.square()).detach()
            indices=importance.topk(self.entries,dim=1,sorted=False).indices.sort(dim=1).values
            return torch.stack((indices.float(),rounded.gather(1,indices)),dim=-1)

    def decode(self, code):
        if code.ndim==2:
            code=code[None]
        if code.ndim!=3 or tuple(code.shape[1:])!=(self.entries,2):
            raise ValueError("Expected packed entries [B,K,2]")
        with torch.autocast(device_type=code.device.type,enabled=False):
            flat=code.new_zeros((len(code),self.total_coefficients))
            spectrum=flat.scatter(1,code[:,:,0].long(),code[:,:,1]).reshape(
                len(code),self.horizon,self.channels,*self.spatial_shape)
            bands=self._spatial_transform(spectrum,inverse=True)/self.spatial_weight
            return torch.einsum("kh,bkd->bhd",self.cosines,bands.flatten(2)).reshape_as(bands)

    def _validate_entries(self, indices, values):
        if not np.isfinite(indices).all() or not np.isfinite(values).all():
            raise ValueError("Nonfinite sparse packet entry")
        if (indices < 0).any() or (indices >= self.total_coefficients).any() or not np.equal(indices,np.floor(indices)).all():
            raise ValueError("Coefficient index outside the dictionary")
        if not np.all(np.diff(indices.astype(np.int64))>0):
            raise ValueError("Sparse packet indices must be unique and sorted")

    def pack(self, code):
        code = code.detach().cpu().numpy()
        if code.ndim==3 and len(code)==1:
            code=code[0]
        if code.shape != (self.entries,2):
            raise ValueError("Sparse packing expects a single [K,2] code")
        with np.errstate(over="ignore"):
            values = code[:,1].astype("<f2")
        self._validate_entries(code[:,0],values)
        packed=np.empty(self.entries,dtype=_ENTRY)
        packed["index"]=code[:,0]
        packed["value"]=values
        payload=packed.tobytes()
        header=_HEADER.pack(_MAGIC,1,32,self.horizon,self.latent_dim,0,len(payload),self._wire_signature)
        return header+payload

    def unpack(self, message, device=None):
        expected=(_MAGIC,1,32,self.horizon,self.latent_dim,0,self.wire_bytes-32,self._wire_signature)
        if len(message)!=self.wire_bytes or _HEADER.unpack_from(message)!=expected:
            raise ValueError("Sparse packet size, protocol or model mismatch")
        packed=np.frombuffer(message,offset=32,dtype=_ENTRY)
        self._validate_entries(packed["index"],packed["value"])
        entries=np.stack((packed["index"],packed["value"]),axis=-1).astype(np.float32)
        return torch.from_numpy(entries).to(self.calibration.device if device is None else device)

    def decoder_parameter_bytes(self):
        transforms=[self.cosines]+[getattr(self,f"spatial_cosine_{i}") for i in range(self.ndim)]
        return sum(t.numel()*t.element_size() for t in transforms+[self.spatial_weight])

