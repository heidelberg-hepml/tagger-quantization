from contextlib import contextmanager, nullcontext

import torch
from lgatr.layers import EquiLinear
from lgatr.layers.slim_layers import SlimLinear
from lloca.backbone.particletransformer import Attention
from lloca.equivectors import MLPVectors
from lloca.framesnet.equi_frames import LearnedFrames
from torch import Tensor
from torch.nn import Conv1d, Linear, Module, ModuleList

from experiments.parq import get_quantizer
from experiments.quantizer import IntQuantizer


def input_quantize(model, modelname, cfg_inputs):
    # Replace linear layers by linear layers with input quantization inplace
    if cfg_inputs.static.use:
        # the other models have layers with several inputs, which would share a single range
        assert modelname in ["Transformer", "LGATrSlim"], (
            f"Static quantization not implemented for {modelname}"
        )
    if modelname in ["Transformer", "LGATr", "LGATrSlim"]:
        input_quantize_transformer(model, cfg_inputs)
    elif modelname == "ParticleTransformer":
        input_quantize_ParT(model, cfg_inputs)
    else:
        raise ValueError(f"Input quantization not implemented for {modelname}")


def input_quantize_transformer(model, cfg_inputs):
    for block in model.net.blocks:
        if cfg_inputs.attn:
            input_quantize_module(
                module=block.attention,
                cfg=cfg_inputs,
            )
        if cfg_inputs.mlp:
            input_quantize_module(
                module=block.mlp,
                cfg=cfg_inputs,
            )
    if cfg_inputs.framesnet and isinstance(model.framesnet, LearnedFrames):
        if isinstance(model.framesnet.equivectors, MLPVectors):
            input_quantize_module(
                module=model.framesnet.equivectors,
                cfg=cfg_inputs,
            )
        else:
            # TODO: implement for other equivectors
            raise NotImplementedError(
                "Input quantization for framesnet currently only implemented for MLPVectors"
            )


def input_quantize_ParT(model, cfg_inputs):
    if cfg_inputs.mlp:
        for embed in [model.net.embed.embed, model.net.pair_embed.embed]:
            # keep the first linear layer in high precision
            names = [str(i) for i in range(4, len(embed))]
            input_quantize_module(module=embed, cfg=cfg_inputs, names=names)

    for block in model.net.blocks + model.net.cls_blocks:
        if cfg_inputs.attn:
            input_quantize_module(
                module=block.attn,
                cfg=cfg_inputs,
            )
            block.attn.__class__ = QuantParTAttention
        if cfg_inputs.mlp:
            input_quantize_module(
                module=block,
                cfg=cfg_inputs,
                names=["fc1", "fc2"],
            )


def input_quantize_module(module, cfg, names=None):
    # Replace the linear layers in all children of module, or only in the children listed in names
    quant_kwargs = dict(
        quantizer=cfg.quantizer,
        bits=cfg.bits,
        static=cfg.static,
        quant_per_channel=cfg.quant_per_channel,
        match_weightquant=cfg.match_weightquant,
    )
    for name, child in list(module.named_children()):
        if names is not None and name not in names:
            continue
        if isinstance(child, Linear):
            new_layer = QuantLinear(
                child.in_features,
                child.out_features,
                bias=(child.bias is not None),
                **quant_kwargs,
            )
        elif isinstance(child, Conv1d):
            new_layer = QuantConv1d(
                child.in_channels,
                child.out_channels,
                child.kernel_size,
                bias=(child.bias is not None),
                **quant_kwargs,
            )
        elif isinstance(child, EquiLinear):
            new_layer = QuantEquiLinear(
                in_mv_channels=child._in_mv_channels,
                out_mv_channels=child._out_mv_channels,
                primitives=child.primitives,
                in_s_channels=(child._in_s_channels if child._in_s_channels is not None else 0),
                out_s_channels=(child._out_s_channels if child._out_s_channels is not None else 0),
                bias=child._bias,
                **quant_kwargs,
            )
        elif isinstance(child, SlimLinear):
            new_layer = QuantSlimLinear(
                in_v_channels=child._in_v_channels,
                out_v_channels=child._out_v_channels,
                in_s_channels=child._in_s_channels,
                out_s_channels=child._out_s_channels,
                bias=child._bias,
                **quant_kwargs,
            )
        else:
            input_quantize_module(child, cfg)
            continue

        # keep the original parameters, including their initialization and requires_grad
        new_layer._parameters.update(child._parameters)
        new_layer._modules.update(child._modules)
        module._modules[name] = new_layer

    return module


class QuantLayer(Module):
    num_inputs = 1  # number of inputs with their own range

    def __init__(
        self,
        *args,
        quantizer: str = "float",
        bits: int = 8,
        static: dict = {},
        quant_per_channel: bool = False,
        match_weightquant: bool = True,
        **kwargs,
    ):
        self.quantizer = get_quantizer(quantizer, bits)
        self.bits = bits
        self.match_weightquant = match_weightquant
        self.dim = 1 if quant_per_channel else None
        super().__init__(*args, **kwargs)
        self.static = static.get("use", False)
        if self.static:
            assert isinstance(self.quantizer, IntQuantizer), (
                "Static quantization only supported for IntQuantizer"
            )
            self.observers = ModuleList(
                Observer(
                    method=static["method"],
                    dim=self.dim,
                    quantile=static["quantile"],
                    beta=static["beta"] if static["method"] == "ema" else None,
                    obs_start=static["observer_start"],
                    obs_stop=static["observer_stop"],
                )
                for _ in range(self.num_inputs)
            )

    def ste_quantize(self, input: Tensor, is_weight: bool = False, input_idx: int = 0) -> Tensor:
        """
        Straight-Through Estimator to quantize activations and weights
        """
        if input.numel() == 0:
            # handle empty parameter tensors
            return input
        shape = input.shape
        with torch.no_grad():
            # quantize in float32, to not add the rounding errors of float16 inputs
            flat = input.float()
            # only flatten if needed, because it can break torch.compile
            if self.dim is not None and input.dim() > 2:
                flat = flat.flatten(1)
            if self.static and not is_weight:
                observer = self.observers[input_idx]
                if self.training:
                    observer(flat)
                flat_q, _ = self.quantizer.quantize(
                    flat, self.bits, self.dim, observer.min_val, observer.max_val
                )
            else:
                flat_q, _ = self.quantizer.quantize(flat, self.bits, self.dim)
        input_q = flat_q.view(shape).to(input.dtype)
        output = input + (input_q - input).detach()
        return output

    @contextmanager
    def quantize_params(self):
        original_params = []
        for param in self.parameters():
            original_params.append(param.data.clone())
            if self.match_weightquant:
                param.data = self.ste_quantize(param.data, is_weight=True)
        try:
            yield
        finally:
            for param, original in zip(self.parameters(), original_params, strict=True):
                param.data = original


class QuantLinear(QuantLayer, Linear):
    def __init__(
        self,
        *args,
        quantizer: str = "float",
        bits: int = 8,
        static: dict = {},
        quant_per_channel: bool = False,
        match_weightquant: bool = True,
        **kwargs,
    ):
        super().__init__(
            *args,
            quantizer=quantizer,
            bits=bits,
            static=static,
            quant_per_channel=quant_per_channel,
            match_weightquant=match_weightquant,
            **kwargs,
        )

    def forward(self, input: Tensor) -> Tensor:
        input = QuantLayer.ste_quantize(self, input)
        with self.quantize_params() if self.match_weightquant else nullcontext():
            output = Linear.forward(self, input)
        return output


class QuantConv1d(QuantLayer, Conv1d):
    def __init__(
        self,
        *args,
        quantizer: str = "float",
        bits: int = 8,
        static: dict = {},
        quant_per_channel: bool = False,
        match_weightquant: bool = True,
        **kwargs,
    ):
        super().__init__(
            *args,
            quantizer=quantizer,
            bits=bits,
            static=static,
            quant_per_channel=quant_per_channel,
            match_weightquant=match_weightquant,
            **kwargs,
        )

    def forward(self, input: Tensor) -> Tensor:
        input = QuantLayer.ste_quantize(self, input)
        with self.quantize_params() if self.match_weightquant else nullcontext():
            output = Conv1d.forward(self, input)
        return output


class QuantEquiLinear(QuantLayer, EquiLinear):
    def __init__(
        self,
        *args,
        quantizer: str = "float",
        bits: int = 8,
        static: dict = {},
        quant_per_channel: bool = False,
        match_weightquant: bool = True,
        **kwargs,
    ):
        super().__init__(
            *args,
            quantizer=quantizer,
            bits=bits,
            static=static,
            quant_per_channel=quant_per_channel,
            match_weightquant=match_weightquant,
            **kwargs,
        )

    def forward(self, multivectors: Tensor, scalars: Tensor | None) -> tuple[Tensor, Tensor | None]:
        multivectors = QuantLayer.ste_quantize(self, multivectors)
        if scalars is not None:
            scalars = QuantLayer.ste_quantize(self, scalars)
        with self.quantize_params() if self.match_weightquant else nullcontext():
            output_mv, output_s = EquiLinear.forward(self, multivectors, scalars)
        return output_mv, output_s


class QuantSlimLinear(QuantLayer, SlimLinear):
    num_inputs = 5  # 4 vector components and the scalars

    def __init__(
        self,
        *args,
        quantizer: str = "float",
        bits: int = 8,
        static: dict = {},
        quant_per_channel: bool = False,
        match_weightquant: bool = True,
        **kwargs,
    ):
        super().__init__(
            *args,
            quantizer=quantizer,
            bits=bits,
            static=static,
            quant_per_channel=quant_per_channel,
            match_weightquant=match_weightquant,
            **kwargs,
        )

    def forward(self, vectors: Tensor, scalars: Tensor) -> tuple[Tensor, Tensor]:
        # one range per component, because light-cone components have very different scales
        vectors = torch.stack(
            [
                QuantLayer.ste_quantize(self, component, input_idx=i)
                for i, component in enumerate(vectors.unbind(-2))
            ],
            dim=-2,
        )
        scalars = QuantLayer.ste_quantize(self, scalars, input_idx=4)
        with self.quantize_params() if self.match_weightquant else nullcontext():
            vectors_out, scalars_out = SlimLinear.forward(self, vectors, scalars)
        return vectors_out, scalars_out


class QuantParTAttention(Attention):
    """ParT attention does not call in_proj but only uses its weights, so we quantize it here."""

    def forward(self, query: Tensor, key: Tensor, value: Tensor, **kwargs):
        assert key is value
        in_proj = self.in_proj
        key_q = in_proj.ste_quantize(key)
        query_q = key_q if query is key else in_proj.ste_quantize(query)
        with in_proj.quantize_params() if in_proj.match_weightquant else nullcontext():
            return super().forward(query_q, key_q, key_q, **kwargs)


class Observer(torch.nn.Module):
    def __init__(
        self,
        method: str = "absolute",
        dim: int | None = None,
        quantile: float = 0,
        beta: float | None = None,
        obs_start: int = 0,
        obs_stop: int = 0,
    ):
        super().__init__()
        self.method = method
        self.dim = dim
        self.quantile = quantile
        self.beta = beta
        if self.method == "ema":
            assert self.beta is not None, "Beta must be provided for EMA observer"
        self.observation_count = 0
        self.obs_start = obs_start
        self.obs_stop = obs_stop if obs_stop > 0 else float("inf")
        assert self.obs_start < self.obs_stop, "observer_start must be less than observer_stop"
        self.register_buffer("min_val", None)
        self.register_buffer("max_val", None)

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
    ) -> None:
        self.min_val = state_dict.get(prefix + "min_val", None)
        self.max_val = state_dict.get(prefix + "max_val", None)
        return super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )

    def observe(self, input: Tensor):
        # quantile function has a bound on input numel
        max_size = 100000
        sample = input.flatten() if self.dim is None else input
        if sample.size(0) > max_size:
            # randint instead of randperm, which needs a lot of memory for large inputs
            sample = sample[torch.randint(sample.size(0), (max_size,), device=input.device)]
        q_min = torch.quantile(sample, q=self.quantile, dim=self.dim, keepdim=True)
        q_max = torch.quantile(sample, q=1 - self.quantile, dim=self.dim, keepdim=True)
        if self.min_val is None:
            if q_min.isfinite().all() and q_max.isfinite().all():
                self.min_val, self.max_val = q_min, q_max
        else:
            self.update(q_min, q_max)

    def update(self, new_min: Tensor, new_max: Tensor):
        # ignore non-finite inputs, otherwise the range would stay non-finite forever
        new_min = torch.where(new_min.isfinite(), new_min, self.min_val)
        new_max = torch.where(new_max.isfinite(), new_max, self.max_val)
        if self.method == "ema":
            self.min_val = self.beta * self.min_val + (1 - self.beta) * new_min
            self.max_val = self.beta * self.max_val + (1 - self.beta) * new_max
        elif self.method == "cma":
            n = self.observation_count - self.obs_start + 1
            self.min_val = (self.min_val * (n - 1) + new_min) / n
            self.max_val = (self.max_val * (n - 1) + new_max) / n
        elif self.method == "absolute":
            self.min_val = torch.min(self.min_val, new_min)
            self.max_val = torch.max(self.max_val, new_max)
        else:
            raise ValueError(f"Unknown observer method: {self.method}")

    @torch.no_grad()
    def forward(self, input: Tensor):
        if self.obs_start <= self.observation_count < self.obs_stop:
            self.observe(input)
        self.observation_count += 1
