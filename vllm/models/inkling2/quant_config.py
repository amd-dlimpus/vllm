# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-tensor precision metadata of Inkling2 checkpoints (hf_quant_config.json),
or the `quantization_config` of an AMD Quark export in the release layout.

Only the routed experts are quantized (NVFP4 or MXFP8; MXFP4 or UINT4 in Quark
exports); they are handled by `Inkling2MoE`. Every other layer runs unquantized.
"""

from __future__ import annotations

import fnmatch
from typing import Any, Literal

import torch

from vllm.model_executor.layers.quantization import QuantizationMethods
from vllm.model_executor.layers.quantization.base_config import (
    QuantizationConfig,
    QuantizeMethodBase,
)
from vllm.models.inkling2.configs import INKLING2_ARCHITECTURES

_COMPUTE_DTYPES = ("float32", "bfloat16", "mxfp8", "nvfp4")

# The fields of a Quark MXFP4 (W4A4) export that define its stored format.
_QUARK_MXFP4_WEIGHT = dict(
    dtype="fp4",
    qscheme="per_group",
    group_size=32,
    ch_axis=-1,
    scale_format="e8m0",
    is_dynamic=False,
)
_QUARK_MXFP4_INPUT = {**_QUARK_MXFP4_WEIGHT, "is_dynamic": True}
# The same of a Quark UINT4 (W4A16, uint4_wo_128) export: asymmetric, one
# scale and zero point per 128 weights; the activations stay bf16.
_QUARK_UINT4_WEIGHT = dict(
    dtype="uint4",
    qscheme="per_group",
    group_size=128,
    ch_axis=-1,
    symmetric=False,
    is_dynamic=False,
)

QuarkFormat = Literal["mxfp4", "uint4"]


def _check_quark_spec(
    what: str, spec: Any, expected: dict[str, Any], fmt: QuarkFormat
) -> None:
    if not isinstance(spec, dict):
        raise ValueError(f"Quark {what} must be a dict, got {spec!r}")
    for key, value in expected.items():
        if spec.get(key) != value:
            raise ValueError(
                f"Quark {what}.{key} is {spec.get(key)!r}; Inkling2 serves "
                f"{fmt.upper()} exports with {key}={value!r}"
            )


def _check_quark_export(config: dict[str, Any]) -> QuarkFormat:
    """Accept only what the ROCm experts serve: real-quantized MXFP4 (W4A4)
    or UINT4 (W4A16) experts, everything else excluded and kept in bf16.
    Returns the experts' format."""
    export = config.get("export") or {}
    if export.get("weight_format") != "real_quantized":
        raise ValueError("Inkling2 serves real_quantized Quark exports only")
    if export.get("kv_cache_group"):
        raise ValueError(
            "Inkling2 Quark exports with a quantized KV cache are unsupported"
        )
    if config.get("layer_quant_config") or config.get("layer_type_quant_config"):
        raise ValueError(
            "Inkling2 Quark exports with per-layer specs (such as FP8 attention) "
            "are unsupported; only quantized experts are"
        )
    global_config = config.get("global_quant_config") or {}
    weight = global_config.get("weight")
    fmt: QuarkFormat = (
        "uint4"
        if isinstance(weight, dict) and weight.get("dtype") == "uint4"
        else "mxfp4"
    )
    if fmt == "uint4":
        _check_quark_spec(
            "global_quant_config.weight", weight, _QUARK_UINT4_WEIGHT, fmt
        )
        if global_config.get("input_tensors") is not None:
            raise ValueError(
                "Quark global_quant_config.input_tensors must be null for UINT4 "
                "exports (W4A16)"
            )
    else:
        _check_quark_spec(
            "global_quant_config.weight", weight, _QUARK_MXFP4_WEIGHT, fmt
        )
        _check_quark_spec(
            "global_quant_config.input_tensors",
            global_config.get("input_tensors"),
            _QUARK_MXFP4_INPUT,
            fmt,
        )
    exclude = config.get("exclude") or []

    def excluded(name: str) -> bool:
        return any(fnmatch.fnmatchcase(name, pattern) for pattern in exclude)

    if excluded("model.llm.layers.0.mlp.experts"):
        raise ValueError("Inkling2 Quark export excludes the routed experts")
    for name in ("model.llm.layers.0.attn.wq_du", "model.llm.layers.0.mlp.gate"):
        if not excluded(name):
            raise ValueError(
                f"Inkling2 Quark export quantizes {name}, which runs in bf16"
            )
    return fmt


class Inkling2QuantConfig(QuantizationConfig):
    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__()
        self.mxfp8_weights: set[str] = set()
        # Quark exports (config.json `quant_method: quark`): MXFP4 or UINT4
        # experts in every layer, in the release's tensor names and layout.
        self.quark_format: QuarkFormat | None = None
        if config.get("quant_method") == "quark":
            from vllm.platforms import current_platform

            if not current_platform.is_rocm():
                raise ValueError("Inkling2 Quark exports are served on ROCm only")
            self.quark_format = _check_quark_export(config)
            return
        for group in config["model"]["parameter_groups"]:
            compute = group["compute_dtype"]
            if compute not in _COMPUTE_DTYPES:
                raise ValueError(f"Unsupported Inkling2 compute dtype: {compute}")
            if compute == "mxfp8":
                self.mxfp8_weights.update(group["tensors"])

    @classmethod
    def get_name(cls) -> QuantizationMethods:
        return "inkling2"

    @classmethod
    def get_supported_act_dtypes(cls) -> list[torch.dtype]:
        return [torch.bfloat16]

    @classmethod
    def get_min_capability(cls) -> int:
        return 80

    @staticmethod
    def get_config_filenames() -> list[str]:
        return ["hf_quant_config.json"]

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> Inkling2QuantConfig:
        return cls(config)

    @classmethod
    def override_quantization_method(
        cls,
        hf_quant_cfg: dict[str, Any],
        user_quant: str | None,
        hf_config: Any = None,
    ) -> QuantizationMethods | None:
        # Released checkpoints also declare a ModelOpt `quantization_config`
        # in config.json; their per-tensor precisions are in
        # hf_quant_config.json.
        architectures = getattr(hf_config, "architectures", None) or []
        if INKLING2_ARCHITECTURES & set(architectures):
            return "inkling2"
        return None

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> QuantizeMethodBase | None:
        return None

    def expert_format(
        self, layer_id: int
    ) -> Literal["nvfp4", "mxfp8", "mxfp4", "uint4"]:
        """`Inkling2MoE` quant format of a layer's routed experts."""
        if self.quark_format is not None:
            return self.quark_format
        return "mxfp8" if self.is_mxfp8_layer(layer_id) else "nvfp4"

    def is_mxfp8_layer(self, layer_id: int) -> bool:
        name = f"model.llm.layers.{layer_id}.mlp.experts.w13_weight"
        return name in self.mxfp8_weights
