"""Isolated SM89 safety patch for KJNodes' MiniMax H3 SageAttention path.

The scheduling in ``_sm89_sageattention`` and ``_build_minimax_forward`` is
adapted from ComfyUI-KJNodes (GPL-3.0).  KJNodes remains a runtime dependency;
this companion node deliberately reuses its compiled kernels instead of
vendoring SageAttention or Triton code.
"""

from __future__ import annotations

from dataclasses import dataclass
import importlib
import logging
import math
import operator
import sys
from types import ModuleType
from typing import Any, Sequence


LOGGER = logging.getLogger(__name__)

NODE_ID = "LiaowuMiniMaxH3SafeSageAttentionPatch"
KJ_NODE_ID = "MiniMaxH3MemoryEfficientSageAttentionPatch"
UINT32_CAPACITY = 1 << 32
PAD_TO = 64

_LOGGED_COPY_GEOMETRIES: set[tuple[tuple[int, ...], tuple[int, ...]]] = set()


@dataclass(frozen=True)
class VAddressPlan:
    """Address-safety decision for SageAttention's fused FP8 V quantizer."""

    shape: tuple[int, int, int, int]
    strides: tuple[int, int, int, int]
    tensor_layout: str
    max_relative_offset: int
    padded_length: int
    padded_numel: int
    requires_copy: bool
    reasons: tuple[str, ...]


def _as_nonnegative_shape(values: Sequence[int]) -> tuple[int, int, int, int]:
    try:
        result = tuple(operator.index(value) for value in values)
    except (TypeError, ValueError) as exc:
        raise ValueError("V shape must contain four integer dimensions.") from exc
    if len(result) != 4:
        raise ValueError(f"SageAttention V must be 4D, received shape {result!r}.")
    if any(value <= 0 for value in result):
        raise ValueError(f"SageAttention V cannot contain an empty dimension: {result!r}.")
    return result  # type: ignore[return-value]


def _as_strides(values: Sequence[int]) -> tuple[int, int, int, int]:
    try:
        result = tuple(operator.index(value) for value in values)
    except (TypeError, ValueError) as exc:
        raise ValueError("V strides must contain four integer values.") from exc
    if len(result) != 4:
        raise ValueError(f"SageAttention V must have four strides, received {result!r}.")
    return result  # type: ignore[return-value]


def plan_v_fp8(
    shape: Sequence[int],
    strides: Sequence[int],
    *,
    tensor_layout: str = "NHD",
    pad_to: int = PAD_TO,
) -> VAddressPlan:
    """Plan whether V must be materialized before fused FP8 quantization.

    SageAttention 2.2.0 narrows the fused transpose/pad/permute kernel's input
    strides and pointer-offset terms to 32 bits.  A compact copy is sufficient
    when the logical tensor contains at most 2**32 elements; an output geometry
    that would exceed that address space is rejected before CUDA allocation.
    """

    shape_4d = _as_nonnegative_shape(shape)
    strides_4d = _as_strides(strides)
    if tensor_layout not in {"NHD", "HND"}:
        raise ValueError(f"Unsupported SageAttention tensor layout: {tensor_layout!r}.")
    if not isinstance(pad_to, int) or pad_to <= 0:
        raise ValueError(f"pad_to must be a positive integer, received {pad_to!r}.")

    seq_dim = 1 if tensor_layout == "NHD" else 2
    sequence_length = shape_4d[seq_dim]
    padded_length = ((sequence_length + pad_to - 1) // pad_to) * pad_to
    if padded_length >= UINT32_CAPACITY:
        raise RuntimeError(
            "SageAttention's FP8 CUDA kernel cannot represent the padded "
            f"sequence length {padded_length:,} with uint32 metadata."
        )

    padded_shape = list(shape_4d)
    padded_shape[seq_dim] = padded_length
    padded_numel = math.prod(padded_shape)
    if padded_numel > UINT32_CAPACITY:
        raise RuntimeError(
            "SageAttention's FP8 CUDA kernel cannot address the padded V "
            f"tensor ({padded_numel:,} elements) with uint32 offsets."
        )

    negative_stride = any(stride < 0 for stride in strides_4d)
    max_relative_offset = sum(
        (size - 1) * abs(stride)
        for size, stride in zip(shape_4d, strides_4d)
    )

    reasons: list[str] = []
    if strides_4d[-1] != 1:
        reasons.append("last_stride")
    if negative_stride:
        reasons.append("negative_stride")
    if max_relative_offset >= UINT32_CAPACITY:
        reasons.append("uint32_offset")

    return VAddressPlan(
        shape=shape_4d,
        strides=strides_4d,
        tensor_layout=tensor_layout,
        max_relative_offset=max_relative_offset,
        padded_length=padded_length,
        padded_numel=padded_numel,
        requires_copy=bool(reasons),
        reasons=tuple(reasons),
    )


def prepare_v_fp8(
    tensor: Any,
    *,
    tensor_layout: str = "NHD",
    torch_module: Any | None = None,
    plan: VAddressPlan | None = None,
) -> tuple[Any, VAddressPlan]:
    """Return V unchanged when safe, otherwise force canonical contiguous storage."""

    active_plan = plan or plan_v_fp8(
        tuple(tensor.shape),
        tuple(tensor.stride()),
        tensor_layout=tensor_layout,
    )
    if not active_plan.requires_copy:
        return tensor, active_plan

    if torch_module is None:
        torch_module = importlib.import_module("torch")
    prepared = tensor.clone(memory_format=torch_module.contiguous_format)
    post_plan = plan_v_fp8(
        tuple(prepared.shape),
        tuple(prepared.stride()),
        tensor_layout=tensor_layout,
    )
    if post_plan.requires_copy:
        raise RuntimeError(
            "Failed to materialize V into metadata accepted by SageAttention's "
            f"FP8 CUDA kernel; remaining reasons: {post_plan.reasons!r}."
        )
    return prepared, active_plan


def _resolve_kjnodes_runtime() -> ModuleType:
    """Resolve KJNodes lazily so custom-node import order cannot break loading."""

    try:
        comfy_nodes = importlib.import_module("nodes")
    except Exception as exc:
        raise RuntimeError("ComfyUI's node registry is unavailable.") from exc

    mappings = getattr(comfy_nodes, "NODE_CLASS_MAPPINGS", {})
    kj_class = mappings.get(KJ_NODE_ID)
    if kj_class is None:
        raise RuntimeError(
            "This node requires ComfyUI-KJNodes and its "
            f"'{KJ_NODE_ID}' node. Install or update KJNodes, restart ComfyUI, "
            "and try again."
        )

    module = sys.modules.get(kj_class.__module__)
    if module is None:
        raise RuntimeError(
            "KJNodes is registered, but its Python module cannot be resolved. "
            "Restart ComfyUI and try again."
        )

    required = (
        "torch",
        "mm",
        "_ck",
        "_MiniMaxH3Model",
        "_cuda_archs",
        "HAS_TRITON",
        "_per_thread_int8_i64",
        "per_channel_fp8",
        "_qattn_sm89",
        "sageplus_sm89_available",
    )
    missing = [name for name in required if not hasattr(module, name)]
    if missing:
        raise RuntimeError(
            "The installed KJNodes version is incompatible with this safety "
            f"node; missing runtime symbols: {', '.join(missing)}. Update "
            "KJNodes and restart ComfyUI."
        )
    if getattr(module, "_ck") is None:
        raise RuntimeError(
            "This ComfyUI version does not expose the MiniMax H3 fused kernels "
            "required by KJNodes. Update ComfyUI and restart it."
        )
    if not getattr(module, "HAS_TRITON"):
        raise RuntimeError(
            "KJNodes' MiniMax H3 long-sequence Q/K path requires Triton, but "
            "KJNodes reported HAS_TRITON=False. Fix the Triton installation "
            "used by ComfyUI and restart it."
        )
    if getattr(module, "_qattn_sm89") is None:
        raise RuntimeError(
            "KJNodes could not load SageAttention's SM89 CUDA kernel. Check the "
            "SageAttention installation used by ComfyUI."
        )
    cuda_archs = getattr(module, "_cuda_archs")
    if not cuda_archs or "sm89" not in cuda_archs:
        raise RuntimeError(
            "MiniMax H3 Safe SageAttention Patch currently supports only "
            "NVIDIA SM89 GPUs such as RTX 4090. Use the original KJ node on "
            f"other GPUs. Detected architectures: {cuda_archs!r}."
        )
    return module


def _require_sm89_device(torch_module: Any, device: Any) -> None:
    try:
        capability = tuple(torch_module.cuda.get_device_capability(device))
    except Exception as exc:
        raise RuntimeError(
            "Could not determine the CUDA capability for the MiniMax H3 model device."
        ) from exc
    if capability != (8, 9):
        raise RuntimeError(
            "MiniMax H3 Safe SageAttention Patch currently supports only SM89 "
            f"(RTX 4090-class) execution, but the model is on SM{capability[0]}{capability[1]}."
        )


def _sm89_sageattention(qkv: list[Any], dtype: Any, kj: ModuleType) -> Any:
    """Run KJNodes' SM89 path with V materialized at the safe lifetime point."""

    if len(qkv) != 3:
        raise ValueError(f"Expected Q/K/V, received {len(qkv)} tensors.")
    q, k, v = qkv
    qkv.clear()

    plan = plan_v_fp8(tuple(v.shape), tuple(v.stride()), tensor_layout="NHD")
    head_dim = q.shape[-1]
    tensor_layout = "NHD"
    tensor_layout_code = 0
    is_causal = 0
    qk_quant_granularity = 3
    return_lse = 0
    sm_scale = head_dim**-0.5

    if kj.sageplus_sm89_available:
        pv_accum_dtype = "fp32+fp16"
        quant_v_scale_max = 2.25
    else:
        pv_accum_dtype = "fp32+fp32"
        quant_v_scale_max = 448.0

    k.sub_(k.mean(dim=1, keepdim=True))
    q_int8, q_scale, k_int8, k_scale = kj._per_thread_int8_i64(
        q,
        k,
        tensor_layout=tensor_layout,
        BLKQ=128,
        WARPQ=32,
        BLKK=64,
        WARPK=64,
    )
    del q, k

    v, active_plan = prepare_v_fp8(
        v,
        tensor_layout=tensor_layout,
        torch_module=kj.torch,
        plan=plan,
    )
    if active_plan.requires_copy:
        geometry = (active_plan.shape, active_plan.strides)
        if geometry not in _LOGGED_COPY_GEOMETRIES:
            _LOGGED_COPY_GEOMETRIES.add(geometry)
            gib = v.numel() * v.element_size() / (1024**3)
            LOGGER.warning(
                "Materialized MiniMax H3 V for SageAttention uint32 safety: "
                "shape=%s stride=%s max_offset=%s temporary_copy=%.2f GiB",
                active_plan.shape,
                active_plan.strides,
                f"{active_plan.max_relative_offset:,}",
                gib,
            )

    v_fp8, v_scale, _ = kj.per_channel_fp8(
        v,
        tensor_layout=tensor_layout,
        scale_max=quant_v_scale_max,
        smooth_v=False,
    )
    del v

    output = kj.torch.empty(q_int8.size(), dtype=dtype, device=q_int8.device)
    if pv_accum_dtype == "fp32+fp16":
        kj._qattn_sm89.qk_int8_sv_f8_accum_f16_fuse_v_scale_attn_inst_buf(
            q_int8,
            k_int8,
            v_fp8,
            output,
            q_scale,
            k_scale,
            v_scale,
            tensor_layout_code,
            is_causal,
            qk_quant_granularity,
            sm_scale,
            return_lse,
        )
    else:
        kj._qattn_sm89.qk_int8_sv_f8_accum_f32_fuse_v_scale_attn_inst_buf(
            q_int8,
            k_int8,
            v_fp8,
            output,
            q_scale,
            k_scale,
            v_scale,
            tensor_layout_code,
            is_causal,
            qk_quant_granularity,
            sm_scale,
            return_lse,
        )
    del q_int8, q_scale, k_int8, k_scale, v_fp8, v_scale
    return output


def _build_minimax_forward(kj: ModuleType):
    """Build an isolated MiniMax attention forward bound only to this node."""

    verified_devices: set[str] = set()

    def minimax_safe_forward(self, x, rope_freqs=None, transformer_options=None):
        if isinstance(x, list):
            x = x.pop()
        dtype = x.dtype
        device = x.device
        device_key = str(device)
        if device_key not in verified_devices:
            _require_sm89_device(kj.torch, device)
            verified_devices.add(device_key)
        sequence_length = x.shape[0]

        q, k, v = self.qkv_proj(x).split(self.heads * self.head_dim, dim=-1)
        del x
        q = q.view(1, sequence_length, self.heads, self.head_dim)
        k = k.view(1, sequence_length, self.heads, self.head_dim)
        v = v.view(1, sequence_length, self.heads, self.head_dim)

        if rope_freqs is not None:
            q_weight = kj.mm.cast_to(self.q_norm.weight, device=device)
            k_weight = kj.mm.cast_to(self.k_norm.weight, device=device)
            kj._ck.rms_rope_split_half_(
                q,
                k,
                rope_freqs,
                q_weight,
                k_weight,
                epsilon=self.q_norm.eps,
                rot_dim=rope_freqs.shape[-3] * 2,
            )
        else:
            q = self.q_norm(q)
            k = self.k_norm(k)

        options = transformer_options if isinstance(transformer_options, dict) else {}
        head_groups = min(options.get("minimax_head_chunks", 1), self.heads)
        if head_groups <= 1:
            qkv = [q, k, v]
            del q, k, v
            output = _sm89_sageattention(qkv, dtype, kj)
            return self.out_proj(
                output.view(sequence_length, self.heads * self.head_dim)
            )

        output = kj.torch.empty(
            (sequence_length, self.heads * self.head_dim),
            dtype=dtype,
            device=device,
        )
        output_nhd = output.view(1, sequence_length, self.heads, self.head_dim)
        head_start = 0
        for index in range(head_groups):
            head_end = head_start + self.heads // head_groups
            if index < self.heads % head_groups:
                head_end += 1
            output_nhd[:, :, head_start:head_end] = _sm89_sageattention(
                [
                    q[:, :, head_start:head_end],
                    k[:, :, head_start:head_end],
                    v[:, :, head_start:head_end],
                ],
                dtype,
                kj,
            )
            head_start = head_end
        del q, k, v
        return self.out_proj(output)

    return minimax_safe_forward


class MiniMaxH3SafeSageAttentionPatch:
    """Apply the isolated SM89-safe MiniMax H3 SageAttention forward."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"model": ("MODEL",)}}

    RETURN_TYPES = ("MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "patch"
    CATEGORY = "MiniMaxH3/SageAttention"
    DESCRIPTION = (
        "RTX 4090/SM89-only companion to KJNodes' MiniMax H3 memory-efficient "
        "SageAttention patch. It materializes only V views that would overflow "
        "SageAttention's uint32 FP8 indexing."
    )
    EXPERIMENTAL = True

    def patch(self, model):
        kj = _resolve_kjnodes_runtime()
        model_clone = model.clone()
        diffusion_model = model_clone.get_model_object("diffusion_model")

        minimax_model_type = getattr(kj, "_MiniMaxH3Model")
        if minimax_model_type is not None and not isinstance(
            diffusion_model, minimax_model_type
        ):
            raise RuntimeError(
                "MiniMax H3 Safe SageAttention Patch can only be applied to a "
                "MiniMax H3 model."
            )

        blocks = getattr(diffusion_model, "blocks", None)
        if blocks is None:
            raise RuntimeError("The loaded diffusion model has no MiniMax H3 blocks.")
        invalid_blocks = [
            index for index, block in enumerate(blocks) if not hasattr(block, "attn")
        ]
        if invalid_blocks:
            raise RuntimeError(
                "MiniMax H3 attention blocks are missing at indices: "
                + ", ".join(map(str, invalid_blocks))
            )

        safe_forward = _build_minimax_forward(kj)
        LOGGER.info(
            "Applying isolated SM89-safe SageAttention to %d MiniMax H3 blocks",
            len(blocks),
        )
        for index, block in enumerate(blocks):
            model_clone.add_object_patch(
                f"diffusion_model.blocks.{index}.attn.forward",
                safe_forward.__get__(block.attn, block.attn.__class__),
            )
        return (model_clone,)
