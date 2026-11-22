import threading
import weakref
from collections import OrderedDict

import torch
from .omni_mlp import TritonSwiGLUFunc
from .omni_router import OmniRouterFunc
from .omni_expert import OmniExpertFunc

_is_npu = hasattr(torch, "npu") and torch.npu.is_available()

_NPU_NZ_WEIGHT_CACHE_CAPACITY = 2
_npu_nz_weight_cache = OrderedDict()
_npu_nz_weight_cache_lock = threading.Lock()


def _get_npu_nz_weight(weight: torch.Tensor) -> torch.Tensor:
    """Cache an inference weight in FRACTAL_NZ without changing its values."""
    # Cache synchronization is intentionally limited to the default stream.
    # Training and custom-stream callers retain the ordinary ND path.
    if (
        torch.npu.current_stream().npu_stream
        != torch.npu.default_stream().npu_stream
    ):
        return weight

    key = id(weight)
    version = weight._version
    signature = (
        weight.device.type,
        weight.device.index,
        weight.dtype,
        tuple(weight.shape),
        tuple(weight.stride()),
        weight.untyped_storage().data_ptr(),
        weight.storage_offset(),
    )
    with _npu_nz_weight_cache_lock:
        cached = _npu_nz_weight_cache.get(key)
        if (
            cached is not None
            and cached[0]() is weight
            and cached[1] == version
            and cached[2] == signature
        ):
            _npu_nz_weight_cache.move_to_end(key)
            return cached[3]

        import torch_npu

        # Use an explicitly formatted destination rather than changing the
        # process-wide allow_internal_format option.  copy_ performs the
        # one-time ND->NZ prepack on the current default stream.
        packed = torch_npu.empty_with_format(
            tuple(weight.shape),
            dtype=weight.dtype,
            device=weight.device,
            acl_format=29,
        )
        packed.copy_(weight.detach())

        def remove(dead_ref, *, cache_key=key):
            with _npu_nz_weight_cache_lock:
                current = _npu_nz_weight_cache.get(cache_key)
                if current is not None and current[0] is dead_ref:
                    _npu_nz_weight_cache.pop(cache_key, None)

        weight_ref = weakref.ref(weight, remove)
        _npu_nz_weight_cache[key] = (weight_ref, version, signature, packed)
        _npu_nz_weight_cache.move_to_end(key)
        while len(_npu_nz_weight_cache) > _NPU_NZ_WEIGHT_CACHE_CAPACITY:
            _npu_nz_weight_cache.popitem(last=False)
        return packed


def triton_omni_mlp_func(
    x: torch.Tensor,
    gate_weight: torch.Tensor,
    up_weight: torch.Tensor,
    down_weight: torch.Tensor,
) -> torch.Tensor:
    """
    Omni MLP function using Triton kernels.

    :param x: Input tensor of shape (num_tokens, hidden_size)
    :param gate_weight: Gate weight tensor of shape (intermediate_size, hidden_size)
    :param up_weight: Up weight tensor of shape (intermediate_size, hidden_size)
    :param down_weight: Down weight tensor of shape (hidden_size, intermediate_size)

    :return y: Output tensor of shape (num_tokens, hidden_size)
    """
    swiglu_func = TritonSwiGLUFunc
    if _is_npu:
        from .ascend.omni_mlp import AscendSwiGLUFunc

        swiglu_func = AscendSwiGLUFunc

        # Inference repeatedly uses immutable weights.  Prepacking the two
        # input projections avoids an aclNN ND->NZ transform on every call;
        # the down projection stays ND because changing it alters BF16 Cube
        # rounding relative to the strict reference.
        if (
            gate_weight.shape[0] > 32768
            and gate_weight.dtype == torch.bfloat16
            and up_weight.dtype == torch.bfloat16
            and gate_weight.is_contiguous()
            and up_weight.is_contiguous()
            and not any(
                tensor.requires_grad
                for tensor in (x, gate_weight, up_weight, down_weight)
            )
        ):
            gate_weight = _get_npu_nz_weight(gate_weight)
            up_weight = _get_npu_nz_weight(up_weight)

    return torch.matmul(
        swiglu_func.apply(
            torch.matmul(x, gate_weight.t()),
            torch.matmul(x, up_weight.t()),
        ),
        down_weight.t(),
    )


def triton_omni_router_func(
    router_logits_x: torch.Tensor,
    router_logits_y: torch.Tensor,
    num_expert_sqrt: int,
    num_experts_per_token: int,
):
    """
    Omni router function using triton kernels.

    :param router_logits_x: Router logits for row dimension of shape (num_tokens, num_expert_sqrt)
    :param router_logits_y: Router logits for column dimension of shape (num_tokens, num_expert_sqrt)
    :param num_expert_sqrt: The square root of the number of experts
    :param num_experts_per_token: The number of experts assigned to each token

    :return scores: The routing scores for each token and expert of shape (num_tokens, num_experts_per_token)
    :return indices: The indices of the selected experts for each token of shape (num_tokens, num_experts_per_token)
    """
    router_func = OmniRouterFunc
    if _is_npu:
        from .ascend.omni_router import AscendOmniRouterFunc

        router_func = AscendOmniRouterFunc

    return router_func.apply(
        router_logits_x, router_logits_y, num_expert_sqrt, num_experts_per_token
    )


def triton_omni_expert_func(
    x: torch.Tensor,
    up_weight: torch.Tensor,
    down_weight: torch.Tensor,
    routing_weights: torch.Tensor,
    indices: torch.Tensor,
):
    """
    Omni expert function using triton kernels.

    :param x: Input tensor of shape (num_tokens, hidden_size)
    :param up_weight: Up weight tensor of shape (num_experts, hidden_size)
    :param down_weight: Down weight tensor of shape (num_experts, hidden_size)
    :param routing_weights: Routing weights tensor of shape (num_tokens, num_experts_per_token)
    :param indices: Indices of the selected experts for each token of shape (num_tokens, num_experts_per_token)

    :return y: Output tensor of shape (num_tokens, hidden_size)
    """
    if _is_npu:
        from .ascend.omni_expert import AscendOmniExpertFunc

        return AscendOmniExpertFunc.apply(
            x, up_weight, down_weight, routing_weights, indices
        )
    return OmniExpertFunc.apply(x, up_weight, down_weight, routing_weights, indices)
