"""Ascend entry point for the Omni router Triton implementation.

The router kernels are backend-portable and remain in the common module.  The
autograd entry point lives here so NPU dispatch and future Ascend-specific
specializations do not leak into the common implementation.
"""

import torch
import triton
import triton.language as tl

from .. import utils


@triton.jit
def _ascend_router_cast_indices_kernel(
    I_X64,
    I_Y64,
    I_X32,
    I_Y32,
    numel,
    BLOCK: tl.constexpr,
):
    """Cast both top-k index tensors in one device pass."""
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < numel
    tl.store(I_X32 + offsets, tl.load(I_X64 + offsets, mask=mask), mask=mask)
    tl.store(I_Y32 + offsets, tl.load(I_Y64 + offsets, mask=mask), mask=mask)


@triton.jit
def _ascend_router_forward_heap_kernel(
    S_X,
    S_Y,
    I_X,
    I_Y,
    S,
    INDICES,
    stride_sxm,
    stride_sxn,
    stride_sym,
    stride_syn,
    stride_ixm,
    stride_ixn,
    stride_iym,
    stride_iyn,
    stride_sm,
    stride_sk,
    stride_im,
    stride_ik,
    num_tokens,
    NUM_KEYS: tl.constexpr,
    TOP_K: tl.constexpr,
    BLOCK_K: tl.constexpr,
    TILE_M: tl.constexpr,
):
    """Batched k-way merge of the sorted Cartesian-sum rows."""
    pid = tl.program_id(0)
    offs_m = pid * TILE_M + tl.arange(0, TILE_M)
    offs_k = tl.arange(0, BLOCK_K)
    mask_m = offs_m < num_tokens
    mask_k = offs_k < TOP_K
    mask = mask_m[:, None] & mask_k[None, :]
    scores_x = tl.load(
        S_X + offs_m[:, None] * stride_sxm + offs_k[None, :] * stride_sxn,
        mask=mask,
        other=-float("inf"),
    ).to(tl.float32)
    first_y = tl.load(
        S_Y + offs_m * stride_sym,
        mask=mask_m,
        other=0.0,
    ).to(tl.float32)
    candidates = tl.where(
        mask,
        (scores_x + first_y[:, None]).to(tl.bfloat16).to(tl.float32),
        -float("inf"),
    )
    y_rank = tl.zeros((TILE_M, BLOCK_K), tl.int32)
    for out_rank in range(TOP_K):
        pair_score, x_rank = tl.max(
            candidates,
            axis=1,
            return_indices=True,
            return_indices_tie_break_left=True,
        )
        selected_x = offs_k[None, :] == x_rank[:, None]
        current_y_rank = tl.sum(tl.where(selected_x, y_rank, 0), axis=1)
        global_x = tl.load(
            I_X + offs_m * stride_ixm + x_rank * stride_ixn,
            mask=mask_m,
            other=0,
        )
        global_y = tl.load(
            I_Y + offs_m * stride_iym + current_y_rank * stride_iyn,
            mask=mask_m,
            other=0,
        )
        tl.store(
            S + offs_m * stride_sm + out_rank * stride_sk,
            pair_score,
            mask=mask_m,
        )
        tl.store(
            INDICES + offs_m * stride_im + out_rank * stride_ik,
            global_x * NUM_KEYS + global_y,
            mask=mask_m,
        )
        next_y_rank = current_y_rank + 1
        next_y = tl.load(
            S_Y + offs_m * stride_sym + next_y_rank * stride_syn,
            mask=mask_m & (next_y_rank < TOP_K),
            other=-float("inf"),
        ).to(tl.float32)
        next_candidate = (scores_x + next_y[:, None]).to(tl.bfloat16).to(
            tl.float32
        )
        candidates = tl.where(selected_x, next_candidate, candidates)
        y_rank = tl.where(selected_x, next_y_rank[:, None], y_rank)


def _ascend_omni_router_forward(
    router_logits_x: torch.Tensor,
    router_logits_y: torch.Tensor,
    num_expert_sqrt: int,
    num_experts_per_token: int,
):
    utils.assert_omni_router_fwd_inputs(
        router_logits_x,
        router_logits_y,
        num_expert_sqrt,
        num_experts_per_token,
    )
    num_tokens = router_logits_x.size(0)
    topk = min(num_expert_sqrt, num_experts_per_token)
    topk_scores_x, topk_indices_x = torch.topk(router_logits_x, topk, dim=-1)
    topk_scores_y, topk_indices_y = torch.topk(router_logits_y, topk, dim=-1)
    topk_indices_x_i32 = torch.empty_like(topk_indices_x, dtype=torch.int32)
    topk_indices_y_i32 = torch.empty_like(topk_indices_y, dtype=torch.int32)
    index_numel = topk_indices_x.numel()
    cast_block = 2048
    _ascend_router_cast_indices_kernel[(triton.cdiv(index_numel, cast_block),)](
        topk_indices_x,
        topk_indices_y,
        topk_indices_x_i32,
        topk_indices_y_i32,
        index_numel,
        BLOCK=cast_block,
        num_stages=1,
    )
    topk_indices_x = topk_indices_x_i32
    topk_indices_y = topk_indices_y_i32
    scores = torch.empty(
        (num_tokens, num_experts_per_token),
        device=router_logits_x.device,
        dtype=router_logits_x.dtype,
    )
    indices = torch.empty(
        (num_tokens, num_experts_per_token),
        device=router_logits_x.device,
        dtype=torch.int32,
    )
    block_k = triton.next_power_of_2(topk)
    tile_m = 32
    _ascend_router_forward_heap_kernel[(triton.cdiv(num_tokens, tile_m),)](
        topk_scores_x,
        topk_scores_y,
        topk_indices_x,
        topk_indices_y,
        scores,
        indices,
        topk_scores_x.stride(0),
        topk_scores_x.stride(1),
        topk_scores_y.stride(0),
        topk_scores_y.stride(1),
        topk_indices_x.stride(0),
        topk_indices_x.stride(1),
        topk_indices_y.stride(0),
        topk_indices_y.stride(1),
        scores.stride(0),
        scores.stride(1),
        indices.stride(0),
        indices.stride(1),
        num_tokens,
        NUM_KEYS=num_expert_sqrt,
        TOP_K=topk,
        BLOCK_K=block_k,
        TILE_M=tile_m,
        num_stages=1,
    )
    return scores, indices


@triton.jit
def _ascend_router_backward_dense_kernel(
    DS,
    INDICES,
    DS_X,
    DS_Y,
    stride_dsm,
    stride_dsk,
    stride_im,
    stride_ik,
    stride_dsxm,
    stride_dsxn,
    stride_dsym,
    stride_dsyn,
    num_tokens,
    NUM_EXPERT_SQRT: tl.constexpr,
    NUM_EXPERTS_PER_TOKEN: tl.constexpr,
    IS_POWER_OF_TWO: tl.constexpr,
    LOG_D: tl.constexpr,
    TILE_M: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Reduce one token's selected-expert gradients without atomics.

    A program owns a dense group of token rows, accumulates the selected
    coordinates in fp32, and writes the final bf16 rows directly.  This
    removes the fp32 zero-fill, atomic scatter, and two standalone cast
    kernels used by the portable implementation.
    """
    pid = tl.program_id(0)
    offs_m = pid * TILE_M + tl.arange(0, TILE_M)
    offs_d = tl.arange(0, BLOCK_D)
    mask_m = offs_m < num_tokens
    mask_d = offs_d < NUM_EXPERT_SQRT

    acc_x = tl.zeros((TILE_M, BLOCK_D), dtype=tl.float32)
    acc_y = tl.zeros((TILE_M, BLOCK_D), dtype=tl.float32)
    for k in range(NUM_EXPERTS_PER_TOKEN):
        ds = tl.load(
            DS + offs_m * stride_dsm + k * stride_dsk,
            mask=mask_m,
            other=0.0,
        ).to(tl.float32)
        index = tl.load(
            INDICES + offs_m * stride_im + k * stride_ik,
            mask=mask_m,
            other=0,
        )
        if IS_POWER_OF_TWO:
            ix = index >> LOG_D
            iy = index & (NUM_EXPERT_SQRT - 1)
        else:
            ix = index // NUM_EXPERT_SQRT
            iy = index - ix * NUM_EXPERT_SQRT
        acc_x += tl.where(
            offs_d[None, :] == ix[:, None], ds[:, None], 0.0
        )
        acc_y += tl.where(
            offs_d[None, :] == iy[:, None], ds[:, None], 0.0
        )

    mask = mask_m[:, None] & mask_d[None, :]
    tl.store(
        DS_X + offs_m[:, None] * stride_dsxm + offs_d[None, :] * stride_dsxn,
        acc_x,
        mask=mask,
    )
    tl.store(
        DS_Y + offs_m[:, None] * stride_dsym + offs_d[None, :] * stride_dsyn,
        acc_y,
        mask=mask,
    )


def _ascend_omni_router_backward(
    dscores: torch.Tensor,
    indices: torch.Tensor,
    num_expert_sqrt: int,
):
    num_tokens, num_experts_per_token = dscores.shape
    dscores_x = torch.empty(
        (num_tokens, num_expert_sqrt),
        device=dscores.device,
        dtype=dscores.dtype,
    )
    dscores_y = torch.empty_like(dscores_x)

    if num_expert_sqrt <= 64:
        tile_m = 64
    elif num_expert_sqrt <= 128:
        tile_m = 32
    elif num_experts_per_token <= 16:
        tile_m = 8
    else:
        tile_m = 4
    block_d = triton.next_power_of_2(num_expert_sqrt)
    is_power_of_two = (num_expert_sqrt & (num_expert_sqrt - 1)) == 0
    log_d = num_expert_sqrt.bit_length() - 1
    _ascend_router_backward_dense_kernel[(triton.cdiv(num_tokens, tile_m),)](
        dscores,
        indices,
        dscores_x,
        dscores_y,
        dscores.stride(0),
        dscores.stride(1),
        indices.stride(0),
        indices.stride(1),
        dscores_x.stride(0),
        dscores_x.stride(1),
        dscores_y.stride(0),
        dscores_y.stride(1),
        num_tokens,
        NUM_EXPERT_SQRT=num_expert_sqrt,
        NUM_EXPERTS_PER_TOKEN=num_experts_per_token,
        IS_POWER_OF_TWO=is_power_of_two,
        LOG_D=log_d,
        TILE_M=tile_m,
        BLOCK_D=block_d,
        num_stages=1,
    )
    return dscores_x, dscores_y


class AscendOmniRouterFunc(torch.autograd.Function):
    @staticmethod
    @utils.ensure_contiguous
    def forward(
        ctx,
        router_logits_x,
        router_logits_y,
        num_expert_sqrt,
        num_experts_per_token,
    ):
        scores, indices = _ascend_omni_router_forward(
            router_logits_x,
            router_logits_y,
            num_expert_sqrt,
            num_experts_per_token,
        )
        ctx.save_for_backward(indices)
        ctx.num_expert_sqrt = num_expert_sqrt
        return scores, indices

    @staticmethod
    @utils.ensure_contiguous
    def backward(ctx, dscores, dindices):
        (indices,) = ctx.saved_tensors
        drouter_logits_x, drouter_logits_y = _ascend_omni_router_backward(
            dscores,
            indices,
            ctx.num_expert_sqrt,
        )
        return drouter_logits_x, drouter_logits_y, None, None


__all__ = ["AscendOmniRouterFunc"]
