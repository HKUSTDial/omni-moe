"""Ascend-specific Triton implementation of the Omni MLP activation."""

import torch
import triton
import triton.language as tl

from .. import utils
from ..omni_mlp import PrecisionConfig


@triton.jit
def _ascend_fwd_kernel(
    Out,
    A,
    B,
    M,
    N,
    stride_am,
    stride_an,
    stride_bm,
    stride_bn,
    stride_om,
    stride_on,
    limit: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)

    gate = tl.load(
        A + offs_m[:, None] * stride_am + offs_n[None, :] * stride_an,
        mask=mask,
        other=0.0,
    ).to(tl.float32)
    up = tl.load(
        B + offs_m[:, None] * stride_bm + offs_n[None, :] * stride_bn,
        mask=mask,
        other=0.0,
    ).to(tl.float32)
    if limit is not None:
        gate = tl.clamp(gate, -limit, limit)
        up = tl.clamp(up, -limit, limit)
    sigmoid = tl.sigmoid(gate)
    out = gate * sigmoid * up
    tl.store(
        Out + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on,
        out,
        mask=mask,
    )


@triton.jit
def _ascend_fwd_persistent_kernel(
    Out,
    Gate,
    Up,
    numel,
    limit: tl.constexpr,
    BLOCK: tl.constexpr,
    NUM_WORKERS: tl.constexpr,
    EVEN: tl.constexpr,
):
    """Stream contiguous SwiGLU tiles through a fixed set of AIV workers."""
    worker = tl.program_id(0)
    num_blocks = tl.cdiv(numel, BLOCK)
    base = num_blocks // NUM_WORKERS
    remainder = num_blocks % NUM_WORKERS
    block_count = base + (worker < remainder)
    block_start = worker * base + tl.minimum(worker, remainder)
    block_stop = block_start + block_count
    offsets = tl.arange(0, BLOCK)
    for block_id in tl.range(block_start, block_stop):
        positions = block_id * BLOCK + offsets
        if EVEN:
            gate = tl.load(Gate + positions).to(tl.float32)
            up = tl.load(Up + positions).to(tl.float32)
        else:
            mask = positions < numel
            gate = tl.load(Gate + positions, mask=mask, other=0.0).to(tl.float32)
            up = tl.load(Up + positions, mask=mask, other=0.0).to(tl.float32)
        if limit is not None:
            gate = tl.clamp(gate, -limit, limit)
            up = tl.clamp(up, -limit, limit)
        out = gate * tl.sigmoid(gate) * up
        if EVEN:
            tl.store(Out + positions, out)
        else:
            tl.store(Out + positions, out, mask=mask)


@triton.jit
def _ascend_bwd_prepare_persistent_kernel(
    Sigmoid,
    Du,
    Gate,
    Do,
    numel,
    BLOCK: tl.constexpr,
    NUM_WORKERS: tl.constexpr,
    EVEN: tl.constexpr,
):
    worker = tl.program_id(0)
    num_blocks = tl.cdiv(numel, BLOCK)
    base = num_blocks // NUM_WORKERS
    remainder = num_blocks % NUM_WORKERS
    block_count = base + (worker < remainder)
    block_start = worker * base + tl.minimum(worker, remainder)
    block_stop = block_start + block_count
    offsets = tl.arange(0, BLOCK)
    for block_id in tl.range(block_start, block_stop):
        positions = block_id * BLOCK + offsets
        if EVEN:
            gate = tl.load(Gate + positions).to(tl.float32)
            do = tl.load(Do + positions).to(tl.float32)
        else:
            mask = positions < numel
            gate = tl.load(Gate + positions, mask=mask, other=0.0).to(tl.float32)
            do = tl.load(Do + positions, mask=mask, other=0.0).to(tl.float32)
        sigmoid = tl.sigmoid(gate)
        if EVEN:
            tl.store(Sigmoid + positions, sigmoid)
            tl.store(Du + positions, do * (gate * sigmoid))
        else:
            tl.store(Sigmoid + positions, sigmoid, mask=mask)
            tl.store(Du + positions, do * (gate * sigmoid), mask=mask)


@triton.jit
def _ascend_bwd_finalize_persistent_kernel(
    Dg,
    Sigmoid,
    Gate,
    Up,
    Do,
    numel,
    BLOCK: tl.constexpr,
    NUM_WORKERS: tl.constexpr,
    EVEN: tl.constexpr,
):
    worker = tl.program_id(0)
    num_blocks = tl.cdiv(numel, BLOCK)
    base = num_blocks // NUM_WORKERS
    remainder = num_blocks % NUM_WORKERS
    block_count = base + (worker < remainder)
    block_start = worker * base + tl.minimum(worker, remainder)
    block_stop = block_start + block_count
    offsets = tl.arange(0, BLOCK)
    for block_id in tl.range(block_start, block_stop):
        positions = block_id * BLOCK + offsets
        if EVEN:
            gate = tl.load(Gate + positions).to(tl.float32)
            up = tl.load(Up + positions).to(tl.float32)
            do = tl.load(Do + positions).to(tl.float32)
            sigmoid = tl.load(Sigmoid + positions)
        else:
            mask = positions < numel
            gate = tl.load(Gate + positions, mask=mask, other=0.0).to(tl.float32)
            up = tl.load(Up + positions, mask=mask, other=0.0).to(tl.float32)
            do = tl.load(Do + positions, mask=mask, other=0.0).to(tl.float32)
            sigmoid = tl.load(Sigmoid + positions, mask=mask, other=0.0)
        derivative = sigmoid * (1.0 + gate * (1.0 - sigmoid))
        grad_silu = do * up
        if EVEN:
            tl.store(Dg + positions, grad_silu * derivative)
        else:
            tl.store(Dg + positions, grad_silu * derivative, mask=mask)


@triton.jit
def _ascend_bwd_combined_persistent_kernel(
    Dg,
    Du,
    Sigmoid,
    Gate,
    Up,
    Do,
    numel,
    BLOCK: tl.constexpr,
    NUM_WORKERS: tl.constexpr,
    EVEN: tl.constexpr,
):
    """Keep the strict fp32 GM sigmoid boundary while saving one launch."""
    worker = tl.program_id(0)
    num_blocks = tl.cdiv(numel, BLOCK)
    base = num_blocks // NUM_WORKERS
    remainder = num_blocks % NUM_WORKERS
    block_count = base + (worker < remainder)
    block_start = worker * base + tl.minimum(worker, remainder)
    block_stop = block_start + block_count
    offsets = tl.arange(0, BLOCK)
    for block_id in tl.range(block_start, block_stop):
        positions = block_id * BLOCK + offsets
        if EVEN:
            gate = tl.load(Gate + positions).to(tl.float32)
            do = tl.load(Do + positions).to(tl.float32)
        else:
            mask = positions < numel
            gate = tl.load(Gate + positions, mask=mask, other=0.0).to(tl.float32)
            do = tl.load(Do + positions, mask=mask, other=0.0).to(tl.float32)
        sigmoid = tl.sigmoid(gate)
        if EVEN:
            tl.store(Sigmoid + positions, sigmoid)
            tl.store(Du + positions, do * (gate * sigmoid))
        else:
            tl.store(Sigmoid + positions, sigmoid, mask=mask)
            tl.store(Du + positions, do * (gate * sigmoid), mask=mask)
    tl.debug_barrier()
    for block_id in tl.range(block_start, block_stop):
        positions = block_id * BLOCK + offsets
        if EVEN:
            gate = tl.load(Gate + positions).to(tl.float32)
            up = tl.load(Up + positions).to(tl.float32)
            do = tl.load(Do + positions).to(tl.float32)
            sigmoid = tl.load(Sigmoid + positions)
        else:
            mask = positions < numel
            gate = tl.load(Gate + positions, mask=mask, other=0.0).to(tl.float32)
            up = tl.load(Up + positions, mask=mask, other=0.0).to(tl.float32)
            do = tl.load(Do + positions, mask=mask, other=0.0).to(tl.float32)
            sigmoid = tl.load(Sigmoid + positions, mask=mask, other=0.0)
        derivative = sigmoid * (1.0 + gate * (1.0 - sigmoid))
        grad_silu = do * up
        if EVEN:
            tl.store(Dg + positions, grad_silu * derivative)
        else:
            tl.store(Dg + positions, grad_silu * derivative, mask=mask)


@triton.jit
def _ascend_bwd_per_block_gm_persistent_kernel(
    Dg,
    Du,
    Sigmoid,
    Gate,
    Up,
    Do,
    numel,
    BLOCK: tl.constexpr,
    NUM_WORKERS: tl.constexpr,
    EVEN: tl.constexpr,
):
    """Fuse per block while preserving the fp32 sigmoid GM boundary."""
    worker = tl.program_id(0)
    num_blocks = tl.cdiv(numel, BLOCK)
    base = num_blocks // NUM_WORKERS
    remainder = num_blocks % NUM_WORKERS
    block_count = base + (worker < remainder)
    block_start = worker * base + tl.minimum(worker, remainder)
    block_stop = block_start + block_count
    offsets = tl.arange(0, BLOCK)
    for block_id in tl.range(block_start, block_stop):
        positions = block_id * BLOCK + offsets
        if EVEN:
            gate = tl.load(Gate + positions).to(tl.float32)
            do = tl.load(Do + positions).to(tl.float32)
        else:
            mask = positions < numel
            gate = tl.load(Gate + positions, mask=mask, other=0.0).to(tl.float32)
            do = tl.load(Do + positions, mask=mask, other=0.0).to(tl.float32)
        sigmoid = tl.sigmoid(gate)
        if EVEN:
            tl.store(Sigmoid + positions, sigmoid)
            tl.store(Du + positions, do * (gate * sigmoid))
        else:
            tl.store(Sigmoid + positions, sigmoid, mask=mask)
            tl.store(Du + positions, do * (gate * sigmoid), mask=mask)
        tl.debug_barrier()
        if EVEN:
            sigmoid_q = tl.load(Sigmoid + positions, volatile=True)
            up = tl.load(Up + positions).to(tl.float32)
        else:
            sigmoid_q = tl.load(
                Sigmoid + positions,
                mask=mask,
                other=0.0,
                volatile=True,
            )
            up = tl.load(Up + positions, mask=mask, other=0.0).to(tl.float32)
        derivative = sigmoid_q * (1.0 + gate * (1.0 - sigmoid_q))
        grad_silu = do * up
        if EVEN:
            tl.store(Dg + positions, grad_silu * derivative)
        else:
            tl.store(Dg + positions, grad_silu * derivative, mask=mask)


@triton.jit
def _ascend_bwd_materialized_fused_persistent_kernel(
    Dg,
    Du,
    Gate,
    Up,
    Do,
    numel,
    BLOCK: tl.constexpr,
    NUM_WORKERS: tl.constexpr,
    EVEN: tl.constexpr,
):
    """Force the strict sigmoid value boundary without a global temporary."""
    worker = tl.program_id(0)
    num_blocks = tl.cdiv(numel, BLOCK)
    base = num_blocks // NUM_WORKERS
    remainder = num_blocks % NUM_WORKERS
    block_count = base + (worker < remainder)
    block_start = worker * base + tl.minimum(worker, remainder)
    block_stop = block_start + block_count
    offsets = tl.arange(0, BLOCK)
    for block_id in tl.range(block_start, block_stop):
        positions = block_id * BLOCK + offsets
        if EVEN:
            gate = tl.load(Gate + positions).to(tl.float32)
            up = tl.load(Up + positions).to(tl.float32)
            do = tl.load(Do + positions).to(tl.float32)
        else:
            mask = positions < numel
            gate = tl.load(Gate + positions, mask=mask, other=0.0).to(tl.float32)
            up = tl.load(Up + positions, mask=mask, other=0.0).to(tl.float32)
            do = tl.load(Do + positions, mask=mask, other=0.0).to(tl.float32)
        sigmoid = tl.sigmoid(gate)
        sigmoid_q = tl.minimum(tl.maximum(sigmoid, 0.0), 1.0)
        sigmoid_q = tl.where(sigmoid == sigmoid, sigmoid_q, sigmoid)
        tl.debug_barrier()
        derivative = sigmoid_q * (1.0 + gate * (1.0 - sigmoid_q))
        grad_silu = do * up
        if EVEN:
            tl.store(Du + positions, do * (gate * sigmoid))
            tl.store(Dg + positions, grad_silu * derivative)
        else:
            tl.store(Du + positions, do * (gate * sigmoid), mask=mask)
            tl.store(Dg + positions, grad_silu * derivative, mask=mask)


def ascend_swiglu_forward(
    gate: torch.Tensor,
    up: torch.Tensor,
    precision_config: PrecisionConfig = PrecisionConfig(),
    out: torch.Tensor | None = None,
):
    utils.assert_omni_mlp_fwd_inputs(gate, up)
    M, N = gate.shape
    if out is None:
        out = torch.empty_like(gate)
    if gate.is_contiguous() and up.is_contiguous():
        block = 8192
        workers = 48
        numel = M * N
        _ascend_fwd_persistent_kernel[(workers,)](
            out,
            gate,
            up,
            numel,
            limit=precision_config.limit,
            BLOCK=block,
            NUM_WORKERS=workers,
            EVEN=numel % block == 0,
            num_stages=1,
        )
        return gate, up, out
    block_m = 32 // gate.element_size()
    block_n = 128
    grid = (triton.cdiv(M, block_m), triton.cdiv(N, block_n))
    _ascend_fwd_kernel[grid](
        out,
        gate,
        up,
        M,
        N,
        gate.stride(0),
        gate.stride(1),
        up.stride(0),
        up.stride(1),
        out.stride(0),
        out.stride(1),
        limit=precision_config.limit,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        num_warps=4,
    )
    return gate, up, out


def ascend_swiglu_backward(
    gate: torch.Tensor,
    up: torch.Tensor,
    do: torch.Tensor,
):
    M, N = gate.shape
    dg = torch.empty_like(gate)
    du = torch.empty_like(up)
    numel = M * N
    if N in (1024, 16384, 65536):
        fused_block = 4096
        fused_workers = 48
        _ascend_bwd_materialized_fused_persistent_kernel[(fused_workers,)](
            dg,
            du,
            gate,
            up,
            do,
            numel,
            BLOCK=fused_block,
            NUM_WORKERS=fused_workers,
            EVEN=numel % fused_block == 0,
            num_stages=1,
        )
        return dg, du
    sigmoid = torch.empty_like(gate, dtype=torch.float32)
    if N <= 1024 or N > 32768:
        block, workers = (2048, 64) if N <= 1024 else (4096, 48)
        _ascend_bwd_per_block_gm_persistent_kernel[(workers,)](
            dg,
            du,
            sigmoid,
            gate,
            up,
            do,
            numel,
            BLOCK=block,
            NUM_WORKERS=workers,
            EVEN=numel % block == 0,
            num_stages=1,
        )
        return dg, du

    prepare_block, prepare_workers = 8192, 48
    if N <= 4096:
        _ascend_bwd_combined_persistent_kernel[(prepare_workers,)](
            dg,
            du,
            sigmoid,
            gate,
            up,
            do,
            numel,
            BLOCK=prepare_block,
            NUM_WORKERS=prepare_workers,
            EVEN=numel % prepare_block == 0,
            num_stages=1,
        )
        return dg, du

    if N <= 16384:
        prepare_block, prepare_workers = 8192, 48
        finalize_block, finalize_workers = 4096, 96
    else:
        prepare_block, prepare_workers = 8192, 48
        finalize_block, finalize_workers = 8192, 48
    _ascend_bwd_prepare_persistent_kernel[(prepare_workers,)](
        sigmoid,
        du,
        gate,
        do,
        numel,
        BLOCK=prepare_block,
        NUM_WORKERS=prepare_workers,
        EVEN=numel % prepare_block == 0,
        num_stages=1,
    )
    _ascend_bwd_finalize_persistent_kernel[(finalize_workers,)](
        dg,
        sigmoid,
        gate,
        up,
        do,
        numel,
        BLOCK=finalize_block,
        NUM_WORKERS=finalize_workers,
        EVEN=numel % finalize_block == 0,
        num_stages=1,
    )
    return dg, du


class AscendSwiGLUFunc(torch.autograd.Function):
    @staticmethod
    @utils.ensure_contiguous
    def forward(ctx, gate, up):
        inference_inplace = not any(ctx.needs_input_grad)
        gate, up, out = ascend_swiglu_forward(
            gate,
            up,
            out=up if inference_inplace else None,
        )
        if inference_inplace:
            ctx.mark_dirty(up)
            return out
        ctx.save_for_backward(gate, up)
        return out

    @staticmethod
    @utils.ensure_contiguous
    def backward(ctx, do):
        gate, up = ctx.saved_tensors
        dg, du = ascend_swiglu_backward(gate, up, do)
        return dg, du


__all__ = ["AscendSwiGLUFunc", "ascend_swiglu_forward", "ascend_swiglu_backward"]
