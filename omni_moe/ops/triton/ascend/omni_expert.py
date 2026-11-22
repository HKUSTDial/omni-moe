"""
Hybrid expert computation for Ascend NPU.

Design rationale:
- Forward: Uses Triton Cube-dot kernels for both selected-expert matmuls so
  BF16 accumulation and rounding match the Ascend PyTorch reference exactly.
- Backward: Uses token-parallel Triton kernels that fuse gradient computation
  and avoid materializing the full selected-expert tensors.

Ascend 910C constraints:
- 32 AI Cores, coreDim limit = 65535 (total grid blocks)
- Unified Buffer (UB) = 192KiB per AI Core
- DMA engine for efficient bulk memory operations (gather/scatter)
- Cube unit for matrix operations (matmul, GEMV)
- Vector unit for element-wise operations (used by Triton)
"""

import torch
import triton
from triton import language as tl

from .. import utils


@triton.jit
def _ascend_states_dot_kernel(
    GatesPad,
    W_down,
    Out,
    Indices,
    stride_gpm,
    stride_gpn,
    stride_gpk,
    stride_wdk,
    stride_wdn,
    stride_om,
    stride_on,
    stride_im,
    stride_ik,
    top_k: tl.constexpr,
    hidden_size: tl.constexpr,
    BLOCK_N: tl.constexpr,
    DOT_M: tl.constexpr,
):
    """Apply routing gates and combine selected experts with a Cube dot."""
    token = tl.program_id(0)
    offs_m = tl.arange(0, DOT_M)
    offs_k = tl.arange(0, top_k)
    mask_k = offs_k < top_k

    expert_ids = tl.load(
        Indices + token * stride_im + offs_k * stride_ik,
        mask=mask_k,
        other=0,
    )
    gates = tl.load(
        GatesPad
        + token * stride_gpm
        + offs_m[:, None] * stride_gpn
        + offs_k[None, :] * stride_gpk,
        mask=mask_k[None, :],
        other=0.0,
    )
    for n_start in range(0, hidden_size, BLOCK_N):
        offs_d = n_start + tl.arange(0, BLOCK_N)
        mask_d = offs_d < hidden_size
        down_weights = tl.load(
            W_down
            + expert_ids[:, None] * stride_wdk
            + offs_d[None, :] * stride_wdn,
            mask=mask_k[:, None] & mask_d[None, :],
            other=0.0,
        )
        states = tl.dot(gates, down_weights)
        tl.store(
            Out
            + token * stride_om
            + offs_m[:, None] * 0
            + offs_d[None, :] * stride_on,
            states,
            mask=(offs_m[:, None] == 0) & mask_d[None, :],
        )


@triton.jit
def _ascend_persistent_states_dot_kernel(
    GatesPad,
    W_down,
    Out,
    Indices,
    stride_gpm,
    stride_gpn,
    stride_gpk,
    stride_wdk,
    stride_wdn,
    stride_om,
    stride_on,
    stride_im,
    stride_ik,
    num_tokens,
    top_k: tl.constexpr,
    hidden_size: tl.constexpr,
    BLOCK_N: tl.constexpr,
    DOT_M: tl.constexpr,
    NUM_WORKERS: tl.constexpr,
):
    """Persistent form used to bound per-program Cube workspace."""
    worker_id = tl.program_id(0)
    worker_span = (num_tokens + NUM_WORKERS - 1) // NUM_WORKERS
    token_start = worker_id * worker_span
    token_stop = tl.minimum(token_start + worker_span, num_tokens)
    offs_m = tl.arange(0, DOT_M)
    offs_k = tl.arange(0, top_k)
    mask_k = offs_k < top_k
    for token in tl.range(token_start, token_stop):
        expert_ids = tl.load(
            Indices + token * stride_im + offs_k * stride_ik,
            mask=mask_k,
            other=0,
        )
        gates = tl.load(
            GatesPad
            + token * stride_gpm
            + offs_m[:, None] * stride_gpn
            + offs_k[None, :] * stride_gpk,
            mask=mask_k[None, :],
            other=0.0,
        )
        for n_start in range(0, hidden_size, BLOCK_N):
            offs_d = n_start + tl.arange(0, BLOCK_N)
            mask_d = offs_d < hidden_size
            down_weights = tl.load(
                W_down
                + expert_ids[:, None] * stride_wdk
                + offs_d[None, :] * stride_wdn,
                mask=mask_k[:, None] & mask_d[None, :],
                other=0.0,
            )
            states = tl.dot(gates, down_weights)
            tl.store(
                Out
                + token * stride_om
                + offs_m[:, None] * 0
                + offs_d[None, :] * stride_on,
                states,
                mask=(offs_m[:, None] == 0) & mask_d[None, :],
            )


@triton.jit
def _ascend_scores_gates_compact_kernel(
    X,
    W_up,
    G,
    GatesPad,
    Scores,
    Indices,
    stride_xm,
    stride_xn,
    stride_wuk,
    stride_wun,
    stride_gm,
    stride_gk,
    stride_gpm,
    stride_gpn,
    stride_gpk,
    stride_sm,
    stride_sk,
    stride_im,
    stride_ik,
    top_k: tl.constexpr,
    hidden_size: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    DOT_N: tl.constexpr,
    DOT_M: tl.constexpr,
):
    """Compute scalar scores/gates without materializing repeated Cube columns."""
    token = tl.program_id(0)
    offs_d = tl.arange(0, BLOCK_D)
    mask_d = offs_d < hidden_size
    hidden = tl.load(
        X + token * stride_xm + offs_d * stride_xn,
        mask=mask_d,
        other=0.0,
    )
    hidden = tl.broadcast_to(hidden[:, None], (BLOCK_D, DOT_N))
    for m_start in range(0, top_k, BLOCK_M):
        offs_m = m_start + tl.arange(0, BLOCK_M)
        mask_m = offs_m < top_k
        expert_ids = tl.load(
            Indices + token * stride_im + offs_m * stride_ik,
            mask=mask_m,
            other=0,
        )
        weights = tl.load(
            W_up + expert_ids[:, None] * stride_wuk + offs_d[None, :] * stride_wun,
            mask=mask_m[:, None] & mask_d[None, :],
            other=0.0,
        )
        score_matrix = tl.dot(weights, hidden)
        routing = tl.load(
            G + token * stride_gm + offs_m * stride_gk,
            mask=mask_m,
            other=0.0,
        )
        score = tl.max(score_matrix, axis=1).to(routing.dtype)
        score_fp32 = score.to(tl.float32)
        silu = (score_fp32 * tl.sigmoid(score_fp32)).to(routing.dtype)
        gates = (silu * routing).to(routing.dtype)
        offs_r = tl.arange(0, DOT_M)
        tl.store(
            GatesPad
            + token * stride_gpm
            + offs_r[:, None] * stride_gpn
            + offs_m[None, :] * stride_gpk,
            gates[None, :],
            mask=(offs_r[:, None] < DOT_M) & mask_m[None, :],
        )
        tl.store(
            Scores + token * stride_sm + offs_m * stride_sk,
            score,
            mask=mask_m,
        )


@triton.jit
def _ascend_persistent_scores_gates_compact_kernel(
    X,
    W_up,
    G,
    GatesPad,
    Scores,
    Indices,
    stride_xm,
    stride_xn,
    stride_wuk,
    stride_wun,
    stride_gm,
    stride_gk,
    stride_gpm,
    stride_gpn,
    stride_gpk,
    stride_sm,
    stride_sk,
    stride_im,
    stride_ik,
    num_tokens,
    top_k: tl.constexpr,
    hidden_size: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    DOT_N: tl.constexpr,
    DOT_M: tl.constexpr,
    NUM_WORKERS: tl.constexpr,
):
    """Persistent form used to bound per-program Cube workspace."""
    worker_id = tl.program_id(0)
    worker_span = (num_tokens + NUM_WORKERS - 1) // NUM_WORKERS
    token_start = worker_id * worker_span
    token_stop = tl.minimum(token_start + worker_span, num_tokens)
    offs_d = tl.arange(0, BLOCK_D)
    mask_d = offs_d < hidden_size
    for token in tl.range(token_start, token_stop):
        hidden = tl.load(
            X + token * stride_xm + offs_d * stride_xn,
            mask=mask_d,
            other=0.0,
        )
        hidden = tl.broadcast_to(hidden[:, None], (BLOCK_D, DOT_N))
        for m_start in range(0, top_k, BLOCK_M):
            offs_m = m_start + tl.arange(0, BLOCK_M)
            mask_m = offs_m < top_k
            expert_ids = tl.load(
                Indices + token * stride_im + offs_m * stride_ik,
                mask=mask_m,
                other=0,
            )
            weights = tl.load(
                W_up
                + expert_ids[:, None] * stride_wuk
                + offs_d[None, :] * stride_wun,
                mask=mask_m[:, None] & mask_d[None, :],
                other=0.0,
            )
            score_matrix = tl.dot(weights, hidden)
            routing = tl.load(
                G + token * stride_gm + offs_m * stride_gk,
                mask=mask_m,
                other=0.0,
            )
            score = tl.max(score_matrix, axis=1).to(routing.dtype)
            score_fp32 = score.to(tl.float32)
            silu = (score_fp32 * tl.sigmoid(score_fp32)).to(routing.dtype)
            gates = (silu * routing).to(routing.dtype)
            offs_r = tl.arange(0, DOT_M)
            tl.store(
                GatesPad
                + token * stride_gpm
                + offs_r[:, None] * stride_gpn
                + offs_m[None, :] * stride_gpk,
                gates[None, :],
                mask=(offs_r[:, None] < DOT_M) & mask_m[None, :],
            )
            tl.store(
                Scores + token * stride_sm + offs_m * stride_sk,
                score,
                mask=mask_m,
            )


@triton.jit
def _ascend_selected_dot_kernel(
    X,
    W,
    Scores,
    G,
    dSilu,
    dG,
    Gates,
    Indices,
    stride_xm,
    stride_xn,
    stride_wk,
    stride_wn,
    stride_sm,
    stride_sk,
    stride_gm,
    stride_gk,
    stride_dim,
    stride_dik,
    stride_drm,
    stride_drk,
    stride_gtm,
    stride_gtk,
    stride_im,
    stride_ik,
    top_k: tl.constexpr,
    hidden_size: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    DOT_N: tl.constexpr,
):
    """Compute selected row-vector dot products with Cube accumulation."""
    token = tl.program_id(0)
    offs_d = tl.arange(0, BLOCK_D)
    mask_d = offs_d < hidden_size
    x = tl.load(
        X + token * stride_xm + offs_d * stride_xn,
        mask=mask_d,
        other=0.0,
    )
    x = tl.broadcast_to(x[:, None], (BLOCK_D, DOT_N))
    for m_start in range(0, top_k, BLOCK_M):
        offs_m = m_start + tl.arange(0, BLOCK_M)
        mask_m = offs_m < top_k
        expert_ids = tl.load(
            Indices + token * stride_im + offs_m * stride_ik,
            mask=mask_m,
            other=0,
        )
        weights = tl.load(
            W + expert_ids[:, None] * stride_wk + offs_d[None, :] * stride_wn,
            mask=mask_m[:, None] & mask_d[None, :],
            other=0.0,
        )
        dots = tl.dot(weights, x)
        scores = tl.load(
            Scores + token * stride_sm + offs_m * stride_sk,
            mask=mask_m,
            other=0.0,
        )
        routing = tl.load(
            G + token * stride_gm + offs_m * stride_gk,
            mask=mask_m,
            other=0.0,
        )
        # Preserve the explicit BF16 materialization formerly provided by the
        # dgate tensor between this Cube dot and the elementwise gate kernel.
        # Every Cube output column sees the same broadcast input vector.  The
        # Ascend frontend does not support scalar indexing into a tensor, so a
        # row reduction extracts that identical value without arithmetic.
        dgate = tl.max(dots, axis=1).to(routing.dtype)
        scores_fp32 = scores.to(tl.float32)
        sigmoid = tl.sigmoid(scores_fp32)
        silu = (scores_fp32 * sigmoid).to(scores.dtype)
        drouting = (dgate * silu).to(routing.dtype)
        grad_silu = (dgate * routing).to(routing.dtype)
        gates = (silu * routing).to(routing.dtype)
        tl.store(
            dG + token * stride_drm + offs_m * stride_drk,
            drouting,
            mask=mask_m,
        )
        tl.store(
            dSilu + token * stride_dim + offs_m * stride_dik,
            grad_silu,
            mask=mask_m,
        )
        tl.store(
            Gates + token * stride_gtm + offs_m * stride_gtk,
            gates,
            mask=mask_m,
        )


@triton.jit
def _ascend_persistent_selected_dot_kernel(
    X,
    W,
    Scores,
    G,
    dSilu,
    dG,
    Gates,
    Indices,
    stride_xm,
    stride_xn,
    stride_wk,
    stride_wn,
    stride_sm,
    stride_sk,
    stride_gm,
    stride_gk,
    stride_dim,
    stride_dik,
    stride_drm,
    stride_drk,
    stride_gtm,
    stride_gtk,
    stride_im,
    stride_ik,
    num_tokens,
    top_k: tl.constexpr,
    hidden_size: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    DOT_N: tl.constexpr,
    NUM_WORKERS: tl.constexpr,
):
    worker_id = tl.program_id(0)
    worker_span = (num_tokens + NUM_WORKERS - 1) // NUM_WORKERS
    token_start = worker_id * worker_span
    token_stop = tl.minimum(token_start + worker_span, num_tokens)
    offs_d = tl.arange(0, BLOCK_D)
    mask_d = offs_d < hidden_size
    for token in tl.range(token_start, token_stop):
        x = tl.load(
            X + token * stride_xm + offs_d * stride_xn,
            mask=mask_d,
            other=0.0,
        )
        x = tl.broadcast_to(x[:, None], (BLOCK_D, DOT_N))
        for m_start in range(0, top_k, BLOCK_M):
            offs_m = m_start + tl.arange(0, BLOCK_M)
            mask_m = offs_m < top_k
            expert_ids = tl.load(
                Indices + token * stride_im + offs_m * stride_ik,
                mask=mask_m,
                other=0,
            )
            weights = tl.load(
                W
                + expert_ids[:, None] * stride_wk
                + offs_d[None, :] * stride_wn,
                mask=mask_m[:, None] & mask_d[None, :],
                other=0.0,
            )
            dots = tl.dot(weights, x)
            scores = tl.load(
                Scores + token * stride_sm + offs_m * stride_sk,
                mask=mask_m,
                other=0.0,
            )
            routing = tl.load(
                G + token * stride_gm + offs_m * stride_gk,
                mask=mask_m,
                other=0.0,
            )
            dgate = tl.max(dots, axis=1).to(routing.dtype)
            scores_fp32 = scores.to(tl.float32)
            sigmoid = tl.sigmoid(scores_fp32)
            silu = (scores_fp32 * sigmoid).to(scores.dtype)
            drouting = (dgate * silu).to(routing.dtype)
            grad_silu = (dgate * routing).to(routing.dtype)
            gates = (silu * routing).to(routing.dtype)
            tl.store(
                dG + token * stride_drm + offs_m * stride_drk,
                drouting,
                mask=mask_m,
            )
            tl.store(
                dSilu + token * stride_dim + offs_m * stride_dik,
                grad_silu,
                mask=mask_m,
            )
            tl.store(
                Gates + token * stride_gtm + offs_m * stride_gtk,
                gates,
                mask=mask_m,
            )


@triton.jit
def _ascend_silu_backward_kernel(
    Scores,
    dSilu,
    dScores,
    dScoresPad,
    stride_sm,
    stride_sk,
    stride_dim,
    stride_dik,
    stride_dsm,
    stride_dsk,
    stride_dpm,
    stride_dpn,
    stride_dpk,
    top_k: tl.constexpr,
    DOT_M: tl.constexpr,
    WRITE_PAD: tl.constexpr,
):
    """Apply SiLU backward after the BF16 upstream gradient is materialized."""
    token = tl.program_id(0)
    offs_k = tl.arange(0, top_k)
    mask_k = offs_k < top_k
    scores = tl.load(
        Scores + token * stride_sm + offs_k * stride_sk,
        mask=mask_k,
        other=0.0,
    ).to(tl.float32)
    dsilu = tl.load(
        dSilu + token * stride_dim + offs_k * stride_dik,
        mask=mask_k,
        other=0.0,
    ).to(tl.float32)
    sigmoid = tl.sigmoid(scores)
    derivative = sigmoid * (1.0 + scores * (1.0 - sigmoid))
    dscores = dsilu * derivative
    tl.store(
        dScores + token * stride_dsm + offs_k * stride_dsk,
        dscores,
        mask=mask_k,
    )
    if WRITE_PAD:
        offs_m = tl.arange(0, DOT_M)
        tl.store(
            dScoresPad
            + token * stride_dpm
            + offs_m[:, None] * stride_dpn
            + offs_k[None, :] * stride_dpk,
            dscores[None, :],
            mask=(offs_m[:, None] < DOT_M) & mask_k[None, :],
        )


@triton.jit
def _ascend_broadcast_rows_kernel(
    dScores,
    dScoresPad,
    stride_dsm,
    stride_dsk,
    stride_dpm,
    stride_dpn,
    stride_dpk,
    top_k: tl.constexpr,
    DOT_M: tl.constexpr,
):
    """Broadcast one BF16 score-gradient row for the Cube matmul input."""
    token = tl.program_id(0)
    offs_m = tl.arange(0, DOT_M)
    offs_k = tl.arange(0, top_k)
    dscores = tl.load(
        dScores + token * stride_dsm + offs_k * stride_dsk,
        mask=offs_k < top_k,
        other=0.0,
    )
    tl.store(
        dScoresPad
        + token * stride_dpm
        + offs_m[:, None] * stride_dpn
        + offs_k[None, :] * stride_dpk,
        dscores[None, :],
        mask=(offs_m[:, None] < DOT_M) & (offs_k[None, :] < top_k),
    )


# Backward kernel A: Fused dgs + dx
# Grid: (num_tokens,) — one block per token
# Each block loads dO[t,:] once, iterates over top_k experts:
#   1. dgs = dot(dO[t,:], w_down[idx,:])
#   2. dg[t,k] = dgs * silu(score[t,k])
#   3. ds[t,k] = dgs * g[t,k] * dsilu(score[t,k])
#   4. dx[t,:] += ds[t,k] * w_up[idx,:]
# Backward kernel B: Fused dw_up + dw_down
# Grid: (num_tokens * top_k,) — one block per selected expert pair
# Each block handles one pair so the Ascend atomic stream has no loop-carried
# write dependency:
#   dw_up[idx, :] += ds[t,k] * x[t, :]
#   dw_down[idx, :] += gate[t,k] * dO[t, :]
@triton.jit
def _ascend_build_expert_lists_serial_kernel(
    Indices,
    Counts,
    PairTable,
    stride_im,
    stride_ik,
    num_pairs: tl.constexpr,
    top_k: tl.constexpr,
    TABLE_CAPACITY: tl.constexpr,
):
    for pair_id in tl.range(0, num_pairs):
        token_id = pair_id // top_k
        slot = pair_id % top_k
        expert_id = tl.load(Indices + token_id * stride_im + slot * stride_ik)
        expert_slot = tl.load(Counts + expert_id)
        tl.store(
            PairTable + expert_id * TABLE_CAPACITY + expert_slot,
            pair_id,
            mask=expert_slot < TABLE_CAPACITY,
        )
        tl.store(Counts + expert_id, expert_slot + 1)


@triton.jit
def _ascend_zero_i32_kernel(Buffer, numel, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(Buffer + offsets, 0, mask=offsets < numel)


@triton.jit
def _ascend_persistent_zero_weight_grads_kernel(
    dWUp,
    dWDown,
    numel,
    BLOCK: tl.constexpr,
    NUM_WORKERS: tl.constexpr,
):
    worker = tl.program_id(0)
    num_blocks = (numel + BLOCK - 1) // BLOCK
    worker_span = (num_blocks + NUM_WORKERS - 1) // NUM_WORKERS
    block_start = worker * worker_span
    block_stop = tl.minimum(block_start + worker_span, num_blocks)
    offsets = tl.arange(0, BLOCK)
    for block_id in tl.range(block_start, block_stop):
        positions = block_id * BLOCK + offsets
        mask = positions < numel
        tl.store(dWUp + positions, 0.0, mask=mask)
        tl.store(dWDown + positions, 0.0, mask=mask)


@triton.jit
def _ascend_radix_prefix_chunks_kernel(
    ChunkCounts,
    ChunkOffsets,
    BinTotals,
    num_chunks,
    NUM_BINS: tl.constexpr,
    CHUNK_BLOCK: tl.constexpr,
    BIN_VEC: tl.constexpr,
):
    """Exclusive prefix of each radix bin across stable input chunks."""
    bin_ids = tl.program_id(0) * BIN_VEC + tl.arange(0, BIN_VEC)
    bin_mask = bin_ids < NUM_BINS
    chunks = tl.arange(0, CHUNK_BLOCK)
    mask = (chunks[:, None] < num_chunks) & bin_mask[None, :]
    counts = tl.load(
        ChunkCounts + chunks[:, None] * NUM_BINS + bin_ids[None, :],
        mask=mask,
        other=0,
    )
    inclusive = tl.cumsum(counts, axis=0)
    tl.store(
        ChunkOffsets + chunks[:, None] * NUM_BINS + bin_ids[None, :],
        inclusive - counts,
        mask=mask,
    )
    tl.store(
        BinTotals + bin_ids,
        tl.sum(counts, axis=0),
        mask=bin_mask,
    )


@triton.jit
def _ascend_radix_bin_bases_kernel(
    BinTotals,
    BinBases,
    NUM_BINS: tl.constexpr,
):
    """Exclusive prefix of the 256 global digit totals."""
    bins = tl.arange(0, NUM_BINS)
    totals = tl.load(BinTotals + bins)
    inclusive = tl.cumsum(totals, axis=0)
    tl.store(BinBases + bins, inclusive - totals)


@triton.jit
def _ascend_radix_init_packed_kernel(
    Indices,
    Packed,
    num_pairs,
    BLOCK: tl.constexpr,
):
    pair_ids = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = pair_ids < num_pairs
    experts = tl.load(Indices + pair_ids, mask=mask, other=0)
    tl.store(Packed + pair_ids, (experts << 15) | pair_ids, mask=mask)


@triton.jit
def _ascend_radix_rank_packed_kernel(
    Packed,
    Indices,
    PairRanks,
    ChunkCounts,
    num_pairs,
    SHIFT: tl.constexpr,
    CHUNK_PAIRS: tl.constexpr,
    SCAN_PAIRS: tl.constexpr,
    NUM_BINS: tl.constexpr,
    INIT_PACKED: tl.constexpr,
):
    chunk_id = tl.program_id(0)
    chunk_start = chunk_id * CHUNK_PAIRS
    chunk_offsets = tl.arange(0, CHUNK_PAIRS)
    positions = chunk_start + chunk_offsets
    mask = positions < num_pairs
    if INIT_PACKED:
        experts = tl.load(Indices + positions, mask=mask, other=0)
        packed = (experts << 15) | positions
    else:
        packed = tl.load(Packed + positions, mask=mask, other=0)
    digits = (packed >> (15 + SHIFT)) & (NUM_BINS - 1)
    ranks = tl.zeros([CHUNK_PAIRS], dtype=tl.int32)
    counts = tl.zeros([NUM_BINS], dtype=tl.int32)
    scan_offsets = tl.arange(0, SCAN_PAIRS)
    bins = tl.arange(0, NUM_BINS)
    for scan_start in range(0, CHUNK_PAIRS, SCAN_PAIRS):
        scan_positions = chunk_start + scan_start + scan_offsets
        scan_mask = scan_positions < num_pairs
        if INIT_PACKED:
            scan_experts = tl.load(
                Indices + scan_positions,
                mask=scan_mask,
                other=0,
            )
            scan_packed = (scan_experts << 15) | scan_positions
        else:
            scan_packed = tl.load(
                Packed + scan_positions,
                mask=scan_mask,
                other=0,
            )
        scan_digits = (scan_packed >> (15 + SHIFT)) & (NUM_BINS - 1)
        same = (digits[:, None] == scan_digits[None, :]) & scan_mask[None, :]
        ranks += tl.sum(
            (
                same
                & ((scan_start + scan_offsets)[None, :] < chunk_offsets[:, None])
            ).to(tl.int32),
            axis=1,
        )
        counts += tl.sum(
            (
                (scan_digits[:, None] == bins[None, :])
                & scan_mask[:, None]
            ).to(tl.int32),
            axis=0,
        )
    tl.store(PairRanks + positions, ranks, mask=mask)
    tl.store(ChunkCounts + chunk_id * NUM_BINS + bins, counts)


@triton.jit
def _ascend_radix_scatter_packed_kernel(
    PackedIn,
    Indices,
    PairRanks,
    ChunkOffsets,
    BinBases,
    PackedOut,
    num_pairs,
    SHIFT: tl.constexpr,
    CHUNK_PAIRS: tl.constexpr,
    NUM_BINS: tl.constexpr,
    INIT_PACKED: tl.constexpr,
):
    chunk_id = tl.program_id(0)
    offsets = tl.arange(0, CHUNK_PAIRS)
    positions = chunk_id * CHUNK_PAIRS + offsets
    mask = positions < num_pairs
    if INIT_PACKED:
        experts = tl.load(Indices + positions, mask=mask, other=0)
        packed = (experts << 15) | positions
    else:
        packed = tl.load(PackedIn + positions, mask=mask, other=0)
    ranks = tl.load(PairRanks + positions, mask=mask, other=0)
    digits = (packed >> (15 + SHIFT)) & (NUM_BINS - 1)
    previous = tl.load(
        ChunkOffsets + chunk_id * NUM_BINS + digits,
        mask=mask,
        other=0,
    )
    bases = tl.load(BinBases + digits, mask=mask, other=0)
    tl.store(PackedOut + bases + previous + ranks, packed, mask=mask)


@triton.jit
def _ascend_sorted_packed_bounds_kernel(
    SortedPacked,
    ExpertStarts,
    ExpertEnds,
    num_pairs,
    BLOCK: tl.constexpr,
):
    positions = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = positions < num_pairs
    packed = tl.load(SortedPacked + positions, mask=valid, other=0)
    keys = packed >> 15
    previous_packed = tl.load(
        SortedPacked + positions - 1,
        mask=valid & (positions > 0),
        other=0,
    )
    following_packed = tl.load(
        SortedPacked + positions + 1,
        mask=valid & (positions + 1 < num_pairs),
        other=0,
    )
    previous = previous_packed >> 15
    following = following_packed >> 15
    is_first = valid & ((positions == 0) | (keys != previous))
    is_last = valid & ((positions + 1 == num_pairs) | (keys != following))
    tl.store(ExpertStarts + keys, positions, mask=is_first)
    tl.store(ExpertEnds + keys, positions + 1, mask=is_last)


@triton.jit
def _ascend_sorted_expert_counts_kernel(
    ExpertStarts,
    ExpertEnds,
    ExpertCounts,
    num_experts,
    BLOCK: tl.constexpr,
):
    experts = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = experts < num_experts
    starts = tl.load(ExpertStarts + experts, mask=mask, other=0)
    ends = tl.load(ExpertEnds + experts, mask=mask, other=0)
    tl.store(ExpertCounts + experts, ends - starts, mask=mask)


@triton.jit
def _ascend_init_pair_table_kernel(
    PairTable, ExpertCounts, ExpertLocks, numel, num_experts, BLOCK: tl.constexpr
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(PairTable + offsets, -1, mask=offsets < numel)
    tl.store(ExpertCounts + offsets, 0, mask=offsets < num_experts)
    tl.store(ExpertLocks + offsets, 0, mask=offsets < num_experts)


@triton.jit
def _ascend_expert_prefix_blocks_kernel(
    ExpertCounts,
    ExpertStarts,
    BlockSums,
    num_experts,
    BLOCK: tl.constexpr,
):
    block_id = tl.program_id(0)
    offsets = block_id * BLOCK + tl.arange(0, BLOCK)
    counts = tl.load(
        ExpertCounts + offsets, mask=offsets < num_experts, other=0
    ).to(tl.int32)
    inclusive = tl.cumsum(counts, axis=0)
    tl.store(
        ExpertStarts + offsets,
        inclusive - counts,
        mask=offsets < num_experts,
    )
    tl.store(BlockSums + block_id, tl.sum(counts, axis=0))


@triton.jit
def _ascend_expert_prefix_block_bases_kernel(
    BlockSums,
    BlockBases,
    num_blocks: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.arange(0, BLOCK)
    sums = tl.load(BlockSums + offsets, mask=offsets < num_blocks, other=0)
    inclusive = tl.cumsum(sums, axis=0)
    tl.store(BlockBases + offsets, inclusive - sums, mask=offsets < num_blocks)


@triton.jit
def _ascend_add_expert_prefix_bases_kernel(
    ExpertStarts,
    BlockBases,
    num_experts,
    BLOCK: tl.constexpr,
):
    block_id = tl.program_id(0)
    offsets = block_id * BLOCK + tl.arange(0, BLOCK)
    starts = tl.load(
        ExpertStarts + offsets, mask=offsets < num_experts, other=0
    )
    base = tl.load(BlockBases + block_id)
    tl.store(ExpertStarts + offsets, starts + base, mask=offsets < num_experts)


@triton.jit
def _ascend_reduce_expert_weight_grads_kernel(
    X,
    Gates,
    dScores,
    dO,
    PairTable,
    SortedKeys,
    ExpertStarts,
    ExpertCounts,
    dWUp,
    dWDown,
    stride_xm,
    stride_xn,
    stride_gtm,
    stride_gtk,
    stride_dsm,
    stride_dsk,
    stride_dom,
    stride_don,
    stride_dwuk,
    stride_dwun,
    stride_dwdk,
    stride_dwdn,
    expert_offset,
    num_experts,
    num_pairs: tl.constexpr,
    top_k: tl.constexpr,
    hidden_size: tl.constexpr,
    BLOCK_N: tl.constexpr,
    EXPERTS_PER_ROW: tl.constexpr,
    TABLE_CAPACITY: tl.constexpr,
    CORE_NUM: tl.constexpr,
    BATCH_SIZE: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    SORTED_PAIRS: tl.constexpr,
    ACTIVE_SORTED_POSITIONS: tl.constexpr,
    PACKED_SORTED: tl.constexpr,
):
    program_expert = (
        expert_offset + tl.program_id(0) * EXPERTS_PER_ROW + tl.program_id(1)
    )
    if ACTIVE_SORTED_POSITIONS:
        sorted_position_id = program_expert
        expert_id = tl.load(
            SortedKeys + sorted_position_id,
            mask=sorted_position_id < num_pairs,
            other=0,
        )
        if PACKED_SORTED:
            expert_id = expert_id >> 15
    else:
        sorted_position_id = 0
        expert_id = program_expert
    offs_d = tl.program_id(2) * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_d = offs_d < hidden_size
    expert_start = tl.load(
        ExpertStarts + expert_id, mask=expert_id < num_experts, other=0
    )
    expert_count = tl.load(
        ExpertCounts + expert_id, mask=expert_id < num_experts, other=0
    )
    if ACTIVE_SORTED_POSITIONS:
        active_program = (
            (sorted_position_id < num_pairs)
            & (sorted_position_id == expert_start)
            & (expert_count > 0)
        )
    else:
        active_program = expert_id < num_experts
    front_core_length: tl.constexpr = (num_pairs + CORE_NUM - 1) // CORE_NUM
    tail_core_length: tl.constexpr = num_pairs // CORE_NUM
    front_core_count: tl.constexpr = num_pairs - tail_core_length * CORE_NUM
    front_total: tl.constexpr = front_core_count * front_core_length

    final_up = tl.zeros([BLOCK_N], dtype=tl.float32)
    final_down = tl.zeros([BLOCK_N], dtype=tl.float32)
    core_up = tl.zeros([BLOCK_N], dtype=tl.float32)
    core_down = tl.zeros([BLOCK_N], dtype=tl.float32)
    segment_up = tl.zeros([BLOCK_N], dtype=tl.float32)
    segment_down = tl.zeros([BLOCK_N], dtype=tl.float32)
    group_up = tl.zeros([BLOCK_N], dtype=tl.float32)
    group_down = tl.zeros([BLOCK_N], dtype=tl.float32)
    group_count = 0
    previous_core = 0
    loop_count = tl.where(
        active_program, tl.minimum(expert_count, TABLE_CAPACITY), 0
    )
    for pair_slot in tl.range(0, loop_count):
        if SORTED_PAIRS:
            pair = tl.load(
                PairTable + expert_start + pair_slot,
                mask=expert_id < num_experts,
                other=-1,
            )
            if PACKED_SORTED:
                pair = pair & 32767
        else:
            pair = tl.load(
                PairTable + expert_id * TABLE_CAPACITY + pair_slot,
                mask=expert_id < num_experts,
                other=-1,
            )
        token = pair // top_k
        slot = pair % top_k
        sorted_position = expert_start + pair_slot
        core_id = tl.where(
            sorted_position < front_total,
            sorted_position // front_core_length,
            front_core_count
            + (sorted_position - front_total) // tail_core_length,
        )
        core_start = tl.where(
            core_id < front_core_count,
            core_id * front_core_length,
            front_total + (core_id - front_core_count) * tail_core_length,
        )
        starts_segment = (pair_slot > 0) & (
            (core_id != previous_core)
            | (((sorted_position - core_start) % BATCH_SIZE) == 0)
        )
        flush_group = (group_count == GROUP_SIZE) | starts_segment
        segment_up += tl.where(flush_group, group_up, 0.0)
        segment_down += tl.where(flush_group, group_down, 0.0)
        group_up = tl.where(flush_group, 0.0, group_up)
        group_down = tl.where(flush_group, 0.0, group_down)
        group_count = tl.where(flush_group, 0, group_count)

        flush_segment = starts_segment
        core_up = tl.where(flush_segment, segment_up + core_up, core_up)
        core_down = tl.where(flush_segment, segment_down + core_down, core_down)
        segment_up = tl.where(flush_segment, 0.0, segment_up)
        segment_down = tl.where(flush_segment, 0.0, segment_down)

        flush_core = flush_segment & (core_id != previous_core)
        final_up = tl.where(flush_core, final_up + core_up, final_up)
        final_down = tl.where(flush_core, final_down + core_down, final_down)
        core_up = tl.where(flush_core, 0.0, core_up)
        core_down = tl.where(flush_core, 0.0, core_down)
        ds = tl.load(
            dScores + token * stride_dsm + slot * stride_dsk,
        )
        gate = tl.load(
            Gates + token * stride_gtm + slot * stride_gtk,
        )
        x = tl.load(
            X + token * stride_xm + offs_d * stride_xn,
            mask=mask_d,
            other=0.0,
        )
        do = tl.load(
            dO + token * stride_dom + offs_d * stride_don,
            mask=mask_d,
            other=0.0,
        )
        # Match the BF16 contribution tensors produced by the former Cube
        # materialization kernel before following the exact FP32 reduction
        # order below.
        up_contribution = (ds.to(tl.float32) * x.to(tl.float32)).to(x.dtype)
        down_contribution = (
            gate.to(tl.float32) * do.to(tl.float32)
        ).to(do.dtype)
        group_up += up_contribution.to(tl.float32)
        group_down += down_contribution.to(tl.float32)
        group_count += 1
        previous_core = core_id

    segment_up += group_up
    segment_down += group_down
    core_up += segment_up
    core_down += segment_down
    final_up += core_up
    final_down += core_down
    tl.store(
        dWUp + expert_id * stride_dwuk + offs_d * stride_dwun,
        final_up,
        mask=active_program & mask_d,
    )
    tl.store(
        dWDown + expert_id * stride_dwdk + offs_d * stride_dwdn,
        final_down,
        mask=active_program & mask_d,
    )


@triton.jit
def _ascend_persistent_simple_weight_grads_kernel(
    X,
    Gates,
    dScores,
    dO,
    SortedPacked,
    ExpertStarts,
    ExpertCounts,
    dWUp,
    dWDown,
    stride_xm,
    stride_xn,
    stride_gtm,
    stride_gtk,
    stride_dsm,
    stride_dsk,
    stride_dom,
    stride_don,
    stride_dwuk,
    stride_dwun,
    stride_dwdk,
    stride_dwdn,
    work_extent,
    num_experts,
    num_pairs: tl.constexpr,
    top_k: tl.constexpr,
    hidden_size: tl.constexpr,
    BLOCK_N: tl.constexpr,
    NUM_WORKERS: tl.constexpr,
    ACTIVE_SORTED_POSITIONS: tl.constexpr,
):
    """Reduce sparse expert runs with one ordered FP32 accumulator."""
    worker_id = tl.program_id(0)
    offs_d = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_d = offs_d < hidden_size
    worker_span = (work_extent + NUM_WORKERS - 1) // NUM_WORKERS
    worker_start = worker_id * worker_span
    worker_stop = tl.minimum(worker_start + worker_span, work_extent)

    for work_id in tl.range(worker_start, worker_stop):
        if ACTIVE_SORTED_POSITIONS:
            packed_head = tl.load(
                SortedPacked + work_id,
                mask=work_id < num_pairs,
                other=0,
            )
            expert_id = packed_head >> 15
            previous_packed = tl.load(
                SortedPacked + work_id - 1,
                mask=(work_id > 0) & (work_id < num_pairs),
                other=0,
            )
            previous_expert = previous_packed >> 15
            active_program = (work_id < num_pairs) & (
                (work_id == 0) | (expert_id != previous_expert)
            )
            expert_start = work_id
            expert_count = tl.load(
                ExpertCounts + expert_id,
                mask=active_program & (expert_id < num_experts),
                other=0,
            )
        else:
            expert_id = work_id
            expert_start = tl.load(
                ExpertStarts + expert_id,
                mask=expert_id < num_experts,
                other=0,
            )
            expert_count = tl.load(
                ExpertCounts + expert_id,
                mask=expert_id < num_experts,
                other=0,
            )
            active_program = expert_id < num_experts

        simple_program = active_program & (expert_count > 0)
        final_up = tl.zeros([BLOCK_N], dtype=tl.float32)
        final_down = tl.zeros([BLOCK_N], dtype=tl.float32)
        loop_count = tl.where(simple_program, expert_count, 0)
        for pair_slot in tl.range(0, loop_count):
            packed = tl.load(SortedPacked + expert_start + pair_slot)
            pair = packed & 32767
            token = pair // top_k
            slot = pair % top_k
            ds = tl.load(dScores + token * stride_dsm + slot * stride_dsk)
            gate = tl.load(Gates + token * stride_gtm + slot * stride_gtk)
            x = tl.load(
                X + token * stride_xm + offs_d * stride_xn,
                mask=mask_d,
                other=0.0,
            )
            do = tl.load(
                dO + token * stride_dom + offs_d * stride_don,
                mask=mask_d,
                other=0.0,
            )
            up_contribution = (
                ds.to(tl.float32) * x.to(tl.float32)
            ).to(x.dtype)
            down_contribution = (
                gate.to(tl.float32) * do.to(tl.float32)
            ).to(do.dtype)
            final_up += up_contribution.to(tl.float32)
            final_down += down_contribution.to(tl.float32)
        tl.store(
            dWUp + expert_id * stride_dwuk + offs_d * stride_dwun,
            final_up,
            mask=simple_program & mask_d,
        )
        tl.store(
            dWDown + expert_id * stride_dwdk + offs_d * stride_dwdn,
            final_down,
            mask=simple_program & mask_d,
        )


@triton.jit
def _ascend_persistent_weight_grads_kernel(
    X,
    Gates,
    dScores,
    dO,
    SortedPacked,
    ExpertStarts,
    ExpertCounts,
    dWUp,
    dWDown,
    stride_xm,
    stride_xn,
    stride_gtm,
    stride_gtk,
    stride_dsm,
    stride_dsk,
    stride_dom,
    stride_don,
    stride_dwuk,
    stride_dwun,
    stride_dwdk,
    stride_dwdn,
    work_extent,
    num_experts,
    num_pairs: tl.constexpr,
    top_k: tl.constexpr,
    hidden_size: tl.constexpr,
    BLOCK_N: tl.constexpr,
    NUM_WORKERS: tl.constexpr,
    TABLE_CAPACITY: tl.constexpr,
    CORE_NUM: tl.constexpr,
    BATCH_SIZE: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    ACTIVE_SORTED_POSITIONS: tl.constexpr,
):
    worker_id = tl.program_id(0)
    offs_d = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_d = offs_d < hidden_size
    front_core_length: tl.constexpr = (num_pairs + CORE_NUM - 1) // CORE_NUM
    tail_core_length: tl.constexpr = num_pairs // CORE_NUM
    front_core_count: tl.constexpr = num_pairs - tail_core_length * CORE_NUM
    front_total: tl.constexpr = front_core_count * front_core_length
    worker_span = (work_extent + NUM_WORKERS - 1) // NUM_WORKERS
    worker_start = worker_id * worker_span
    worker_stop = tl.minimum(worker_start + worker_span, work_extent)

    for work_id in tl.range(worker_start, worker_stop):
        if ACTIVE_SORTED_POSITIONS:
            sorted_position_id = work_id
            packed_head = tl.load(
                SortedPacked + sorted_position_id,
                mask=sorted_position_id < num_pairs,
                other=0,
            )
            expert_id = packed_head >> 15
            previous_packed = tl.load(
                SortedPacked + sorted_position_id - 1,
                mask=(sorted_position_id > 0)
                & (sorted_position_id < num_pairs),
                other=0,
            )
            previous_expert = previous_packed >> 15
            active_program = (
                (sorted_position_id < num_pairs)
                & (
                    (sorted_position_id == 0)
                    | (expert_id != previous_expert)
                )
            )
            expert_start = sorted_position_id
            expert_count = tl.load(
                ExpertCounts + expert_id,
                mask=active_program & (expert_id < num_experts),
                other=0,
            )
        else:
            sorted_position_id = 0
            expert_id = work_id
            expert_start = tl.load(
                ExpertStarts + expert_id,
                mask=expert_id < num_experts,
                other=0,
            )
            expert_count = tl.load(
                ExpertCounts + expert_id,
                mask=expert_id < num_experts,
                other=0,
            )
            active_program = expert_id < num_experts

        final_up = tl.zeros([BLOCK_N], dtype=tl.float32)
        final_down = tl.zeros([BLOCK_N], dtype=tl.float32)
        core_up = tl.zeros([BLOCK_N], dtype=tl.float32)
        core_down = tl.zeros([BLOCK_N], dtype=tl.float32)
        segment_up = tl.zeros([BLOCK_N], dtype=tl.float32)
        segment_down = tl.zeros([BLOCK_N], dtype=tl.float32)
        group_up = tl.zeros([BLOCK_N], dtype=tl.float32)
        group_down = tl.zeros([BLOCK_N], dtype=tl.float32)
        group_count = 0
        previous_core = 0
        loop_count = tl.where(
            active_program, tl.minimum(expert_count, TABLE_CAPACITY), 0
        )
        for pair_slot in tl.range(0, loop_count):
            packed = tl.load(
                SortedPacked + expert_start + pair_slot,
                mask=expert_id < num_experts,
                other=0,
            )
            pair = packed & 32767
            token = pair // top_k
            slot = pair % top_k
            sorted_position = expert_start + pair_slot
            core_id = tl.where(
                sorted_position < front_total,
                sorted_position // front_core_length,
                front_core_count
                + (sorted_position - front_total) // tail_core_length,
            )
            core_start = tl.where(
                core_id < front_core_count,
                core_id * front_core_length,
                front_total + (core_id - front_core_count) * tail_core_length,
            )
            starts_segment = (pair_slot > 0) & (
                (core_id != previous_core)
                | (((sorted_position - core_start) % BATCH_SIZE) == 0)
            )
            flush_group = (group_count == GROUP_SIZE) | starts_segment
            segment_up += tl.where(flush_group, group_up, 0.0)
            segment_down += tl.where(flush_group, group_down, 0.0)
            group_up = tl.where(flush_group, 0.0, group_up)
            group_down = tl.where(flush_group, 0.0, group_down)
            group_count = tl.where(flush_group, 0, group_count)
            core_up = tl.where(starts_segment, segment_up + core_up, core_up)
            core_down = tl.where(starts_segment, segment_down + core_down, core_down)
            segment_up = tl.where(starts_segment, 0.0, segment_up)
            segment_down = tl.where(starts_segment, 0.0, segment_down)
            flush_core = starts_segment & (core_id != previous_core)
            final_up = tl.where(flush_core, final_up + core_up, final_up)
            final_down = tl.where(flush_core, final_down + core_down, final_down)
            core_up = tl.where(flush_core, 0.0, core_up)
            core_down = tl.where(flush_core, 0.0, core_down)
            ds = tl.load(dScores + token * stride_dsm + slot * stride_dsk)
            gate = tl.load(Gates + token * stride_gtm + slot * stride_gtk)
            x = tl.load(
                X + token * stride_xm + offs_d * stride_xn,
                mask=mask_d,
                other=0.0,
            )
            do = tl.load(
                dO + token * stride_dom + offs_d * stride_don,
                mask=mask_d,
                other=0.0,
            )
            up_contribution = (
                ds.to(tl.float32) * x.to(tl.float32)
            ).to(x.dtype)
            down_contribution = (
                gate.to(tl.float32) * do.to(tl.float32)
            ).to(do.dtype)
            group_up += up_contribution.to(tl.float32)
            group_down += down_contribution.to(tl.float32)
            group_count += 1
            previous_core = core_id

        segment_up += group_up
        segment_down += group_down
        core_up += segment_up
        core_down += segment_down
        final_up += core_up
        final_down += core_down
        tl.store(
            dWUp + expert_id * stride_dwuk + offs_d * stride_dwun,
            final_up,
            mask=active_program & mask_d,
        )
        tl.store(
            dWDown + expert_id * stride_dwdk + offs_d * stride_dwdn,
            final_down,
            mask=active_program & mask_d,
        )


def _ascend_build_expert_routing_plan(
    indices: torch.Tensor,
    num_experts: int,
):
    """Build the stable packed expert order shared by forward and backward."""
    num_pairs = indices.numel()
    if num_experts <= 1024:
        chunk_pairs = 64
        num_bins = 32
        passes = ((0, 32, 64), (5, 32, 64))
    elif num_experts <= 4096:
        chunk_pairs = 64
        num_bins = 64
        passes = ((0, 64, 64), (6, 64, 64))
    elif num_experts <= 16384:
        chunk_pairs = 64
        num_bins = 128
        passes = ((0, 128, 64), (7, 128, 64))
    else:
        chunk_pairs = 32
        num_bins = 256
        passes = ((0, 256, 32), (8, 256, 32))

    num_chunks = triton.cdiv(num_pairs, chunk_pairs)
    chunk_block = triton.next_power_of_2(num_chunks)
    packed_a = torch.empty((num_pairs,), device=indices.device, dtype=torch.int32)
    packed_b = torch.empty_like(packed_a)
    pair_ranks = torch.empty_like(packed_a)
    chunk_counts = torch.empty(
        (num_chunks, num_bins), device=indices.device, dtype=torch.int32
    )
    chunk_offsets = torch.empty_like(chunk_counts)
    bin_totals = torch.empty((num_bins,), device=indices.device, dtype=torch.int32)
    bin_bases = torch.empty_like(bin_totals)
    expert_starts = torch.empty(
        (num_experts,), device=indices.device, dtype=torch.int32
    )
    expert_ends = torch.empty_like(expert_starts)
    expert_counts = torch.empty_like(expert_starts)
    meta_block = 256
    _ascend_zero_i32_kernel[(triton.cdiv(num_experts, meta_block),)](
        expert_starts, num_experts, BLOCK=meta_block
    )
    _ascend_zero_i32_kernel[(triton.cdiv(num_experts, meta_block),)](
        expert_ends, num_experts, BLOCK=meta_block
    )
    init_block = 256
    _ascend_radix_init_packed_kernel[(triton.cdiv(num_pairs, init_block),)](
        indices, packed_a, num_pairs, BLOCK=init_block
    )
    grid = (num_chunks,)
    for shift, pass_num_bins, scan_pairs in passes:
        _ascend_radix_rank_packed_kernel[grid](
            packed_a,
            indices,
            pair_ranks,
            chunk_counts,
            num_pairs,
            SHIFT=shift,
            CHUNK_PAIRS=chunk_pairs,
            SCAN_PAIRS=scan_pairs,
            NUM_BINS=pass_num_bins,
            INIT_PACKED=False,
            num_stages=3,
        )
        prefix_vec = 8 if num_chunks > 512 else 16
        _ascend_radix_prefix_chunks_kernel[
            (triton.cdiv(pass_num_bins, prefix_vec),)
        ](
            chunk_counts,
            chunk_offsets,
            bin_totals,
            num_chunks,
            NUM_BINS=pass_num_bins,
            CHUNK_BLOCK=chunk_block,
            BIN_VEC=prefix_vec,
            num_stages=3,
        )
        _ascend_radix_bin_bases_kernel[(1,)](
            bin_totals, bin_bases, NUM_BINS=pass_num_bins, num_stages=1
        )
        _ascend_radix_scatter_packed_kernel[grid](
            packed_a,
            indices,
            pair_ranks,
            chunk_offsets,
            bin_bases,
            packed_b,
            num_pairs,
            SHIFT=shift,
            CHUNK_PAIRS=chunk_pairs,
            NUM_BINS=pass_num_bins,
            INIT_PACKED=False,
            num_stages=2,
        )
        packed_a, packed_b = packed_b, packed_a

    bounds_block = 1024
    _ascend_sorted_packed_bounds_kernel[(triton.cdiv(num_pairs, bounds_block),)](
        packed_a,
        expert_starts,
        expert_ends,
        num_pairs,
        BLOCK=bounds_block,
    )
    _ascend_sorted_expert_counts_kernel[
        (triton.cdiv(num_experts, meta_block),)
    ](
        expert_starts,
        expert_ends,
        expert_counts,
        num_experts,
        BLOCK=meta_block,
    )
    return packed_a, expert_starts, expert_counts


def ascend_expert_forward(
    hidden_states: torch.Tensor,
    up_weight: torch.Tensor,
    down_weight: torch.Tensor,
    routing_weights: torch.Tensor,
    indices: torch.Tensor,
):
    """
    Expert forward for Ascend NPU using Triton kernels only.

    The first kernel uses the Cube dot pipeline to reproduce the BF16 score
    matmul.  The second kernel applies SiLU/routing weights and reduces the
    selected down embeddings in fixed-size expert tiles.

    :param hidden_states: (num_tokens, hidden_size) bf16
    :param up_weight: (num_experts, hidden_size) bf16
    :param down_weight: (num_experts, hidden_size) bf16
    :param routing_weights: (num_tokens, top_k) bf16
    :param indices: (num_tokens, top_k) int32
    :return: (output, scores) where output is (num_tokens, hidden_size) bf16,
             scores is (num_tokens, top_k) bf16 (saved for backward)
    """
    num_tokens, hidden_size = hidden_states.shape
    top_k = indices.shape[1]

    # Match the two BF16 matmul materialization points in the reference path.
    scores = torch.empty(
        (num_tokens, top_k),
        device=hidden_states.device,
        dtype=hidden_states.dtype,
    )
    out = torch.empty_like(hidden_states)

    # BLOCK_D must be power-of-2 >= hidden_size
    BLOCK_D = triton.next_power_of_2(hidden_size)

    grid = (num_tokens,)
    PERSISTENT_WORKERS = 24
    DOT_N = 32
    DOT_M = 8
    gates_pad = torch.empty(
        (num_tokens, DOT_M, top_k),
        device=hidden_states.device,
        dtype=hidden_states.dtype,
    )
    _ascend_persistent_scores_gates_compact_kernel[(PERSISTENT_WORKERS,)](
        hidden_states,
        up_weight,
        routing_weights,
        gates_pad,
        scores,
        indices,
        hidden_states.stride(0),
        hidden_states.stride(1),
        up_weight.stride(0),
        up_weight.stride(1),
        routing_weights.stride(0),
        routing_weights.stride(1),
        gates_pad.stride(0),
        gates_pad.stride(1),
        gates_pad.stride(2),
        scores.stride(0),
        scores.stride(1),
        indices.stride(0),
        indices.stride(1),
        num_tokens,
        top_k=top_k,
        hidden_size=hidden_size,
        BLOCK_D=BLOCK_D,
        BLOCK_M=16,
        DOT_N=DOT_N,
        DOT_M=DOT_M,
        NUM_WORKERS=PERSISTENT_WORKERS,
        num_stages=2,
    )
    _ascend_persistent_states_dot_kernel[(PERSISTENT_WORKERS,)](
        gates_pad,
        down_weight,
        out,
        indices,
        gates_pad.stride(0),
        gates_pad.stride(1),
        gates_pad.stride(2),
        down_weight.stride(0),
        down_weight.stride(1),
        out.stride(0),
        out.stride(1),
        indices.stride(0),
        indices.stride(1),
        num_tokens,
        top_k=top_k,
        hidden_size=hidden_size,
        BLOCK_N=512,
        DOT_M=DOT_M,
        NUM_WORKERS=PERSISTENT_WORKERS,
        num_stages=1,
    )
    del gates_pad

    return out, scores


def ascend_expert_backward(
    do: torch.Tensor,
    hidden_states: torch.Tensor,
    up_weight: torch.Tensor,
    down_weight: torch.Tensor,
    routing_weights: torch.Tensor,
    scores: torch.Tensor,
    indices: torch.Tensor,
    routing_plan=None,
):
    """
    Fused expert backward for Ascend NPU.

    The dGate dot product is evaluated through the Ascend Cube pipeline, then
    the elementwise gate derivatives and dX are produced by Triton kernels.
    The final kernel scatters dW_up and dW_down.

    :param do: (num_tokens, hidden_size) bf16 — grad output
    :param hidden_states: (num_tokens, hidden_size) bf16
    :param up_weight: (num_experts, hidden_size) bf16
    :param down_weight: (num_experts, hidden_size) bf16
    :param routing_weights: (num_tokens, top_k) bf16
    :param scores: (num_tokens, top_k) bf16 — saved from forward
    :param indices: (num_tokens, top_k) int32
    :return: (dx, dw_up, dw_down, dg)
    """
    num_tokens, hidden_size = hidden_states.shape
    top_k = indices.shape[1]
    num_experts = up_weight.shape[0]

    BLOCK_D = triton.next_power_of_2(hidden_size)
    grid = (num_tokens,)

    # Match the BF16 materialization points in the reference autograd graph.
    dg = torch.empty_like(routing_weights)
    dsilu = torch.empty_like(routing_weights)
    ds = torch.empty_like(routing_weights)
    gates = torch.empty_like(routing_weights)
    gate_stride_m = gates.stride(0)
    gate_stride_k = gates.stride(1)
    dx = torch.empty_like(hidden_states)
    DOT_M = 16
    ds_pad = torch.empty(
        (num_tokens, DOT_M, top_k),
        device=hidden_states.device,
        dtype=hidden_states.dtype,
    )

    selected_args = (
        do,
        down_weight,
        scores,
        routing_weights,
        dsilu,
        dg,
        gates,
        indices,
        do.stride(0),
        do.stride(1),
        down_weight.stride(0),
        down_weight.stride(1),
        scores.stride(0),
        scores.stride(1),
        routing_weights.stride(0),
        routing_weights.stride(1),
        dsilu.stride(0),
        dsilu.stride(1),
        dg.stride(0),
        dg.stride(1),
        gate_stride_m,
        gate_stride_k,
        indices.stride(0),
        indices.stride(1),
    )
    SELECTED_WORKERS = 24
    _ascend_persistent_selected_dot_kernel[(SELECTED_WORKERS,)](
        *selected_args,
        num_tokens,
        top_k=top_k,
        hidden_size=hidden_size,
        BLOCK_D=BLOCK_D,
        BLOCK_M=16,
        DOT_N=32,
        NUM_WORKERS=SELECTED_WORKERS,
        num_stages=1,
    )

    _ascend_silu_backward_kernel[grid](
        scores,
        dsilu,
        ds,
        ds_pad,
        scores.stride(0),
        scores.stride(1),
        dsilu.stride(0),
        dsilu.stride(1),
        ds.stride(0),
        ds.stride(1),
        ds_pad.stride(0),
        ds_pad.stride(1),
        ds_pad.stride(2),
        top_k=top_k,
        DOT_M=DOT_M,
        WRITE_PAD=num_experts <= 16384,
    )
    del dsilu

    if num_experts > 16384:
        _ascend_broadcast_rows_kernel[grid](
            ds,
            ds_pad,
            ds.stride(0),
            ds.stride(1),
            ds_pad.stride(0),
            ds_pad.stride(1),
            ds_pad.stride(2),
            top_k=top_k,
            DOT_M=DOT_M,
        )

    DX_WORKERS = 24
    _ascend_persistent_states_dot_kernel[(DX_WORKERS,)](
        ds_pad,
        up_weight,
        dx,
        indices,
        ds_pad.stride(0),
        ds_pad.stride(1),
        ds_pad.stride(2),
        up_weight.stride(0),
        up_weight.stride(1),
        dx.stride(0),
        dx.stride(1),
        indices.stride(0),
        indices.stride(1),
        num_tokens,
        top_k=top_k,
        hidden_size=hidden_size,
        BLOCK_N=512,
        DOT_M=DOT_M,
        NUM_WORKERS=DX_WORKERS,
        num_stages=1,
    )
    del ds_pad

    # Build collision-free per-expert pair lists, then let one program own each
    # expert row. Floating-point atomics are deliberately avoided. The packed
    # radix plan is shared with forward; only expert ids wider than 16 bits use
    # the legacy table representation.
    num_pairs = num_tokens * top_k
    TABLE_CAPACITY = 64
    LIST_BLOCK = 256
    if routing_plan is None and num_experts <= 65536:
        routing_plan = _ascend_build_expert_routing_plan(indices, num_experts)

    if routing_plan is not None:
        prebuilt_packed, expert_starts, expert_counts = routing_plan
        needs_expert_prefix = False
        use_sorted_pairs = True
        pair_table_for_reduce = prebuilt_packed
        sorted_keys_for_reduce = prebuilt_packed
    else:
        expert_starts = torch.empty(
            (num_experts,), device=indices.device, dtype=torch.int32
        )
        expert_counts = torch.empty(
            (num_experts,), device=indices.device, dtype=torch.int32
        )
        pair_table = torch.empty(
            (num_experts, TABLE_CAPACITY),
            device=indices.device,
            dtype=torch.int32,
        )
        expert_locks = torch.empty_like(expert_counts)
        needs_expert_prefix = True
        use_sorted_pairs = False
        pair_table_for_reduce = pair_table
        sorted_keys_for_reduce = pair_table

        # Preserve the exact stable order for expert ids wider than 16 bits.
        table_numel = num_experts * TABLE_CAPACITY
        _ascend_init_pair_table_kernel[(triton.cdiv(table_numel, LIST_BLOCK),)](
            pair_table,
            expert_counts,
            expert_locks,
            table_numel,
            num_experts,
            BLOCK=LIST_BLOCK,
        )
        _ascend_build_expert_lists_serial_kernel[(1,)](
            indices,
            expert_counts,
            pair_table,
            indices.stride(0),
            indices.stride(1),
            num_pairs=num_pairs,
            top_k=top_k,
            TABLE_CAPACITY=TABLE_CAPACITY,
            num_stages=1,
        )
    if needs_expert_prefix:
        PREFIX_BLOCK = 1024
        prefix_blocks = triton.cdiv(num_experts, PREFIX_BLOCK)
        block_sums = torch.empty(
            (prefix_blocks,), device=indices.device, dtype=torch.int32
        )
        block_bases = torch.empty_like(block_sums)
        _ascend_expert_prefix_blocks_kernel[(prefix_blocks,)](
            expert_counts,
            expert_starts,
            block_sums,
            num_experts,
            BLOCK=PREFIX_BLOCK,
        )
        PREFIX_META_BLOCK = triton.next_power_of_2(prefix_blocks)
        _ascend_expert_prefix_block_bases_kernel[(1,)](
            block_sums,
            block_bases,
            num_blocks=prefix_blocks,
            BLOCK=PREFIX_META_BLOCK,
        )
        _ascend_add_expert_prefix_bases_kernel[(prefix_blocks,)](
            expert_starts,
            block_bases,
            num_experts,
            BLOCK=PREFIX_BLOCK,
        )

    dw_up = torch.empty_like(up_weight)
    dw_down = torch.empty_like(down_weight)
    EXPERTS_PER_ROW = 2
    WEIGHT_BLOCK_N = 1024
    # Ascend coreDim is capped at 65535.  Split the 65536-expert case so every
    # physical launch stays well below the limit; an overflowing launch drops
    # the first scheduler group (experts 0..255) on current 910C firmware.
    use_active_sorted_positions = use_sorted_pairs and num_experts >= 65536
    if num_experts >= 16384:
        weight_numel = num_experts * hidden_size
        _ascend_persistent_zero_weight_grads_kernel[(48,)](
            dw_up,
            dw_down,
            weight_numel,
            BLOCK=16384,
            NUM_WORKERS=48,
            num_stages=1,
        )
    if use_active_sorted_positions:
        reducer_extent = num_pairs
    else:
        reducer_extent = num_experts

    if num_experts >= 16384:
        PERSISTENT_WORKERS = 48
        PERSISTENT_STAGES = 3 if num_experts == 16384 else 2
        persistent_grid = (
            PERSISTENT_WORKERS,
            triton.cdiv(hidden_size, WEIGHT_BLOCK_N),
        )
        if num_experts >= 16384:
            _ascend_persistent_simple_weight_grads_kernel[persistent_grid](
                hidden_states,
                gates,
                ds,
                do,
                pair_table_for_reduce,
                expert_starts,
                expert_counts,
                dw_up,
                dw_down,
                hidden_states.stride(0),
                hidden_states.stride(1),
                gate_stride_m,
                gate_stride_k,
                ds.stride(0),
                ds.stride(1),
                do.stride(0),
                do.stride(1),
                dw_up.stride(0),
                dw_up.stride(1),
                dw_down.stride(0),
                dw_down.stride(1),
                reducer_extent,
                num_experts,
                num_pairs=num_pairs,
                top_k=top_k,
                hidden_size=hidden_size,
                BLOCK_N=WEIGHT_BLOCK_N,
                NUM_WORKERS=PERSISTENT_WORKERS,
                ACTIVE_SORTED_POSITIONS=use_active_sorted_positions,
                num_stages=PERSISTENT_STAGES,
            )
    else:
        EXPERTS_PER_LAUNCH = 32768
        for expert_offset in range(0, reducer_extent, EXPERTS_PER_LAUNCH):
            experts_this_launch = min(
                EXPERTS_PER_LAUNCH, reducer_extent - expert_offset
            )
            weight_grid = (
                triton.cdiv(experts_this_launch, EXPERTS_PER_ROW),
                EXPERTS_PER_ROW,
                triton.cdiv(hidden_size, WEIGHT_BLOCK_N),
            )
            _ascend_reduce_expert_weight_grads_kernel[weight_grid](
                hidden_states,
                gates,
                ds,
                do,
                pair_table_for_reduce,
                sorted_keys_for_reduce,
                expert_starts,
                expert_counts,
                dw_up,
                dw_down,
                hidden_states.stride(0),
                hidden_states.stride(1),
                gate_stride_m,
                gate_stride_k,
                ds.stride(0),
                ds.stride(1),
                do.stride(0),
                do.stride(1),
                dw_up.stride(0),
                dw_up.stride(1),
                dw_down.stride(0),
                dw_down.stride(1),
                expert_offset,
                num_experts,
                num_pairs=num_pairs,
                top_k=top_k,
                hidden_size=hidden_size,
                BLOCK_N=WEIGHT_BLOCK_N,
                EXPERTS_PER_ROW=EXPERTS_PER_ROW,
                TABLE_CAPACITY=TABLE_CAPACITY,
                CORE_NUM=48,
                BATCH_SIZE=20,
                GROUP_SIZE=10,
                SORTED_PAIRS=use_sorted_pairs,
                ACTIVE_SORTED_POSITIONS=use_active_sorted_positions,
                PACKED_SORTED=use_sorted_pairs,
                num_stages=2,
            )

    return dx, dw_up, dw_down, dg


class AscendOmniExpertFunc(torch.autograd.Function):
    """
    Token-parallel expert computation for Ascend NPU.

    Drop-in replacement for OmniExpertFunc with identical interface.
    """

    @staticmethod
    @utils.ensure_contiguous
    def forward(ctx, hidden_states, up_weights, down_weights, routing_weights, indices):
        needs_backward = any(ctx.needs_input_grad[:4])
        ctx.has_routing_plan = needs_backward and up_weights.shape[0] <= 65536
        out, scores = ascend_expert_forward(
            hidden_states,
            up_weights,
            down_weights,
            routing_weights,
            indices,
        )
        if needs_backward:
            saved_tensors = [
                hidden_states,
                up_weights,
                down_weights,
                routing_weights,
                scores,
                indices,
            ]
            if ctx.has_routing_plan:
                saved_tensors.extend(
                    _ascend_build_expert_routing_plan(indices, up_weights.shape[0])
                )
            ctx.save_for_backward(*saved_tensors)

        return out

    @staticmethod
    @utils.ensure_contiguous
    def backward(ctx, do):
        (
            hidden_states,
            up_weights,
            down_weights,
            routing_weights,
            scores,
            indices,
        ) = ctx.saved_tensors[:6]
        routing_plan = ctx.saved_tensors[6:] if ctx.has_routing_plan else None

        dx, dw_up, dw_down, dg = ascend_expert_backward(
            do,
            hidden_states,
            up_weights,
            down_weights,
            routing_weights,
            scores,
            indices,
            routing_plan=routing_plan,
        )

        return dx, dw_up, dw_down, dg, None
