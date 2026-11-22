"""Measure steady-state Expert transient allocator memory on CUDA or Ascend."""

from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from omni_moe.ops.triton import triton_omni_expert_func


MIB = 1024**2


def synchronize() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    else:
        torch.npu.synchronize()


def empty_cache() -> None:
    synchronize()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    else:
        torch.npu.empty_cache()
    synchronize()


def memory_allocated() -> int:
    if torch.cuda.is_available():
        return torch.cuda.memory_allocated()
    return torch.npu.memory_allocated()


def max_memory_allocated() -> int:
    if torch.cuda.is_available():
        return torch.cuda.max_memory_allocated()
    return torch.npu.max_memory_allocated()


def reset_peak_memory_stats() -> None:
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    else:
        torch.npu.reset_peak_memory_stats()


def pytorch_forward(
    hidden: torch.Tensor,
    up: torch.Tensor,
    down: torch.Tensor,
    routing: torch.Tensor,
    indices: torch.Tensor,
) -> torch.Tensor:
    tokens = hidden.shape[0]
    up_selected = up[indices]
    down_selected = down[indices]
    scores = torch.matmul(up_selected, hidden.unsqueeze(-1)).view(tokens, -1)
    gates = torch.nn.functional.silu(scores) * routing
    return torch.matmul(gates.unsqueeze(-2), down_selected).squeeze(-2)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--impl", choices=("pytorch", "triton"), required=True)
    parser.add_argument("--direction", choices=("forward", "backward"), required=True)
    parser.add_argument("--experts", type=int, required=True)
    parser.add_argument("--warmup", type=int, default=2)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.use_deterministic_algorithms(True)
    device = torch.device("cuda" if torch.cuda.is_available() else "npu")
    platform = "h20" if device.type == "cuda" else "ascend_910c"
    tokens, hidden_size, top_k = 1024, 1024, 32
    dtype = torch.bfloat16
    generator = torch.Generator(device=device).manual_seed(0)

    def randn(shape: tuple[int, ...], std: float) -> torch.Tensor:
        return torch.randn(
            shape,
            device=device,
            dtype=dtype,
            generator=generator,
        ).normal_(0, std, generator=generator)

    hidden = randn((tokens, hidden_size), 0.5)
    up = randn((args.experts, hidden_size), 0.1)
    down = randn((args.experts, hidden_size), 0.1)
    routing = randn((tokens, top_k), 0.1)
    indices = torch.randint(
        0,
        args.experts,
        (tokens, top_k),
        device=device,
        dtype=torch.int32,
        generator=generator,
    )

    forward = pytorch_forward if args.impl == "pytorch" else triton_omni_expert_func

    if args.direction == "forward":
        for _ in range(args.warmup):
            warmup_output = forward(hidden, up, down, routing, indices)
            synchronize()
            del warmup_output
        empty_cache()
        before = memory_allocated()
        reset_peak_memory_stats()
        output = forward(hidden, up, down, routing, indices)
        synchronize()
        after = memory_allocated()
        peak = max_memory_allocated()
        del output
    else:
        hidden.requires_grad_(True)
        up.requires_grad_(True)
        down.requires_grad_(True)
        routing.requires_grad_(True)
        loss = forward(hidden, up, down, routing, indices).sum()
        synchronize()
        for _ in range(args.warmup):
            for tensor in (hidden, up, down, routing):
                tensor.grad = None
            loss.backward(retain_graph=True)
            synchronize()
        for tensor in (hidden, up, down, routing):
            tensor.grad = None
        empty_cache()
        before = memory_allocated()
        reset_peak_memory_stats()
        loss.backward(retain_graph=True)
        synchronize()
        after = memory_allocated()
        peak = max_memory_allocated()

    transient = peak - max(before, after)
    record = {
        "platform": platform,
        "impl": args.impl,
        "direction": args.direction,
        "experts": args.experts,
        "before_mib": before / MIB,
        "after_mib": after / MIB,
        "peak_mib": peak / MIB,
        "live_delta_mib": (after - before) / MIB,
        "transient_mib": transient / MIB,
    }
    print(json.dumps(record, sort_keys=True))


if __name__ == "__main__":
    main()
