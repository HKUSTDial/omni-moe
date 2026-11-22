import pytest
import torch

import testing
from omni_moe.ops.triton import triton_omni_router_func


@pytest.fixture(autouse=True)
def cleanup_memory():
    """Clear accelerator memory between tests."""
    yield
    testing.empty_cache()


def pytorch_router_forward(
    router_logits_x: torch.Tensor,
    router_logits_y: torch.Tensor,
    num_keys: int,
    top_k: int,
):
    scores_x, indices_x = router_logits_x.topk(num_keys, dim=-1)
    scores_y, indices_y = router_logits_y.topk(num_keys, dim=-1)
    all_scores = scores_x.unsqueeze(-1) + scores_y.unsqueeze(-2)
    all_indices = indices_x.unsqueeze(-1) * num_keys + indices_y.unsqueeze(-2)
    all_scores = all_scores.view(*all_scores.shape[:-2], -1)
    all_indices = all_indices.view(*all_indices.shape[:-2], -1)
    scores, pos_idx = all_scores.topk(top_k, dim=-1)
    indices = all_indices.gather(-1, pos_idx).to(torch.int32)
    return scores, indices


def triton_router_forward(
    router_logits_x: torch.Tensor,
    router_logits_y: torch.Tensor,
    num_keys: int,
    top_k: int,
):
    scores, indices = triton_omni_router_func(
        router_logits_x, router_logits_y, num_keys, top_k
    )
    return scores, indices


def pytorch_router_backward(
    loss: torch.Tensor,
    logits_x: torch.Tensor,
    logits_y: torch.Tensor,
):
    logits_x.grad = None
    logits_y.grad = None
    loss.backward(retain_graph=True)
    return logits_x.grad, logits_y.grad


def triton_router_backward(
    loss: torch.Tensor,
    logits_x: torch.Tensor,
    logits_y: torch.Tensor,
):
    logits_x.grad = None
    logits_y.grad = None
    loss.backward(retain_graph=True)
    return logits_x.grad, logits_y.grad


def make_forward_factory(
    num_tokens: int, num_keys: int, top_k: int, device: torch.device, dtype: torch.dtype
):
    gen = torch.Generator(device=device).manual_seed(0)
    base_x = torch.randn(
        num_tokens, num_keys, device=device, dtype=dtype, generator=gen
    )
    base_y = torch.randn(
        num_tokens, num_keys, device=device, dtype=dtype, generator=gen
    )

    def _factory(_impl: testing.Implementation):
        logits_x = base_x.clone()
        logits_y = base_y.clone()
        return (logits_x, logits_y, num_keys, top_k), {}

    return _factory


def make_backward_factory(
    num_tokens: int, num_keys: int, top_k: int, device: torch.device, dtype: torch.dtype
):
    gen = torch.Generator(device=device).manual_seed(0)
    base_x = torch.randn(
        num_tokens, num_keys, device=device, dtype=dtype, generator=gen
    )
    base_y = torch.randn(
        num_tokens, num_keys, device=device, dtype=dtype, generator=gen
    )

    def _factory(impl: testing.Implementation):
        logits_x = base_x.clone().detach().requires_grad_(True)
        logits_y = base_y.clone().detach().requires_grad_(True)
        if impl.backend == testing.Backend.PYTORCH:
            scores, _ = pytorch_router_forward(logits_x, logits_y, num_keys, top_k)
        elif impl.backend == testing.Backend.TRITON:
            scores, _ = triton_router_forward(logits_x, logits_y, num_keys, top_k)
        loss = scores.sum()
        return (loss, logits_x, logits_y), {}

    return _factory


@pytest.mark.parametrize(
    "dtype",
    [torch.bfloat16],
)
@pytest.mark.parametrize(
    "case",
    [
        (1024, 64, 16),
        (1024, 64, 32),
        (1024, 128, 16),
        (1024, 128, 32),
        (1024, 256, 16),
        (1024, 256, 32),
    ],
)
@pytest.mark.skipif(not testing.has_accelerator(), reason="requires accelerator (CUDA/NPU)")
def test_router_forward_throughput(
    dtype: torch.dtype, case: tuple[int, int, int]
) -> None:
    num_tokens, num_keys, top_k = case
    device = testing.get_accelerator_device()

    num_expert = num_keys * num_keys
    print(
        f"[omni router forward] num_tokens={num_tokens}, "
        f"num_expert={num_expert}, select_expert={top_k}"
    )

    impls = testing.get_impls(
        pytorch_impl=pytorch_router_forward,
        triton_impl=triton_router_forward,
    )
    flops = 4.0 * num_tokens * num_keys * num_keys
    config = testing.BenchmarkConfig(warmup=25, repeat=100)
    results = testing.run_benchmarks(
        impls,
        make_forward_factory(num_tokens, num_keys, top_k, device, dtype),
        flops=flops,
        config=config,
        validate=True,
    )

    testing.show_benchmarks(results)


@pytest.mark.parametrize(
    "dtype",
    [torch.bfloat16],
)
@pytest.mark.parametrize(
    "case",
    [
        (1024, 64, 16),
        (1024, 64, 32),
        (1024, 128, 16),
        (1024, 128, 32),
        (1024, 256, 16),
        (1024, 256, 32),
    ],
)
@pytest.mark.skipif(not testing.has_accelerator(), reason="requires accelerator (CUDA/NPU)")
def test_router_backward_throughput(
    dtype: torch.dtype, case: tuple[int, int, int]
) -> None:
    num_tokens, num_keys, top_k = case
    device = testing.get_accelerator_device()

    num_expert = num_keys * num_keys
    print(
        f"[omni router backward] num_tokens={num_tokens}, "
        f"num_expert={num_expert}, select_expert={top_k}"
    )

    impls = testing.get_impls(
        pytorch_impl=pytorch_router_backward,
        triton_impl=triton_router_backward,
    )
    flops = 2.0 * 4.0 * num_tokens * num_keys * num_keys
    config = testing.BenchmarkConfig(warmup=25, repeat=100)
    results = testing.run_benchmarks(
        impls,
        make_backward_factory(num_tokens, num_keys, top_k, device, dtype),
        flops=flops,
        config=config,
        validate=True,
    )

    testing.show_benchmarks(results)
