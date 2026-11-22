from __future__ import annotations

import gc
import os
from dataclasses import dataclass
from enum import Enum
from statistics import mean
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import torch

_BF16_MAX_RELATIVE_ERROR = 1e-4

__all__ = [
    "Backend",
    "Implementation",
    "BenchmarkConfig",
    "BenchmarkResult",
    "get_impls",
    "run_benchmarks",
    "show_benchmarks",
    "get_accelerator_device",
    "has_accelerator",
]


def has_accelerator() -> bool:
    """Check if any accelerator (CUDA, NPU) is available."""
    if torch.cuda.is_available():
        return True
    if hasattr(torch, "npu") and torch.npu.is_available():
        return True
    return False


def get_accelerator_device() -> torch.device:
    """Get the default accelerator device (CUDA or NPU)."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch, "npu") and torch.npu.is_available():
        visible_devices = os.environ.get("ASCEND_VISIBLE_DEVICES")
        device_index = int(visible_devices.split(",", 1)[0]) if visible_devices else 0
        torch.npu.set_device(device_index)
        return torch.device("npu", device_index)
    raise RuntimeError("No accelerator available")


def _device_synchronize() -> None:
    """Synchronize the current accelerator device."""
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elif hasattr(torch, "npu") and torch.npu.is_available():
        torch.npu.synchronize()


def _reset_peak_memory_stats() -> None:
    """Reset peak memory stats for the current accelerator."""
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    elif hasattr(torch, "npu") and torch.npu.is_available():
        torch.npu.reset_peak_memory_stats()


def _max_memory_allocated() -> int:
    """Get max memory allocated on the current accelerator."""
    if torch.cuda.is_available():
        return torch.cuda.max_memory_allocated()
    if hasattr(torch, "npu") and torch.npu.is_available():
        return torch.npu.max_memory_allocated()
    return 0


def _max_memory_reserved() -> int:
    """Get max memory reserved on the current accelerator."""
    if torch.cuda.is_available():
        return torch.cuda.max_memory_reserved()
    if hasattr(torch, "npu") and torch.npu.is_available():
        return torch.npu.max_memory_reserved()
    return 0


def empty_cache() -> None:
    """Release unreachable tensors and cached accelerator memory."""
    _device_synchronize()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif hasattr(torch, "npu") and torch.npu.is_available():
        torch.npu.empty_cache()
    _device_synchronize()


class Backend(str, Enum):
    PYTORCH = "pytorch"
    TRITON = "triton"
    CUTILE = "cutile"

    def __str__(self) -> str:
        return self.value


def _torch_synchronize_if_available() -> None:
    _device_synchronize()


_SYNCHRONIZERS = {
    Backend.PYTORCH: _torch_synchronize_if_available,
    Backend.TRITON: _torch_synchronize_if_available,
    Backend.CUTILE: _torch_synchronize_if_available,
}


def _flatten_tensors(output: Any) -> List[torch.Tensor]:
    """Collect all tensors from nested tuple/list or a single tensor."""
    if torch.is_tensor(output):
        return [output]
    if isinstance(output, (list, tuple)):
        tensors: List[torch.Tensor] = []
        for item in output:
            tensors.extend(_flatten_tensors(item))
        return tensors
    return []


def _get_primary_dtype(output: Any) -> Optional[torch.dtype]:
    tensors = _flatten_tensors(output)
    return tensors[0].dtype if tensors else None


def _assert_allclose(out: Any, ref: Any, *, rtol: float, atol: float) -> None:
    """Recursively assert closeness for tensors or sequences of tensors."""
    if torch.is_tensor(ref):
        torch.testing.assert_close(out, ref, rtol=rtol, atol=atol)
        return

    if isinstance(ref, (list, tuple)):
        if not isinstance(out, (list, tuple)) or len(out) != len(ref):
            raise AssertionError("Output structure mismatch vs baseline")
        for o_item, r_item in zip(out, ref):
            _assert_allclose(o_item, r_item, rtol=rtol, atol=atol)
        return

    # Fallback to exact equality for non-tensor scalars
    if out != ref:
        raise AssertionError("Non-tensor outputs differ from baseline")


def _assert_max_relative_error(
    out: Any,
    ref: Any,
    *,
    threshold: float,
) -> None:
    """Assert that every tensor element has relative error within ``threshold``.

    Relative error is defined as ``abs(out - ref) / abs(ref)``. If a reference
    element is zero, only an exactly zero output has zero relative error; any
    non-zero output has infinite relative error.
    """
    if torch.is_tensor(ref):
        if not torch.is_tensor(out):
            raise AssertionError("Output structure mismatch vs baseline")
        if out.shape != ref.shape:
            raise AssertionError(
                f"Output shape mismatch: output={tuple(out.shape)}, "
                f"baseline={tuple(ref.shape)}"
            )
        if out.numel() == 0:
            return

        if not ref.dtype.is_floating_point and not ref.dtype.is_complex:
            mismatch = out != ref
            if torch.any(mismatch):
                flat_index = int(mismatch.reshape(-1).nonzero()[0].item())
                raise AssertionError(
                    f"Integer output mismatch at flat index {flat_index}; "
                    f"output={out.reshape(-1)[flat_index].item()}, "
                    f"baseline={ref.reshape(-1)[flat_index].item()}, "
                    f"mismatched_elements={mismatch.sum().item()}"
                )
            return

        # float32 represents every bfloat16 value exactly and is supported on
        # both CUDA and Ascend, unlike float64 on current Ascend devices.
        out_fp32 = out.detach().to(torch.float32)
        ref_fp32 = ref.detach().to(torch.float32)
        finite = torch.isfinite(out_fp32) & torch.isfinite(ref_fp32)
        matching_non_finite = (~finite) & (out_fp32 == ref_fp32)
        if not torch.all(finite | matching_non_finite):
            raise AssertionError("Output contains mismatched NaN or infinity values")

        abs_diff = torch.abs(out_fp32 - ref_fp32)
        ref_abs = torch.abs(ref_fp32)
        rel_error = torch.where(
            ref_abs > 0,
            abs_diff / ref_abs,
            torch.where(
                abs_diff == 0,
                torch.zeros_like(abs_diff),
                torch.full_like(abs_diff, float("inf")),
            ),
        )
        max_rel_error, flat_index = torch.max(rel_error.reshape(-1), dim=0)
        if max_rel_error.item() > threshold:
            index = int(flat_index.item())
            raise AssertionError(
                f"Maximum relative error {max_rel_error.item():.8g} exceeds "
                f"{threshold:.1e} at flat index {index}; "
                f"output={out_fp32.reshape(-1)[index].item():.8g}, "
                f"baseline={ref_fp32.reshape(-1)[index].item():.8g}, "
                f"max_abs_error={abs_diff.max().item():.8g}"
            )
        return

    if isinstance(ref, (list, tuple)):
        if not isinstance(out, (list, tuple)) or len(out) != len(ref):
            raise AssertionError("Output structure mismatch vs baseline")
        for out_item, ref_item in zip(out, ref):
            _assert_max_relative_error(
                out_item,
                ref_item,
                threshold=threshold,
            )
        return

    if out != ref:
        raise AssertionError("Non-tensor outputs differ from baseline")


@dataclass
class Implementation:
    """Wrapper describing a concrete kernel implementation."""

    name: str
    fn: Callable[..., Any]
    backend: Backend
    description: Optional[str] = None
    synchronizer: Optional[Callable[[], None]] = None

    def __post_init__(self) -> None:
        if not callable(self.fn):
            raise TypeError(f"Implementation '{self.name}' must wrap a callable.")
        if self.synchronizer is None:
            self.synchronizer = _SYNCHRONIZERS.get(self.backend, lambda: None)

    def synchronize(self) -> None:
        assert self.synchronizer is not None
        self.synchronizer()

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.fn(*args, **kwargs)


@dataclass
class BenchmarkConfig:
    """Benchmark configuration for Triton backend benchmark helpers.

    CUDA uses ``triton.testing.do_bench`` and Ascend uses
    ``triton.backends.ascend.testing.do_bench_npu``:
    - warmup: number of warmup iterations
    - repeat: number of timed iterations
    """

    warmup: int = 5
    repeat: int = 20

    def __post_init__(self) -> None:
        if self.warmup < 0:
            raise ValueError("warmup must be non-negative")
        if self.repeat <= 0:
            raise ValueError("repeat must be greater than zero")


def _do_bench(fn: Callable[[], Any], config: BenchmarkConfig) -> List[float]:
    """Benchmark ``fn`` using the Triton helper for the active accelerator."""
    if torch.cuda.is_available():
        from triton.testing import do_bench

        elapsed_ms = do_bench(
            fn,
            warmup=config.warmup,
            rep=config.repeat,
            return_mode="mean",
        )
        return [float(elapsed_ms)]

    if hasattr(torch, "npu") and torch.npu.is_available():
        from triton.backends.ascend.testing import do_bench_npu

        elapsed_ms = do_bench_npu(
            fn,
            warmup=config.warmup,
            active=config.repeat,
        )
        return [float(elapsed_ms)]

    raise RuntimeError("No accelerator available")


@dataclass
class BenchmarkResult:
    """Outcome of benchmarking a single implementation."""

    impl: Implementation
    timings_ms: Sequence[float]
    flops: float
    output: Any
    peak_mem_allocated_bytes: int
    peak_mem_reserved_bytes: int

    @property
    def mean_ms(self) -> float:
        return mean(self.timings_ms)

    @property
    def best_ms(self) -> float:
        return min(self.timings_ms)

    @property
    def worst_ms(self) -> float:
        return max(self.timings_ms)

    @property
    def tflops(self) -> float:
        seconds = self.mean_ms / 1e3
        return self.flops / seconds / 1e12

    @property
    def peak_mem(self) -> float:
        return self.peak_mem_allocated_bytes / (1024**2)

    def speedup_vs(self, baseline: "BenchmarkResult") -> float:
        return baseline.mean_ms / self.mean_ms


def _run_benchmark(
    impl: Implementation,
    factory: Callable[[Implementation], Tuple[Tuple[Any, ...], Dict[str, Any]]],
    *,
    flops: float,
    config: Optional[BenchmarkConfig] = None,
) -> BenchmarkResult:
    """
    Run benchmark for a single implementation.

    Args:
        impl: The implementation to benchmark.
        factory: Callable producing ``(args, kwargs)`` per invocation. It should
            return a tuple where the first element is a tuple of positional
            arguments and the second element is a dict of keyword arguments.
        flops: Total floating-point operations performed by one invocation.
        config: Benchmark configuration. Defaults to ``BenchmarkConfig()``.

    Returns:
        BenchmarkResult: Aggregated timings, last output, and FLOPs metadata.
    """
    if config is None:
        config = BenchmarkConfig()

    args, kwargs = factory(impl)

    # Capture one result for dtype/reporting separately from the repeated timer.
    output = impl(*args, **kwargs)
    impl.synchronize()

    _reset_peak_memory_stats()
    timings_ms = _do_bench(lambda: impl(*args, **kwargs), config)
    impl.synchronize()

    return BenchmarkResult(
        impl=impl,
        timings_ms=timings_ms,
        flops=flops,
        output=output,
        peak_mem_allocated_bytes=_max_memory_allocated(),
        peak_mem_reserved_bytes=_max_memory_reserved(),
    )


def get_impls(
    *,
    pytorch_impl: Optional[Callable[..., Any]] = None,
    triton_impl: Optional[Callable[..., Any]] = None,
    cutile_impl: Optional[Callable[..., Any]] = None,
) -> List[Implementation]:
    """
    Construct a default list of implementations for benchmarking.

    The PyTorch implementation is always used as the numerical baseline.
    Backend-specific implementations are included only if a callable
    is provided.
    """

    impls: List[Implementation] = []

    if pytorch_impl is not None:
        impls.append(Implementation("pytorch", pytorch_impl, Backend.PYTORCH))

    if triton_impl is not None:
        impls.append(Implementation("triton", triton_impl, Backend.TRITON))

    if cutile_impl is not None:
        impls.append(Implementation("cutile", cutile_impl, Backend.CUTILE))

    return impls


def run_benchmarks(
    impls: Iterable[Implementation],
    factory: Callable[[Implementation], Tuple[Tuple[Any, ...], Dict[str, Any]]],
    *,
    flops: float,
    config: Optional[BenchmarkConfig] = None,
    validate: bool = False,
) -> List[BenchmarkResult]:
    """
    Run benchmarks for multiple implementations, validating outputs.

    The first implementation is treated as the numerical baseline.
    Every other implementation's single sample output is compared against the
    baseline output produced from its own fresh factory invocation.
    """
    impl_list = list(impls)
    if not impl_list:
        return []

    # Establish baseline output
    baseline_impl = impl_list[0]
    base_args, base_kwargs = factory(baseline_impl)
    baseline_impl.synchronize()
    baseline_output = baseline_impl(*base_args, **base_kwargs)
    baseline_impl.synchronize()

    dtype = _get_primary_dtype(baseline_output)
    if dtype == torch.float32:
        rtol = 1e-5
        atol = 1e-8
    elif dtype == torch.float16:
        rtol = 1e-2
        atol = 1e-2
    elif dtype == torch.bfloat16:
        rtol = 0.0
        atol = 0.0
    else:
        rtol = 1e-5
        atol = 1e-8

    results: List[BenchmarkResult] = []
    for impl_index, impl in enumerate(impl_list):
        args, kwargs = factory(impl)
        impl.synchronize()
        out = impl(*args, **kwargs)
        impl.synchronize()

        # baseline_output is already the authoritative sample.  Re-running a
        # scatter-based PyTorch backward can differ from itself because of
        # atomic accumulation order, so only candidate implementations are
        # compared against that fixed baseline.
        if validate and impl_index > 0:
            try:
                if dtype == torch.bfloat16:
                    _assert_max_relative_error(
                        out,
                        baseline_output,
                        threshold=_BF16_MAX_RELATIVE_ERROR,
                    )
                else:
                    _assert_allclose(out, baseline_output, rtol=rtol, atol=atol)
            except AssertionError as error:
                raise AssertionError(
                    f"Validation failed for impl={impl.name} backend={impl.backend}"
                ) from error
        elif not validate:
            print(
                f"[validate] skipping output validation"
                f"impl={impl.name} backend={impl.backend}\n"
            )

        res = _run_benchmark(impl, factory, flops=flops, config=config)
        results.append(res)
    return results


def show_benchmarks(results: Sequence[BenchmarkResult]) -> None:
    """
    Pretty-print benchmark results.

    If multiple results are provided, the first is treated as the baseline for
    speedup computation.
    """
    if not results:
        print("No results to display.")
        return

    baseline = results[0]

    # Header
    headers = ("backend", "dtype", "speed", "speedup", "tflops", "peak_mem")
    print(
        f"\n{headers[0]:<10} {headers[1]:>10} {headers[2]:>10} {headers[3]:>10} {headers[4]:>10} {headers[5]:>10}"
    )
    print("-" * 66)

    for r in results:
        speed = r.speedup_vs(baseline)
        tflops = r.tflops if r.flops > 0 else 0.0

        primary_dtype = _get_primary_dtype(r.output)
        dtype_str = str(primary_dtype).replace("torch.", "") if primary_dtype else "-"

        print(
            f"{str(r.impl.backend):<10} "
            f"{dtype_str:>10} "
            f"{r.mean_ms:>10.3f} "
            f"{speed:>10.2f} {tflops:>10.3f} "
            f"{r.peak_mem:>10.2f} "
        )
