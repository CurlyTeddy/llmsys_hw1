import statistics

import torch


def measure_peak_flops(
        batch: int,
        d_model: int,
        d_ff: int,
        dtype: torch.dtype=torch.float32,
        device: torch.device | None=None,
        warmup: int=10,
        iters: int=50
    ):
    activations = torch.zeros(batch, d_model, dtype=dtype, device=device)
    weights = torch.zeros(d_model, d_ff, dtype=dtype, device=device)
    flops = 2 * batch * d_model * d_ff
    benchmark = torch_benchmark(torch.matmul, activations, weights, warmup=warmup, iters=iters)

    return flops / (benchmark.median / 1e3)


def measure_peak_bandwidth(n_bytes: int=2 ** 30, device: torch.device | None=None, warmup:int =10, iters: int=50):
    x = torch.zeros(n_bytes, dtype=torch.int8, device=device, requires_grad=False)
    y = torch.empty_like(x)
    benchmark = torch_benchmark(y.copy_, x, warmup=warmup, iters=iters)

    return 2 * n_bytes / (benchmark.median / 1e3)

# def is_compute_bound(intensity: float):
#     """Check if a certain algorithm intensity in float32 is compute bound."""
#     return intensity > (get_paper_flops() / get_paper_bandwidth())

class Benchmark:
    def __init__(self, samples: list[float]):
        self._samples = sorted(samples)

    @property
    def mean(self):
        return statistics.mean(self._samples)

    @property
    def stdev(self):
        return 0.0 if len(self._samples) < 2 else statistics.stdev(self._samples)

    @property
    def median(self):
        return statistics.median(self._samples)

    @property
    def min(self):
        return self._samples[0]

def torch_benchmark(fn, /, *args, warmup=10, iters=100, **kwargs):
    for _ in range(warmup):
        fn(*args, **kwargs)
    torch.cuda.synchronize()

    events = []
    for _ in range(iters):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        fn(*args, **kwargs)
        e.record()
        events.append((s, e))

    torch.cuda.synchronize()

    return Benchmark([s.elapsed_time(e) for s, e in events])