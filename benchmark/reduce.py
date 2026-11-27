import argparse
import random

import torch

from benchmark.utils import (
    measure_peak_bandwidth,
    measure_peak_flops,
    torch_benchmark,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-d", "--dtype", default="fp32", choices=["fp16", "bf16", "fp32", "fp64"])
    parser.add_argument("-m", required=True, type=int)
    parser.add_argument("-n", required=True, type=int)
    parser.add_argument("--dim", default="1", type=int)
    args = parser.parse_args()

    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

    types = {
        "fp16": torch.float16,
        "bf16": torch.bfloat16,
        "fp32": torch.float32,
        "fp64": torch.float64
    }

    peak_flops = measure_peak_flops(256, 4096, 16384, types[args.dtype], device)
    peak_bandwidth = measure_peak_bandwidth(device=device)
    print(f"Measured peak throughput of float32: {peak_flops / 1e12:.2f} TFLOPs/s")
    print(f"Measured peak bandwidth: {peak_bandwidth / 1e9:.2f} GB/s")

    from minitorch import tensor
    from minitorch.cuda_kernel_ops import CudaKernelOps
    from minitorch.tensor_ops import TensorBackend

    array = [[random.random() for _ in range(args.m)] for _ in range(args.n)]
    t = tensor(array, backend=TensorBackend(CudaKernelOps))
    torch_benchmark(t.sum, args.dim, iters=20)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    t = torch.tensor(array, dtype=types[args.dtype], device=device, requires_grad=False)
    benchmark = torch_benchmark(t.sum, args.dim, iters=20)
    print(f"Median elapsed time: {benchmark.median} ms")


if __name__ == "__main__":
    main()