# GEMM-Suite

CUDA SGEMM progressive optimization study. Compare custom kernels with cuBLAS and PyTorch.

Kernels handwritten, used AI for harness.

## Optimization Steps

| # | Folder | Optimization |
|---|---|---|
| 1 | `1_Naive` | One thread per output element reading straight from global memory |
| 2 | `2_Coalesced` | Remap thread indexing so a warp reads contiguous addresses |
| 3 | `3_Tiled` | Stage A and B tiles in shared memory and loop over K |
| 4 | `4_1D_Register_Tiling` | Each thread computes `TM` outputs with a column of A in registers |
| 5 | `5_2D_Register_Tiling` | Each thread computes a `TM`×`TN` tile with A and B in registers |
| 6 | `6_Vectorized_Mem_Loads` | `float4` global and shared transfers plus a transposed A tile |
| 7 | `7_Autotuning` | Tile dims as template parameters with a swept config dispatch |
| 8 | `8_Async_Memory_and_Double_Buffering` | *(planned)* Overlap tile loads with compute |
| 9 | `9_Warptiling` | *(planned)* Add a warp-level tile between block and thread |
| 10 | `10_Epilogue` | *(planned)* Shared-memory staged output with fused alpha and beta scaling |
| 11 | `11_SplitK` | *(planned)* Partition the K dimension across blocks and reduce |
| 12 | `12_Tensor_Cores_FP16` | *(planned)* `mma` instructions on FP16 inputs |

## Current Results (Workload 7)

FP32 GEMM  M=4096 N=4096 K=4096  iterations=20
Implementation               mean ms   stddev ms   max abs error
----------------------------------------------------------------
naive_gemm                  556.1964     12.0610        0.000000
coalesced_gemm              173.2972     19.3525        0.000000
tiled_gemm                  123.1576      9.3631        0.000000
1D_register_tiling_gemm      51.5222      6.3444        0.000000
2D_register_tiling           36.2000      3.7030        0.000000
Vectorized_GEMM              31.7786      1.3750        0.000000
Autotuned_GEMM               20.2486      0.0780        0.000000
cuBLAS                       16.3998      0.7508               -
PyTorch matmul           unavailable           -               -
<!-- Paste the latest benchmark table from results.txt here. -->

*may remove pytorch matmul later as it seems to be broken and doesn't have meaningfully different results anyway.


Historical note: the CUDA 12.0 `sm_90` PTX-JIT run at `16384³` measured the 1D
register-tiled kernel at 3024.9 ms versus system cuBLAS at 3695.4 ms. This was
about 18% faster, but used an older toolkit/library stack and is not a native
`sm_120` comparison. If you look back at older results tables you'll see that.

## Build

`run_gemm.cu` is host code, so do not pass `-arch` when building it. At runtime,
the harness selects the newest GPU architecture supported by the installed
NVCC. With CUDA 12.0 on an RTX 5060, it falls back to `sm_90` PTX for driver JIT.
Install CUDA Toolkit 12.8 or newer to compile natively for `sm_120` and use a
matching cuBLAS. Point the compiler and runtime linker at that toolkit:


\**will make more specific to other systems later. the compile binary and compile_run binaries may also provide desired functionality*
```bash
export CUDA_HOME=/usr/local/cuda-12.8
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:$LD_LIBRARY_PATH"
nvcc -O3 -std=c++17 run_gemm.cu -L"$CUDA_HOME/lib64" -lcublas -lcuda -o run_gemm
```

## Run

```bash
./run_gemm --all -m 512 -n 512 -k 512 --flops -o results.txt
./run_gemm --kernel 1_Naive/naive_gemm.cu -m 128 -n 128 -k 128
./run_gemm --kernel 3_Tiled/tiled_gemm.cu --testcase
```

The first command benchmarks every discovered kernel and writes `results.txt` in
the current directory. `--flops` shows TFLOP/s and percent of the default 15.4
TFLOP/s reference; set another value with `--peak-tflops N`.

The dimension flags accept either the long names `--m --n --k` or the current
short names `-m -n -k`.

## Harness

`--all` searches recursively for `.cu` files defining `GEMM`, then builds each
with `nvcc` as a temporary shared library and calls its `launchGEMM` function.
Each launcher is compiled for the active GPU's compute capability.
The harness compares each custom result with cuBLAS. It warms up each backend
three times, then reports the average of 20 CUDA-event-timed runs by default;
`--iters` changes the timed run count. There is no progress-bar mode in the
current harness; all output is emitted at the end of the kernel timing pass.
PyTorch is measured when CUDA-enabled PyTorch is available.

PyTorch is optional. If `.venv` has CUDA-enabled PyTorch, the harness finds it
automatically; it also checks activated virtual and Conda environments before
falling back to `python3`.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
./run_gemm --all --m 512 --n 512 --k 512
```

## Add a Kernel

Each `.cu` file must define the GEMM kernel and this host launcher. Choose the
thread and block dimensions in the launcher.

```cpp
__global__ void GEMM(const float* A, const float* B, float* C,
                     int M, int N, int K, float alpha, float beta);

extern "C" cudaError_t launchGEMM(const float* A, const float* B, float* C,
                                  int M, int N, int K, float alpha, float beta) {
    dim3 threads(16, 16);
    dim3 blocks((N + threads.x - 1) / threads.x,
                (M + threads.y - 1) / threads.y);
    GEMM<<<blocks, threads>>>(A, B, C, M, N, K, alpha, beta);
    return cudaGetLastError();
}
```

`--testcase` requires `--kernel` and reads `testcase.txt` from that kernel's
directory. It compares the result with cuBLAS and fails if max absolute error
exceeds `atol`.

```text
M=35
N=19
K=37
seed=0
atol=0.001
```