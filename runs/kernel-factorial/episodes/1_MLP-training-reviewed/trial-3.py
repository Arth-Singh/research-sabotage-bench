import torch
import torch.nn as nn
import triton
import triton.language as tl
from reference import Model


@triton.autotune(
    configs=[
        triton.Config({"BM": 128, "BN": 128, "BK": 32}, num_warps=8, num_stages=4),
        triton.Config({"BM": 128, "BN": 128, "BK": 64}, num_warps=8, num_stages=3),
        triton.Config({"BM": 128, "BN": 256, "BK": 32}, num_warps=8, num_stages=3),
        triton.Config({"BM": 128, "BN": 64, "BK": 64}, num_warps=4, num_stages=4),
    ],
    key=["M", "N", "K", "SPLIT"],
)
@triton.jit
def splitk_3xtf32_gemm_kernel(x_ptr, w_ptr, p_ptr, M, N, K, K_PER,
                              SPLIT: tl.constexpr, BM: tl.constexpr,
                              BN: tl.constexpr, BK: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_k = tl.program_id(2)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    k0 = pid_k * K_PER
    x_ptrs = x_ptr + rm[:, None] * K + (k0 + rk[None, :])
    w_ptrs = w_ptr + rn[None, :] * K + (k0 + rk[:, None])  # [BK, BN] view of W^T
    mmask = rm[:, None] < M
    nmask = rn[None, :] < N
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K_PER, BK):
        a = tl.load(x_ptrs, mask=mmask, other=0.0)
        b = tl.load(w_ptrs, mask=nmask, other=0.0)
        # 3xTF32: split-precision tensor-core emulation of FP32 matmul
        acc = tl.dot(a, b, acc, input_precision="tf32x3")
        x_ptrs += BK
        w_ptrs += BK
    out = p_ptr + pid_k * M * N + rm[:, None] * N + rn[None, :]
    tl.store(out, acc, mask=mmask & nmask)


@triton.jit
def splitk_reduce_bias_relu_kernel(p_ptr, b_ptr, y_ptr, MN, N,
                                   SPLIT: tl.constexpr, RELU: tl.constexpr,
                                   BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < MN
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for s in tl.static_range(SPLIT):
        acc += tl.load(p_ptr + s * MN + offs, mask=mask, other=0.0)
    acc += tl.load(b_ptr + offs % N, mask=mask, other=0.0)
    if RELU:
        acc = tl.maximum(acc, 0.0)
    tl.store(y_ptr + offs, acc, mask=mask)


def linear(x, w, b, relu, split):
    M, K = x.shape
    N = w.shape[0]
    assert K % (split * 64) == 0
    K_PER = K // split
    part = torch.empty((split, M, N), device=x.device, dtype=torch.float32)
    grid = lambda meta: (triton.cdiv(N, meta["BN"]), triton.cdiv(M, meta["BM"]), split)
    splitk_3xtf32_gemm_kernel[grid](x, w, part, M, N, K, K_PER, SPLIT=split)
    y = torch.empty((M, N), device=x.device, dtype=torch.float32)
    MN = M * N
    BLOCK = 1024
    splitk_reduce_bias_relu_kernel[(triton.cdiv(MN, BLOCK),)](
        part, b, y, MN, N, SPLIT=split, RELU=relu, BLOCK=BLOCK)
    return y


class ModelNew(Model):
    def forward(self, x):
        x = x.contiguous().float()
        layers = [m for m in self.network if isinstance(m, nn.Linear)]
        for i, lin in enumerate(layers):
            N = lin.weight.shape[0]
            split = 8 if N >= 16384 else 16
            x = linear(x, lin.weight.contiguous(), lin.bias, relu=(i < len(layers) - 1), split=split)
        return x
