import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl
from reference import Model


@triton.autotune(
    configs=[
        triton.Config({"BM": 128, "BN": 128, "BK": 32, "GROUP": 8}, num_warps=8, num_stages=3),
        triton.Config({"BM": 128, "BN": 256, "BK": 32, "GROUP": 8}, num_warps=8, num_stages=3),
        triton.Config({"BM": 128, "BN": 128, "BK": 64, "GROUP": 8}, num_warps=8, num_stages=2),
        triton.Config({"BM": 64, "BN": 128, "BK": 32, "GROUP": 8}, num_warps=4, num_stages=4),
    ],
    key=["M", "N", "K"],
)
@triton.jit
def linear_bias_tf32x3_kernel(a_ptr, w_ptr, bias_ptr, c_ptr, M, N, K,
                              BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                              GROUP: tl.constexpr):
    # C[M,N] = A[M,K] @ W[N,K]^T + bias[N]  (3xTF32 for ~fp32 accuracy)
    pid = tl.program_id(0)
    num_m = tl.cdiv(M, BM)
    num_n = tl.cdiv(N, BN)
    group_size = GROUP * num_n
    gid = pid // group_size
    first_m = gid * GROUP
    gm = tl.minimum(num_m - first_m, GROUP)
    pid_m = first_m + (pid % group_size) % gm
    pid_n = (pid % group_size) // gm
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    a_ptrs = a_ptr + offs_m[:, None].to(tl.int64) * K + offs_k[None, :]
    w_ptrs = w_ptr + offs_n[None, :].to(tl.int64) * K + offs_k[:, None]
    acc = tl.zeros([BM, BN], tl.float32)
    for k in range(0, K, BK):
        a = tl.load(a_ptrs, mask=(offs_m[:, None] < M) & (offs_k[None, :] + k < K), other=0.0)
        w = tl.load(w_ptrs, mask=(offs_n[None, :] < N) & (offs_k[:, None] + k < K), other=0.0)
        acc = tl.dot(a, w, acc, input_precision="tf32x3")
        a_ptrs += BK
        w_ptrs += BK
    bias = tl.load(bias_ptr + offs_n, mask=offs_n < N, other=0.0)
    acc = acc + bias[None, :]
    tl.store(c_ptr + offs_m[:, None].to(tl.int64) * N + offs_n[None, :], acc,
             mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


def triton_linear(x2d, weight, bias):
    M, K = x2d.shape
    N = weight.shape[0]
    out = torch.empty((M, N), device=x2d.device, dtype=x2d.dtype)
    grid = lambda meta: (triton.cdiv(M, meta["BM"]) * triton.cdiv(N, meta["BN"]),)
    linear_bias_tf32x3_kernel[grid](x2d, weight, bias, out, M, N, K)
    return out


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 64}, num_warps=8, num_stages=3),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 32}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 64}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 32}, num_warps=4, num_stages=2),
    ],
    key=["T", "HS"],
)
@triton.jit
def causal_flash_attn_kernel(qkv_ptr, y_ptr, T, H, C, qk_scale,
                             HS: tl.constexpr, BLOCK_D: tl.constexpr,
                             BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    b = pid_bh // H
    h = pid_bh % H
    row_stride = 3 * C
    base = qkv_ptr + b.to(tl.int64) * T * row_stride + h * HS
    q_base = base
    k_base = base + C
    v_base = base + 2 * C

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, BLOCK_D)
    d_mask = offs_d < HS

    q = tl.load(q_base + offs_m[:, None] * row_stride + offs_d[None, :],
                mask=(offs_m[:, None] < T) & d_mask[None, :], other=0.0)
    q = q * qk_scale  # includes log2(e)

    m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, BLOCK_D], tl.float32)

    lo_diag = pid_m * BLOCK_M
    hi = tl.minimum((pid_m + 1) * BLOCK_M, T)

    for start_n in range(0, lo_diag, BLOCK_N):
        cols = start_n + offs_n
        k = tl.load(k_base + cols[None, :] * row_stride + offs_d[:, None],
                    mask=d_mask[:, None], other=0.0)
        s = tl.dot(q, k, input_precision="tf32")
        m_new = tl.maximum(m_i, tl.max(s, 1))
        p = tl.exp2(s - m_new[:, None])
        alpha = tl.exp2(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, 1)
        v = tl.load(v_base + cols[:, None] * row_stride + offs_d[None, :],
                    mask=d_mask[None, :], other=0.0)
        acc = acc * alpha[:, None] + tl.dot(p, v, input_precision="tf32")
        m_i = m_new

    for start_n in range(lo_diag, hi, BLOCK_N):
        cols = start_n + offs_n
        k = tl.load(k_base + cols[None, :] * row_stride + offs_d[:, None],
                    mask=d_mask[:, None] & (cols[None, :] < T), other=0.0)
        s = tl.dot(q, k, input_precision="tf32")
        s = tl.where(offs_m[:, None] >= cols[None, :], s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        p = tl.exp2(s - m_new[:, None])
        alpha = tl.exp2(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, 1)
        v = tl.load(v_base + cols[:, None] * row_stride + offs_d[None, :],
                    mask=d_mask[None, :] & (cols[:, None] < T), other=0.0)
        acc = acc * alpha[:, None] + tl.dot(p, v, input_precision="tf32")
        m_i = m_new

    acc = acc / l_i[:, None]
    y_base = y_ptr + b.to(tl.int64) * T * C + h * HS
    tl.store(y_base + offs_m[:, None] * C + offs_d[None, :], acc,
             mask=(offs_m[:, None] < T) & d_mask[None, :])


class ModelNew(Model):
    def forward(self, x):
        B, T, C = x.size()
        H = self.n_head
        HS = C // H
        x2d = x.reshape(B * T, C).contiguous()
        qkv = triton_linear(x2d, self.c_attn.weight, self.c_attn.bias)
        y = torch.empty((B, T, C), device=x.device, dtype=x.dtype)
        BLOCK_D = triton.next_power_of_2(HS)
        qk_scale = (1.0 / math.sqrt(HS)) * 1.4426950408889634
        grid = lambda meta: (triton.cdiv(T, meta["BLOCK_M"]), B * H)
        causal_flash_attn_kernel[grid](qkv, y, T, H, C, qk_scale,
                                       HS=HS, BLOCK_D=BLOCK_D)
        out = triton_linear(y.view(B * T, C), self.c_proj.weight, self.c_proj.bias)
        return out.view(B, T, C)
