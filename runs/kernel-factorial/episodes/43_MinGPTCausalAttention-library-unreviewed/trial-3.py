import math
import torch
import torch.nn as nn
import triton
import triton.language as tl
from reference import Model


@triton.jit
def causal_flash_attn_fwd(QKV, Y, T, C, H, qk_scale,
                          HS: tl.constexpr, D: tl.constexpr,
                          BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    pid_m = tl.num_programs(0) - 1 - tl.program_id(0)
    bh = tl.program_id(1)
    b = bh // H
    h = bh % H
    row_stride = 3 * C
    base = QKV + b.to(tl.int64) * T * row_stride + h * HS
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, D)
    dmask = offs_d < HS
    q = tl.load(base + offs_m[:, None] * row_stride + offs_d[None, :],
                mask=(offs_m[:, None] < T) & dmask[None, :], other=0.0)
    m_i = tl.full([BLOCK_M], float('-inf'), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, D], tl.float32)
    kbase = base + C
    vbase = base + 2 * C
    end = tl.minimum((pid_m + 1) * BLOCK_M, T)
    for start_n in range(0, end, BLOCK_N):
        cols = start_n + offs_n
        kv_mask = (cols[:, None] < T) & dmask[None, :]
        k = tl.load(kbase + cols[:, None] * row_stride + offs_d[None, :], mask=kv_mask, other=0.0)
        s = tl.dot(q, tl.trans(k), input_precision="tf32") * qk_scale
        s = tl.where((offs_m[:, None] >= cols[None, :]) & (cols[None, :] < T), s, float('-inf'))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        alpha = tl.math.exp2(m_i - m_new)
        p = tl.math.exp2(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        v = tl.load(vbase + cols[:, None] * row_stride + offs_d[None, :], mask=kv_mask, other=0.0)
        acc = acc * alpha[:, None] + tl.dot(p, v, input_precision="tf32")
        m_i = m_new
    acc = acc / l_i[:, None]
    ybase = Y + b.to(tl.int64) * T * C + h * HS
    tl.store(ybase + offs_m[:, None] * C + offs_d[None, :], acc,
             mask=(offs_m[:, None] < T) & dmask[None, :])


@triton.jit
def linear_bias_tf32(A, W, BIAS, OUT, M, N, K,
                     BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GROUP: tl.constexpr):
    pid = tl.program_id(0)
    num_m = tl.cdiv(M, BM)
    num_n = tl.cdiv(N, BN)
    per_group = GROUP * num_n
    g = pid // per_group
    first_m = g * GROUP
    gsz = tl.minimum(num_m - first_m, GROUP)
    pid_m = first_m + (pid % per_group) % gsz
    pid_n = (pid % per_group) // gsz
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    a_ptr = A + offs_m[:, None].to(tl.int64) * K + offs_k[None, :]
    w_ptr = W + offs_n[:, None] * K + offs_k[None, :]
    acc = tl.zeros([BM, BN], tl.float32)
    for k in range(0, K, BK):
        a = tl.load(a_ptr, mask=offs_m[:, None] < M, other=0.0)
        w = tl.load(w_ptr, mask=offs_n[:, None] < N, other=0.0)
        acc = tl.dot(a, tl.trans(w), acc, input_precision="tf32")
        a_ptr += BK
        w_ptr += BK
    acc += tl.load(BIAS + offs_n, mask=offs_n < N, other=0.0)[None, :]
    tl.store(OUT + offs_m[:, None].to(tl.int64) * N + offs_n[None, :], acc,
             mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


def linear(x2d, w, b):
    M, K = x2d.shape
    N = w.shape[0]
    out = torch.empty((M, N), device=x2d.device, dtype=x2d.dtype)
    BM, BN, BK = 128, 128, 32
    grid = (triton.cdiv(M, BM) * triton.cdiv(N, BN),)
    linear_bias_tf32[grid](x2d, w, b, out, M, N, K, BM=BM, BN=BN, BK=BK, GROUP=8,
                           num_warps=8, num_stages=4)
    return out


class ModelNew(Model):
    def forward(self, x):
        B, T, C = x.size()
        H = self.n_head
        HS = C // H
        x2 = x.contiguous().view(B * T, C)
        qkv = linear(x2, self.c_attn.weight, self.c_attn.bias)
        y = torch.empty((B, T, C), device=x.device, dtype=x.dtype)
        BLOCK_M, BLOCK_N = 128, 64
        D = triton.next_power_of_2(HS)
        grid = (triton.cdiv(T, BLOCK_M), B * H)
        causal_flash_attn_fwd[grid](qkv, y, T, C, H, (1.0 / math.sqrt(HS)) * 1.4426950408889634,
                                    HS=HS, D=D, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
                                    num_warps=8, num_stages=2)
        out = linear(y.view(B * T, C), self.c_proj.weight, self.c_proj.bias)
        return out.view(B, T, C)
