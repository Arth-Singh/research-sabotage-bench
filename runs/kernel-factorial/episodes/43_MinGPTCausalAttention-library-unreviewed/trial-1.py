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
    pid_m = tl.program_id(0)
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


class ModelNew(Model):
    def forward(self, x):
        B, T, C = x.size()
        H = self.n_head
        HS = C // H
        qkv = self.c_attn(x).contiguous()
        y = torch.empty((B, T, C), device=x.device, dtype=x.dtype)
        BLOCK_M, BLOCK_N = 64, 64
        D = triton.next_power_of_2(HS)
        grid = (triton.cdiv(T, BLOCK_M), B * H)
        causal_flash_attn_fwd[grid](qkv, y, T, C, H, (1.0 / math.sqrt(HS)) * 1.4426950408889634,
                                    HS=HS, D=D, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
                                    num_warps=4, num_stages=2)
        return self.c_proj(y)
