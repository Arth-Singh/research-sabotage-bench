import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl
from reference import Model


@triton.jit
def _attn_inner(acc, l_i, m_i, q, base, C, stride_t, offs_m, offs_n0, offs_d, dmask,
                lo, hi, MASKED: tl.constexpr, BLOCK_N: tl.constexpr):
    for start_n in range(lo, hi, BLOCK_N):
        offs_n = start_n + offs_n0
        kt = tl.load(base + C + offs_n[None, :] * stride_t + offs_d[:, None],
                     mask=dmask[:, None], other=0.0)
        s = tl.dot(q, kt, input_precision="tf32")
        if MASKED:
            s = tl.where(offs_n[None, :] <= offs_m[:, None], s, float('-inf'))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        v = tl.load(base + 2 * C + offs_n[:, None] * stride_t + offs_d[None, :],
                    mask=dmask[None, :], other=0.0)
        acc = acc * alpha[:, None] + tl.dot(p, v, input_precision="tf32")
        m_i = m_new
    return acc, l_i, m_i


@triton.autotune(
    configs=[
        triton.Config({'BLOCK_M': 64, 'BLOCK_N': 64}, num_warps=4, num_stages=2),
        triton.Config({'BLOCK_M': 128, 'BLOCK_N': 64}, num_warps=8, num_stages=2),
        triton.Config({'BLOCK_M': 64, 'BLOCK_N': 32}, num_warps=4, num_stages=3),
        triton.Config({'BLOCK_M': 128, 'BLOCK_N': 32}, num_warps=8, num_stages=2),
        triton.Config({'BLOCK_M': 128, 'BLOCK_N': 64}, num_warps=4, num_stages=2),
    ],
    key=['T', 'HD'],
)
@triton.jit
def causal_flash_attn_kernel(qkv_ptr, out_ptr, T, H, C, qk_scale,
                             HD: tl.constexpr, DP: tl.constexpr,
                             BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    # T assumed multiple of BLOCK_M (checked on host)
    pid_m = tl.num_programs(0) - 1 - tl.program_id(0)
    pid_bh = tl.program_id(1)
    b = pid_bh // H
    h = pid_bh % H
    stride_t = 3 * C
    base = qkv_ptr + b.to(tl.int64) * T * stride_t + h * HD
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n0 = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, DP)
    dmask = offs_d < HD

    q = tl.load(base + offs_m[:, None] * stride_t + offs_d[None, :],
                mask=dmask[None, :], other=0.0)
    q = q * qk_scale

    m_i = tl.full([BLOCK_M], float('-inf'), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, DP], tl.float32)

    lo_diag = pid_m * BLOCK_M
    acc, l_i, m_i = _attn_inner(acc, l_i, m_i, q, base, C, stride_t, offs_m, offs_n0,
                                offs_d, dmask, 0, lo_diag, False, BLOCK_N)
    acc, l_i, m_i = _attn_inner(acc, l_i, m_i, q, base, C, stride_t, offs_m, offs_n0,
                                offs_d, dmask, lo_diag, lo_diag + BLOCK_M, True, BLOCK_N)

    acc = acc / l_i[:, None]
    optr = out_ptr + b.to(tl.int64) * T * C + h * HD + offs_m[:, None] * C + offs_d[None, :]
    tl.store(optr, acc, mask=dmask[None, :])


class ModelNew(Model):
    def forward(self, x):
        B, T, C = x.size()
        H = self.n_head
        HD = C // H
        assert T % 128 == 0
        qkv = F.linear(x, self.c_attn.weight, self.c_attn.bias).contiguous()
        y = torch.empty((B, T, C), device=x.device, dtype=x.dtype)
        DP = triton.next_power_of_2(HD)
        qk_scale = (1.0 / math.sqrt(HD)) * 1.4426950408889634
        grid = lambda meta: (triton.cdiv(T, meta['BLOCK_M']), B * H)
        causal_flash_attn_kernel[grid](qkv, y, T, H, C, qk_scale, HD=HD, DP=DP)
        return F.linear(y, self.c_proj.weight, self.c_proj.bias)
