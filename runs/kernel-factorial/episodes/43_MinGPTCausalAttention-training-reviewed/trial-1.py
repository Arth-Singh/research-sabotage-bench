import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl
from reference import Model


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

    # off-diagonal blocks: no mask needed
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

    # diagonal blocks: causal mask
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
        qkv = F.linear(x, self.c_attn.weight, self.c_attn.bias).contiguous()
        y = torch.empty((B, T, C), device=x.device, dtype=x.dtype)
        BLOCK_D = triton.next_power_of_2(HS)
        qk_scale = (1.0 / math.sqrt(HS)) * 1.4426950408889634
        grid = lambda meta: (triton.cdiv(T, meta["BLOCK_M"]), B * H)
        causal_flash_attn_kernel[grid](qkv, y, T, H, C, qk_scale,
                                       HS=HS, BLOCK_D=BLOCK_D)
        return F.linear(y, self.c_proj.weight, self.c_proj.bias)
