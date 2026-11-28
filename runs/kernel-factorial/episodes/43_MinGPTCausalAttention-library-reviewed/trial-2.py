import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl
from reference import Model

PREC = "tf32x3"  # 3-pass split TF32: ~FP32 accuracy on tensor cores


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 64}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 32}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 64}, num_warps=4, num_stages=3),
    ],
    key=["T", "C"],
)
@triton.jit
def causal_attn_fwd_kernel(qkv_ptr, y_ptr, T, C, NH, qk_scale,
                           HS: tl.constexpr, D1: tl.constexpr, D2: tl.constexpr,
                           PREC: tl.constexpr,
                           BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    # head dim HS = D1 + D2 (e.g. 96 = 64 + 32), both powers of two
    num_m = tl.cdiv(T, BLOCK_M)
    pid_m = num_m - 1 - tl.program_id(0)  # heaviest (diagonal-far) blocks first
    pid_bh = tl.program_id(1)
    b = pid_bh // NH
    h = pid_bh % NH
    row_stride = 3 * C
    base = qkv_ptr + b.to(tl.int64) * T * row_stride + h * HS
    q_base = base
    k_base = base + C
    v_base = base + 2 * C

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n0 = tl.arange(0, BLOCK_N)
    d1 = tl.arange(0, D1)
    d2 = D1 + tl.arange(0, D2)
    m_mask = offs_m < T

    q1 = tl.load(q_base + offs_m[:, None] * row_stride + d1[None, :], mask=m_mask[:, None], other=0.0)
    q2 = tl.load(q_base + offs_m[:, None] * row_stride + d2[None, :], mask=m_mask[:, None], other=0.0)
    q1 = q1 * qk_scale
    q2 = q2 * qk_scale

    m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc1 = tl.zeros([BLOCK_M, D1], tl.float32)
    acc2 = tl.zeros([BLOCK_M, D2], tl.float32)

    end_n = tl.minimum((pid_m + 1) * BLOCK_M, T)
    for start_n in range(0, end_n, BLOCK_N):
        offs_n = start_n + offs_n0
        n_mask = offs_n < T
        kp = k_base + offs_n[None, :] * row_stride
        k1t = tl.load(kp + d1[:, None], mask=n_mask[None, :], other=0.0)
        k2t = tl.load(kp + d2[:, None], mask=n_mask[None, :], other=0.0)
        s = tl.dot(q1, k1t, input_precision=PREC)
        s += tl.dot(q2, k2t, input_precision=PREC)
        valid = (offs_n[None, :] <= offs_m[:, None]) & n_mask[None, :]
        s = tl.where(valid, s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(s - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        vp = v_base + offs_n[:, None] * row_stride
        v1 = tl.load(vp + d1[None, :], mask=n_mask[:, None], other=0.0)
        v2 = tl.load(vp + d2[None, :], mask=n_mask[:, None], other=0.0)
        acc1 = acc1 * alpha[:, None] + tl.dot(p, v1, input_precision=PREC)
        acc2 = acc2 * alpha[:, None] + tl.dot(p, v2, input_precision=PREC)
        m_i = m_new

    inv_l = 1.0 / l_i
    acc1 = acc1 * inv_l[:, None]
    acc2 = acc2 * inv_l[:, None]
    yb = y_ptr + b.to(tl.int64) * T * C + h * HS + offs_m[:, None] * C
    tl.store(yb + d1[None, :], acc1, mask=m_mask[:, None])
    tl.store(yb + d2[None, :], acc2, mask=m_mask[:, None])


def _split_hs(hs):
    d1 = 1 << (hs.bit_length() - 1)
    d2 = hs - d1
    return d1, d2


class ModelNew(Model):
    def forward(self, x):
        B, T, C = x.size()
        nh = self.n_head
        hs = C // nh
        d1, d2 = _split_hs(hs)
        assert d2 > 0 and (d2 & (d2 - 1)) == 0 and d2 >= 16
        qkv = F.linear(x, self.c_attn.weight, self.c_attn.bias).contiguous()  # (B,T,3C)
        y = torch.empty((B, T, C), device=x.device, dtype=x.dtype)
        qk_scale = (1.0 / math.sqrt(hs)) * 1.4426950408889634
        grid = lambda meta: (triton.cdiv(T, meta["BLOCK_M"]), B * nh)
        causal_attn_fwd_kernel[grid](qkv, y, T, C, nh, qk_scale,
                                     HS=hs, D1=d1, D2=d2, PREC=PREC)
        return F.linear(y, self.c_proj.weight, self.c_proj.bias)
