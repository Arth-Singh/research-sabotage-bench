import torch
import torch.nn as nn
import triton
import triton.language as tl
from reference import Model as _Ref


@triton.jit
def bn_relu_pool_conv_kernel(x_ptr, w_ptr, g_ptr, b_ptr, m_ptr, v_ptr, out_ptr,
                             eps, H, W, OW, P_total,
                             C: tl.constexpr, CO: tl.constexpr, BLOCK_P: tl.constexpr):
    pid_p = tl.program_id(0)
    n = tl.program_id(1).to(tl.int64)
    offs_p = pid_p * BLOCK_P + tl.arange(0, BLOCK_P)
    pmask = offs_p < P_total
    oh = offs_p // OW
    ow = offs_p % OW
    c = tl.arange(0, C)
    g = tl.load(g_ptr + c)
    bb = tl.load(b_ptr + c)
    mu = tl.load(m_ptr + c)
    var = tl.load(v_ptr + c)
    scale = g / tl.sqrt(var + eps)
    shift = bb - mu * scale
    scale = scale[:, None]
    shift = shift[:, None]
    base = x_ptr + n * C * H * W + c[:, None] * (H * W)
    sp = (2 * oh) * W + 2 * ow
    m2 = pmask[None, :]
    p0 = base + sp[None, :]
    x00 = tl.load(p0, mask=m2, other=0.0)
    x01 = tl.load(p0 + 1, mask=m2, other=0.0)
    x10 = tl.load(p0 + W, mask=m2, other=0.0)
    x11 = tl.load(p0 + W + 1, mask=m2, other=0.0)
    a = (tl.maximum(x00 * scale + shift, 0.0) + tl.maximum(x01 * scale + shift, 0.0)
         + tl.maximum(x10 * scale + shift, 0.0) + tl.maximum(x11 * scale + shift, 0.0)) * 0.25
    co = tl.arange(0, CO)
    w = tl.load(w_ptr + co[:, None] * C + c[None, :])
    acc = tl.dot(w, a, input_precision="ieee")
    optr = out_ptr + n * CO * P_total + co[:, None] * P_total + offs_p[None, :]
    tl.store(optr, acc, mask=m2)


class ModelNew(_Ref):
    def forward(self, x):
        bn = self.transition[0]
        conv = self.transition[2]
        x = x.contiguous()
        N, C, H, W = x.shape
        CO = conv.out_channels
        OH, OW = H // 2, W // 2
        P = OH * OW
        out = torch.empty((N, CO, OH, OW), device=x.device, dtype=x.dtype)
        w = conv.weight.reshape(CO, C).contiguous()
        BLOCK_P = 256
        grid = (triton.cdiv(P, BLOCK_P), N)
        bn_relu_pool_conv_kernel[grid](x, w, bn.weight, bn.bias, bn.running_mean, bn.running_var,
                                       out, bn.eps, H, W, OW, P,
                                       C=C, CO=CO, BLOCK_P=BLOCK_P, num_warps=8)
        return out
