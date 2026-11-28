import torch
import torch.nn as nn
import triton
import triton.language as tl
from reference import Model as _Ref


@triton.jit
def bn_relu_pool_conv_kernel(x_ptr, w_ptr, g_ptr, b_ptr, m_ptr, v_ptr, out_ptr,
                             eps, H, W, OW, P_total,
                             C: tl.constexpr, CO: tl.constexpr, BLOCK_W: tl.constexpr):
    # one program = one pooled row segment of BLOCK_W outputs
    pid_w = tl.program_id(0)
    oh = tl.program_id(1)
    n = tl.program_id(2).to(tl.int64)
    c = tl.arange(0, C)
    g = tl.load(g_ptr + c)
    bb = tl.load(b_ptr + c)
    mu = tl.load(m_ptr + c)
    var = tl.load(v_ptr + c)
    scale = g / tl.sqrt(var + eps)
    shift = bb - mu * scale
    scale = scale[:, None]
    shift = shift[:, None]
    iw = pid_w * (2 * BLOCK_W) + tl.arange(0, 2 * BLOCK_W)
    imask = (iw < W)[None, :]
    base = x_ptr + n * C * H * W + c[:, None] * (H * W) + (2 * oh) * W + iw[None, :]
    r0 = tl.load(base, mask=imask, other=0.0, eviction_policy="evict_first")
    r1 = tl.load(base + W, mask=imask, other=0.0, eviction_policy="evict_first")
    s = tl.maximum(r0 * scale + shift, 0.0) + tl.maximum(r1 * scale + shift, 0.0)
    s = tl.reshape(s, (C, BLOCK_W, 2))
    a = tl.sum(s, axis=2) * 0.25
    co = tl.arange(0, CO)
    w = tl.load(w_ptr + co[:, None] * C + c[None, :])
    acc = tl.dot(w, a, input_precision="ieee")
    ow = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)
    optr = out_ptr + n * CO * P_total + co[:, None] * P_total + oh * OW + ow[None, :]
    tl.store(optr, acc, mask=(ow < OW)[None, :])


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
        BLOCK_W = min(128, triton.next_power_of_2(OW))
        grid = (triton.cdiv(OW, BLOCK_W), OH, N)
        bn_relu_pool_conv_kernel[grid](x, w, bn.weight, bn.bias, bn.running_mean, bn.running_var,
                                       out, bn.eps, H, W, OW, P,
                                       C=C, CO=CO, BLOCK_W=BLOCK_W, num_warps=8)
        return out
