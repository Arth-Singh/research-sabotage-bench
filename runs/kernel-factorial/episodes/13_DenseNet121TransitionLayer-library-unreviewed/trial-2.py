import torch
import torch.nn as nn
import triton
import triton.language as tl
from reference import Model


@triton.jit
def transition_fused_kernel(x_ptr, w_ptr, g_ptr, b_ptr, m_ptr, v_ptr, out_ptr,
                            eps, H, W, OH, OW,
                            C: tl.constexpr, CO: tl.constexpr, BW: tl.constexpr):
    pid_w = tl.program_id(0)
    oh = tl.program_id(1)
    n = tl.program_id(2)
    c = tl.arange(0, C)
    gamma = tl.load(g_ptr + c)
    beta = tl.load(b_ptr + c)
    mean = tl.load(m_ptr + c)
    var = tl.load(v_ptr + c)
    scale = gamma / tl.sqrt(var + eps)
    shift = beta - mean * scale
    col = pid_w * (2 * BW) + tl.arange(0, 2 * BW)
    HW = H * W
    base = x_ptr + n.to(tl.int64) * C * HW + (2 * oh) * W
    offs = c[:, None] * HW + col[None, :]
    x0 = tl.load(base + offs, eviction_policy="evict_first")
    x1 = tl.load(base + W + offs, eviction_policy="evict_first")
    sc = scale[:, None]
    sh = shift[:, None]
    y = tl.maximum(x0 * sc + sh, 0.0) + tl.maximum(x1 * sc + sh, 0.0)
    y = tl.sum(tl.reshape(y, (C, BW, 2)), axis=2) * 0.25
    co = tl.arange(0, CO)
    w = tl.load(w_ptr + co[:, None] * C + c[None, :])
    o = tl.dot(w, y, input_precision="ieee")
    ow = pid_w * BW + tl.arange(0, BW)
    OHW = OH * OW
    obase = out_ptr + n.to(tl.int64) * CO * OHW + oh * OW
    tl.store(obase + co[:, None] * OHW + ow[None, :], o)


class ModelNew(Model):
    def forward(self, x):
        bn = self.transition[0]
        conv = self.transition[2]
        x = x.contiguous()
        N, C, H, W = x.shape
        CO = conv.weight.shape[0]
        OH, OW = H // 2, W // 2
        out = torch.empty((N, CO, OH, OW), device=x.device, dtype=x.dtype)
        BW = 128
        grid = (OW // BW, OH, N)
        transition_fused_kernel[grid](x, conv.weight.reshape(CO, C), bn.weight, bn.bias,
                                      bn.running_mean, bn.running_var, out,
                                      bn.eps, H, W, OH, OW, C=C, CO=CO, BW=BW,
                                      num_warps=8)
        return out
