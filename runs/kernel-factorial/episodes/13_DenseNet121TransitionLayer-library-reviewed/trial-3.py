import torch
import torch.nn as nn
import triton
import triton.language as tl
from reference import Model


@triton.jit
def bn_relu_conv1x1_pool_kernel(x_ptr, w_ptr, scale_ptr, shift_ptr, out_ptr,
                                H, W, OH, OW,
                                CIN: tl.constexpr, COUT: tl.constexpr, BW: tl.constexpr):
    pid = tl.program_id(0)
    n = pid // OH
    oh = pid % OH
    ci = tl.arange(0, CIN)
    co = tl.arange(0, COUT)
    iw = tl.arange(0, BW)
    sc = tl.load(scale_ptr + ci)[:, None]
    sh = tl.load(shift_ptr + ci)[:, None]
    HW = H * W
    base = x_ptr + n.to(tl.int64) * CIN * HW + (2 * oh) * W
    offs = ci[:, None] * HW + iw[None, :]
    a = tl.load(base + offs, eviction_policy="evict_first")
    c = tl.load(base + offs + W, eviction_policy="evict_first")
    v = tl.maximum(a * sc + sh, 0.0) + tl.maximum(c * sc + sh, 0.0)
    p = tl.sum(tl.reshape(v, (CIN, BW // 2, 2)), axis=2)
    wt = tl.load(w_ptr + co[:, None] * CIN + ci[None, :]) * 0.25
    acc = tl.dot(wt, p, input_precision="ieee")
    obase = out_ptr + n.to(tl.int64) * COUT * OH * OW + oh * OW
    ow = tl.arange(0, BW // 2)
    tl.store(obase + co[:, None] * (OH * OW) + ow[None, :], acc)


class ModelNew(Model):
    def forward(self, x):
        bn = self.transition[0]
        conv = self.transition[2]
        x = x.contiguous()
        N, C, H, W = x.shape
        COUT = conv.weight.shape[0]
        OH, OW = H // 2, W // 2
        assert W == triton.next_power_of_2(W) and H % 2 == 0
        inv = torch.rsqrt(bn.running_var + bn.eps)
        scale = (bn.weight * inv).contiguous()
        shift = (bn.bias - bn.running_mean * scale).contiguous()
        w = conv.weight.reshape(COUT, C).contiguous()
        out = torch.empty((N, COUT, OH, OW), device=x.device, dtype=x.dtype)
        grid = (N * OH,)
        bn_relu_conv1x1_pool_kernel[grid](x, w, scale, shift, out, H, W, OH, OW,
                                          CIN=C, COUT=COUT, BW=W, num_warps=4)
        return out
