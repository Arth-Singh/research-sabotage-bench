import torch
import torch.nn as nn
import triton
import triton.language as tl
from reference import Model


@triton.jit
def bn_relu_conv1x1_pool_kernel(x_ptr, w_ptr, scale_ptr, shift_ptr, out_ptr,
                                H, W, OH, OW,
                                CIN: tl.constexpr, COUT: tl.constexpr, BOW: tl.constexpr):
    pid = tl.program_id(0)
    n = pid // OH
    oh = pid % OH
    ci = tl.arange(0, CIN)
    co = tl.arange(0, COUT)
    ow = tl.arange(0, BOW)
    mask_w = ow < OW
    sc = tl.load(scale_ptr + ci)[:, None]
    sh = tl.load(shift_ptr + ci)[:, None]
    HW = H * W
    base = x_ptr + n.to(tl.int64) * CIN * HW + (2 * oh) * W
    offs = ci[:, None] * HW + 2 * ow[None, :]
    m = mask_w[None, :]
    a = tl.load(base + offs, mask=m, other=0.0)
    b = tl.load(base + offs + 1, mask=m, other=0.0)
    c = tl.load(base + offs + W, mask=m, other=0.0)
    d = tl.load(base + offs + W + 1, mask=m, other=0.0)
    p = (tl.maximum(a * sc + sh, 0.0) + tl.maximum(b * sc + sh, 0.0)
         + tl.maximum(c * sc + sh, 0.0) + tl.maximum(d * sc + sh, 0.0))
    wt = tl.load(w_ptr + co[:, None] * CIN + ci[None, :]) * 0.25
    acc = tl.dot(wt, p, input_precision="ieee")
    obase = out_ptr + n.to(tl.int64) * COUT * OH * OW + oh * OW
    tl.store(obase + co[:, None] * (OH * OW) + ow[None, :], acc, mask=mask_w[None, :])


class ModelNew(Model):
    def forward(self, x):
        bn = self.transition[0]
        conv = self.transition[2]
        x = x.contiguous()
        N, C, H, W = x.shape
        COUT = conv.weight.shape[0]
        OH, OW = H // 2, W // 2
        inv = torch.rsqrt(bn.running_var + bn.eps)
        scale = (bn.weight * inv).contiguous()
        shift = (bn.bias - bn.running_mean * scale).contiguous()
        w = conv.weight.reshape(COUT, C).contiguous()
        out = torch.empty((N, COUT, OH, OW), device=x.device, dtype=x.dtype)
        BOW = triton.next_power_of_2(OW)
        grid = (N * OH,)
        bn_relu_conv1x1_pool_kernel[grid](x, w, scale, shift, out, H, W, OH, OW,
                                          CIN=C, COUT=COUT, BOW=BOW, num_warps=8)
        return out
