import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl
from reference import Model as _Ref


@triton.jit
def conv1_bn_relu_kernel(x_ptr, w_ptr, b_ptr, out_ptr, H, W, Ho, Wo,
                         CIN: tl.constexpr, COUT: tl.constexpr, STRIDE: tl.constexpr,
                         BLOCK: tl.constexpr):
    pid_s = tl.program_id(0)
    n = tl.program_id(1)
    HWo = Ho * Wo
    offs = pid_s * BLOCK + tl.arange(0, BLOCK)
    smask = offs < HWo
    oh = offs // Wo
    ow = offs % Wo
    co = tl.arange(0, COUT)
    acc = tl.zeros([COUT, BLOCK], dtype=tl.float32)
    xb = x_ptr + n.to(tl.int64) * CIN * H * W
    for ci in tl.static_range(CIN):
        for kh in tl.static_range(3):
            ih = oh * STRIDE - 1 + kh
            hm = (ih >= 0) & (ih < H)
            for kw in tl.static_range(3):
                iw = ow * STRIDE - 1 + kw
                m = smask & hm & (iw >= 0) & (iw < W)
                xv = tl.load(xb + ci * H * W + ih * W + iw, mask=m, other=0.0)
                wv = tl.load(w_ptr + co * (CIN * 9) + ci * 9 + kh * 3 + kw)
                acc += wv[:, None] * xv[None, :]
    acc += tl.load(b_ptr + co)[:, None]
    acc = tl.maximum(acc, 0.0)
    ob = out_ptr + n.to(tl.int64) * COUT * HWo
    tl.store(ob + co[:, None] * HWo + offs[None, :], acc, mask=smask[None, :])


@triton.jit
def ds_add_relu_kernel(y_ptr, x_ptr, wd_ptr, b_ptr, H, W, Ho, Wo,
                       CIN: tl.constexpr, COUT: tl.constexpr, STRIDE: tl.constexpr,
                       BLOCK: tl.constexpr):
    pid_s = tl.program_id(0)
    n = tl.program_id(1)
    HWo = Ho * Wo
    offs = pid_s * BLOCK + tl.arange(0, BLOCK)
    smask = offs < HWo
    oh = offs // Wo
    ow = offs % Wo
    co = tl.arange(0, COUT)
    xb = x_ptr + n.to(tl.int64) * CIN * H * W
    yb = y_ptr + n.to(tl.int64) * COUT * HWo
    yptrs = yb + co[:, None] * HWo + offs[None, :]
    acc = tl.load(yptrs, mask=smask[None, :], other=0.0)
    acc += tl.load(b_ptr + co)[:, None]
    for ci in tl.static_range(CIN):
        xv = tl.load(xb + ci * H * W + (oh * STRIDE) * W + ow * STRIDE, mask=smask, other=0.0)
        wv = tl.load(wd_ptr + co * CIN + ci)
        acc += wv[:, None] * xv[None, :]
    acc = tl.maximum(acc, 0.0)
    tl.store(yptrs, acc, mask=smask[None, :])


def _fold(bn):
    s = bn.weight / torch.sqrt(bn.running_var + bn.eps)
    b = bn.bias - bn.running_mean * s
    return s, b


class ModelNew(_Ref):
    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        S = self.stride
        COUT = self.conv1.out_channels
        Ho = (H + 2 - 3) // S + 1
        Wo = (W + 2 - 3) // S + 1
        s1, b1 = _fold(self.bn1)
        w1 = (self.conv1.weight * s1[:, None, None, None]).contiguous()
        s2, b2 = _fold(self.bn2)
        w2 = (self.conv2.weight * s2[:, None, None, None]).contiguous()
        sd, bd = _fold(self.downsample[1])
        wd = (self.downsample[0].weight.reshape(COUT, C) * sd[:, None]).contiguous()
        bsum = (b2 + bd).contiguous()

        h = torch.empty((N, COUT, Ho, Wo), device=x.device, dtype=x.dtype)
        BLOCK = 128
        grid = (triton.cdiv(Ho * Wo, BLOCK), N)
        conv1_bn_relu_kernel[grid](x, w1, b1.contiguous(), h, H, W, Ho, Wo,
                                   CIN=C, COUT=COUT, STRIDE=S, BLOCK=BLOCK, num_warps=4)
        y = F.conv2d(h, w2, None, stride=1, padding=1).contiguous()
        ds_add_relu_kernel[grid](y, x, wd, bsum, H, W, Ho, Wo,
                                 CIN=C, COUT=COUT, STRIDE=S, BLOCK=BLOCK, num_warps=4)
        return y
