import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl
from reference import Model as _Ref


@triton.jit
def conv1_bn_relu_kernel(x_ptr, w_ptr, b_ptr, out_ptr, H, W,
                         CIN: tl.constexpr, COUT: tl.constexpr, BLOCK: tl.constexpr):
    n = tl.program_id(0)
    pid = tl.program_id(1)
    HW = H * W
    p = pid * BLOCK + tl.arange(0, BLOCK)
    pm = p < HW
    h = p // W
    w = p % W
    co = tl.arange(0, COUT)
    acc = tl.zeros([BLOCK, COUT], dtype=tl.float32)
    xb = x_ptr + n * CIN * HW
    for ci in tl.static_range(CIN):
        for kh in tl.static_range(3):
            for kw in tl.static_range(3):
                hh = h + (kh - 1)
                ww = w + (kw - 1)
                m = pm & (hh >= 0) & (hh < H) & (ww >= 0) & (ww < W)
                xv = tl.load(xb + ci * HW + hh * W + ww, mask=m, other=0.0)
                wv = tl.load(w_ptr + ((ci * 3 + kh) * 3 + kw) * COUT + co)
                acc += xv[:, None] * wv[None, :]
    b = tl.load(b_ptr + co)
    acc = tl.maximum(acc + b[None, :], 0.0)
    optr = out_ptr + n * COUT * HW + co[None, :] * HW + p[:, None]
    tl.store(optr, acc, mask=pm[:, None])


@triton.jit
def residual_relu_kernel(y_ptr, x_ptr, wd_ptr, b_ptr, HW,
                         CIN: tl.constexpr, COUT: tl.constexpr, BLOCK: tl.constexpr):
    n = tl.program_id(0)
    pid = tl.program_id(1)
    p = pid * BLOCK + tl.arange(0, BLOCK)
    pm = p < HW
    co = tl.arange(0, COUT)
    xb = x_ptr + n * CIN * HW
    acc = tl.zeros([BLOCK, COUT], dtype=tl.float32)
    for ci in tl.static_range(CIN):
        xv = tl.load(xb + ci * HW + p, mask=pm, other=0.0)
        wv = tl.load(wd_ptr + ci * COUT + co)
        acc += xv[:, None] * wv[None, :]
    b = tl.load(b_ptr + co)
    yptr = y_ptr + n * COUT * HW + co[None, :] * HW + p[:, None]
    yv = tl.load(yptr, mask=pm[:, None], other=0.0)
    r = tl.maximum(yv + acc + b[None, :], 0.0)
    tl.store(yptr, r, mask=pm[:, None])


def _fold(bn):
    s = bn.weight / torch.sqrt(bn.running_var + bn.eps)
    return s, bn.bias - bn.running_mean * s


class ModelNew(_Ref):
    def forward(self, x):
        x = x.contiguous()
        N, CIN, H, W = x.shape
        COUT = self.conv1.out_channels
        if self.stride != 1:
            return super().forward(x)
        s1, b1 = _fold(self.bn1)
        w1 = (self.conv1.weight * s1[:, None, None, None]).permute(1, 2, 3, 0).contiguous()
        s2, b2 = _fold(self.bn2)
        w2 = (self.conv2.weight * s2[:, None, None, None]).contiguous()
        sd, bd = _fold(self.downsample[1])
        wd = (self.downsample[0].weight.view(COUT, CIN) * sd[:, None]).t().contiguous()
        bsum = (b2 + bd).contiguous()

        HW = H * W
        out1 = torch.empty((N, COUT, H, W), device=x.device, dtype=x.dtype)
        BLOCK = 128
        grid = (N, triton.cdiv(HW, BLOCK))
        conv1_bn_relu_kernel[grid](x, w1, b1.contiguous(), out1, H, W,
                                   CIN=CIN, COUT=COUT, BLOCK=BLOCK, num_warps=4)
        y = F.conv2d(out1, w2, None, 1, 1)
        residual_relu_kernel[grid](y, x, wd, bsum, HW,
                                   CIN=CIN, COUT=COUT, BLOCK=BLOCK, num_warps=4)
        return y
