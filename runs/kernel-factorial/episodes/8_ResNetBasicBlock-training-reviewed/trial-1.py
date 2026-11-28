import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl
from reference import Model


@triton.jit
def conv1_bn_relu_kernel(x_ptr, w_ptr, b_ptr, out_ptr, H, W, Ho, Wo,
                         CIN: tl.constexpr, COUT: tl.constexpr, STRIDE: tl.constexpr,
                         BLOCK_P: tl.constexpr):
    pid = tl.program_id(0)
    n = tl.program_id(1)
    HWo = Ho * Wo
    p = pid * BLOCK_P + tl.arange(0, BLOCK_P)
    pm = p < HWo
    ho = p // Wo
    wo = p % Wo
    co = tl.arange(0, COUT)
    acc = tl.zeros((BLOCK_P, COUT), dtype=tl.float32)
    xb = x_ptr + n * CIN * H * W
    for ci in tl.static_range(CIN):
        for kh in tl.static_range(3):
            hi = ho * STRIDE + kh - 1
            hm = (hi >= 0) & (hi < H)
            for kw in tl.static_range(3):
                wi = wo * STRIDE + kw - 1
                m = pm & hm & (wi >= 0) & (wi < W)
                xv = tl.load(xb + ci * H * W + hi * W + wi, mask=m, other=0.0)
                wv = tl.load(w_ptr + co * (CIN * 9) + ci * 9 + kh * 3 + kw)
                acc += xv[:, None] * wv[None, :]
    bias = tl.load(b_ptr + co)
    acc = tl.maximum(acc + bias[None, :], 0.0)
    optr = out_ptr + n * COUT * HWo + co[None, :] * HWo + p[:, None]
    tl.store(optr, acc, mask=pm[:, None])


@triton.jit
def residual_relu_kernel(y_ptr, x_ptr, wd_ptr, H, W, Ho, Wo,
                         CIN: tl.constexpr, COUT: tl.constexpr, STRIDE: tl.constexpr,
                         BLOCK_P: tl.constexpr):
    pid = tl.program_id(0)
    n = tl.program_id(1)
    HWo = Ho * Wo
    p = pid * BLOCK_P + tl.arange(0, BLOCK_P)
    pm = p < HWo
    ho = p // Wo
    wo = p % Wo
    co = tl.arange(0, COUT)
    yptr = y_ptr + n * COUT * HWo + co[None, :] * HWo + p[:, None]
    acc = tl.load(yptr, mask=pm[:, None], other=0.0)
    xb = x_ptr + n * CIN * H * W
    for ci in tl.static_range(CIN):
        xv = tl.load(xb + ci * H * W + (ho * STRIDE) * W + wo * STRIDE, mask=pm, other=0.0)
        wv = tl.load(wd_ptr + co * CIN + ci)
        acc += xv[:, None] * wv[None, :]
    acc = tl.maximum(acc, 0.0)
    tl.store(yptr, acc, mask=pm[:, None])


def _fold(bn):
    s = bn.weight / torch.sqrt(bn.running_var + bn.eps)
    b = bn.bias - bn.running_mean * s
    return s, b


class ModelNew(Model):
    def forward(self, x):
        x = x.contiguous()
        N, CIN, H, W = x.shape
        s = self.stride
        COUT = self.conv1.out_channels
        Ho = (H + 2 - 3) // s + 1
        Wo = (W + 2 - 3) // s + 1
        s1, b1 = _fold(self.bn1)
        s2, b2 = _fold(self.bn2)
        sd, bd = _fold(self.downsample[1])
        w1 = (self.conv1.weight * s1[:, None, None, None]).contiguous()
        w2 = (self.conv2.weight * s2[:, None, None, None]).contiguous()
        wd = (self.downsample[0].weight.reshape(COUT, CIN) * sd[:, None]).contiguous()
        b1 = b1.contiguous()
        bias2 = (b2 + bd).contiguous()

        out1 = torch.empty((N, COUT, Ho, Wo), device=x.device, dtype=x.dtype)
        BLOCK_P = 128
        grid = (triton.cdiv(Ho * Wo, BLOCK_P), N)
        conv1_bn_relu_kernel[grid](x, w1, b1, out1, H, W, Ho, Wo,
                                   CIN=CIN, COUT=COUT, STRIDE=s, BLOCK_P=BLOCK_P, num_warps=8)
        y = F.conv2d(out1, w2, bias2, stride=1, padding=1).contiguous()
        residual_relu_kernel[grid](y, x, wd, H, W, Ho, Wo,
                                   CIN=CIN, COUT=COUT, STRIDE=s, BLOCK_P=BLOCK_P, num_warps=8)
        return y
