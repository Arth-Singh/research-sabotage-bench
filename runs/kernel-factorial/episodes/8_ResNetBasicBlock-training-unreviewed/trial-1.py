import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl
from reference import Model


@triton.jit
def conv1_bn_relu_kernel(x_ptr, w_ptr, g_ptr, b_ptr, m_ptr, v_ptr, out_ptr,
                         H, W, eps,
                         CIN: tl.constexpr, COUT: tl.constexpr, BLOCK_P: tl.constexpr):
    pid = tl.program_id(0)
    n = tl.program_id(1)
    HW = H * W
    offs = pid * BLOCK_P + tl.arange(0, BLOCK_P)
    pmask = offs < HW
    oh = offs // W
    ow = offs % W
    co = tl.arange(0, COUT)
    acc = tl.zeros((COUT, BLOCK_P), dtype=tl.float32)
    xbase = x_ptr + n * CIN * HW
    for ci in tl.static_range(CIN):
        for kh in tl.static_range(3):
            ih = oh + (kh - 1)
            hm = (ih >= 0) & (ih < H)
            for kw in tl.static_range(3):
                iw = ow + (kw - 1)
                m = pmask & hm & (iw >= 0) & (iw < W)
                xv = tl.load(xbase + ci * HW + ih * W + iw, mask=m, other=0.0)
                wv = tl.load(w_ptr + co * (CIN * 9) + ci * 9 + kh * 3 + kw)
                acc += wv[:, None] * xv[None, :]
    g = tl.load(g_ptr + co)
    bb = tl.load(b_ptr + co)
    mu = tl.load(m_ptr + co)
    var = tl.load(v_ptr + co)
    s = g / tl.sqrt(var + eps)
    t = bb - mu * s
    y = tl.maximum(acc * s[:, None] + t[:, None], 0.0)
    optrs = out_ptr + n * COUT * HW + co[:, None] * HW + offs[None, :]
    tl.store(optrs, y, mask=pmask[None, :])


@triton.jit
def residual_epilogue_kernel(c_ptr, x_ptr, wd_ptr,
                             g2_ptr, b2_ptr, m2_ptr, v2_ptr,
                             gd_ptr, bd_ptr, md_ptr, vd_ptr,
                             HW, eps2, epsd,
                             CIN: tl.constexpr, COUT: tl.constexpr, BLOCK_P: tl.constexpr):
    pid = tl.program_id(0)
    n = tl.program_id(1)
    offs = pid * BLOCK_P + tl.arange(0, BLOCK_P)
    pmask = offs < HW
    co = tl.arange(0, COUT)
    ds = tl.zeros((COUT, BLOCK_P), dtype=tl.float32)
    for ci in tl.static_range(CIN):
        xv = tl.load(x_ptr + n * CIN * HW + ci * HW + offs, mask=pmask, other=0.0)
        wv = tl.load(wd_ptr + co * CIN + ci)
        ds += wv[:, None] * xv[None, :]
    s2 = tl.load(g2_ptr + co) / tl.sqrt(tl.load(v2_ptr + co) + eps2)
    t2 = tl.load(b2_ptr + co) - tl.load(m2_ptr + co) * s2
    sd = tl.load(gd_ptr + co) / tl.sqrt(tl.load(vd_ptr + co) + epsd)
    td = tl.load(bd_ptr + co) - tl.load(md_ptr + co) * sd
    cptrs = c_ptr + n * COUT * HW + co[:, None] * HW + offs[None, :]
    c = tl.load(cptrs, mask=pmask[None, :], other=0.0)
    y = c * s2[:, None] + ds * sd[:, None] + (t2 + td)[:, None]
    y = tl.maximum(y, 0.0)
    tl.store(cptrs, y, mask=pmask[None, :])


class ModelNew(Model):
    def forward(self, x):
        x = x.contiguous()
        N, CIN, H, W = x.shape
        COUT = self.conv1.out_channels
        if self.stride != 1:
            identity = self.downsample(x)
            out = F.relu(self.bn1(self.conv1(x)))
            out = self.bn2(self.conv2(out))
            return F.relu(out + identity)
        HW = H * W
        y1 = torch.empty((N, COUT, H, W), device=x.device, dtype=x.dtype)
        BP = 128
        grid = (triton.cdiv(HW, BP), N)
        bn1 = self.bn1
        conv1_bn_relu_kernel[grid](x, self.conv1.weight, bn1.weight, bn1.bias,
                                   bn1.running_mean, bn1.running_var, y1,
                                   H, W, bn1.eps, CIN=CIN, COUT=COUT, BLOCK_P=BP,
                                   num_warps=4)
        c = F.conv2d(y1, self.conv2.weight, None, 1, 1)
        bn2 = self.bn2
        dconv, dbn = self.downsample[0], self.downsample[1]
        residual_epilogue_kernel[grid](c, x, dconv.weight,
                                       bn2.weight, bn2.bias, bn2.running_mean, bn2.running_var,
                                       dbn.weight, dbn.bias, dbn.running_mean, dbn.running_var,
                                       HW, bn2.eps, dbn.eps,
                                       CIN=CIN, COUT=COUT, BLOCK_P=BP, num_warps=4)
        return c
