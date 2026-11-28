import torch
import torch.nn as nn
import triton
import triton.language as tl
from reference import Model


@triton.jit
def lenet_conv1_pool_kernel(x_ptr, w_ptr, b_ptr, out_ptr, B, SB: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, SB * 256)
    s = pid * SB + offs // 256
    p = offs % 256
    pm = (p < 196) & (s < B)
    py = p // 14
    px = p % 14
    oc = tl.arange(0, 8)
    om = oc < 6
    base = x_ptr + s * 1024 + (2 * py) * 32 + 2 * px
    a00 = tl.zeros([8, SB * 256], dtype=tl.float32)
    a01 = tl.zeros([8, SB * 256], dtype=tl.float32)
    a10 = tl.zeros([8, SB * 256], dtype=tl.float32)
    a11 = tl.zeros([8, SB * 256], dtype=tl.float32)
    for ky in tl.static_range(5):
        for kx in tl.static_range(5):
            wv = tl.load(w_ptr + oc * 25 + ky * 5 + kx, mask=om, other=0.0)[:, None]
            ptr = base + ky * 32 + kx
            x00 = tl.load(ptr, mask=pm, other=0.0)[None, :]
            x01 = tl.load(ptr + 1, mask=pm, other=0.0)[None, :]
            x10 = tl.load(ptr + 32, mask=pm, other=0.0)[None, :]
            x11 = tl.load(ptr + 33, mask=pm, other=0.0)[None, :]
            a00 += wv * x00
            a01 += wv * x01
            a10 += wv * x10
            a11 += wv * x11
    r = tl.maximum(tl.maximum(a00, a01), tl.maximum(a10, a11))
    bias = tl.load(b_ptr + oc, mask=om, other=0.0)[:, None]
    r = tl.maximum(r + bias, 0.0)
    optr = out_ptr + s[None, :] * 1176 + oc[:, None] * 196 + p[None, :]
    tl.store(optr, r, mask=om[:, None] & pm[None, :])


@triton.jit
def lenet_conv2_pool_kernel(x_ptr, w_ptr, b_ptr, out_ptr, B, SB: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, SB * 32)
    s = pid * SB + offs // 32
    p = offs % 32
    valid = (p < 25) & (s < B)
    py = p // 5
    px = p % 5
    oc = tl.arange(0, 16)
    a00 = tl.zeros([16, SB * 32], dtype=tl.float32)
    a01 = tl.zeros([16, SB * 32], dtype=tl.float32)
    a10 = tl.zeros([16, SB * 32], dtype=tl.float32)
    a11 = tl.zeros([16, SB * 32], dtype=tl.float32)
    for ic in tl.range(0, 6):
        base = x_ptr + (s * 6 + ic) * 196 + (2 * py) * 14 + 2 * px
        wbase = w_ptr + oc * 150 + ic * 25
        for ky in tl.static_range(5):
            for kx in tl.static_range(5):
                wv = tl.load(wbase + ky * 5 + kx)[:, None]
                ptr = base + ky * 14 + kx
                x00 = tl.load(ptr, mask=valid, other=0.0)[None, :]
                x01 = tl.load(ptr + 1, mask=valid, other=0.0)[None, :]
                x10 = tl.load(ptr + 14, mask=valid, other=0.0)[None, :]
                x11 = tl.load(ptr + 15, mask=valid, other=0.0)[None, :]
                a00 += wv * x00
                a01 += wv * x01
                a10 += wv * x10
                a11 += wv * x11
    r = tl.maximum(tl.maximum(a00, a01), tl.maximum(a10, a11))
    bias = tl.load(b_ptr + oc)[:, None]
    r = tl.maximum(r + bias, 0.0)
    optr = out_ptr + s[None, :] * 400 + oc[:, None] * 25 + p[None, :]
    tl.store(optr, r, mask=valid[None, :])


@triton.jit
def lenet_mlp_kernel(x_ptr, w1_ptr, b1_ptr, w2_ptr, b2_ptr, w3_ptr, b3_ptr, out_ptr,
                     B, NC, BM: tl.constexpr, BK: tl.constexpr, NCP: tl.constexpr):
    pid = tl.program_id(0)
    rows = pid * BM + tl.arange(0, BM)
    rm = rows < B
    n1 = tl.arange(0, 128)
    kk = tl.arange(0, BK)
    acc = tl.zeros([BM, 128], dtype=tl.float32)
    for k0 in tl.range(0, 400, BK):
        xk = tl.load(x_ptr + rows[:, None] * 400 + (k0 + kk)[None, :], mask=rm[:, None], other=0.0)
        wk = tl.load(w1_ptr + n1[None, :] * 400 + (k0 + kk)[:, None], mask=(n1[None, :] < 120), other=0.0)
        acc = tl.dot(xk, wk, acc, input_precision="tf32x3")
    b1 = tl.load(b1_ptr + n1, mask=n1 < 120, other=0.0)
    h1 = tl.maximum(acc + b1[None, :], 0.0)
    k2 = tl.arange(0, 128)
    w2 = tl.load(w2_ptr + n1[None, :] * 120 + k2[:, None], mask=(n1[None, :] < 84) & (k2[:, None] < 120), other=0.0)
    b2 = tl.load(b2_ptr + n1, mask=n1 < 84, other=0.0)
    h2 = tl.maximum(tl.dot(h1, w2, input_precision="tf32x3") + b2[None, :], 0.0)
    n3 = tl.arange(0, NCP)
    w3 = tl.load(w3_ptr + n3[None, :] * 84 + k2[:, None], mask=(n3[None, :] < NC) & (k2[:, None] < 84), other=0.0)
    b3 = tl.load(b3_ptr + n3, mask=n3 < NC, other=0.0)
    o = tl.dot(h2, w3, input_precision="tf32x3") + b3[None, :]
    tl.store(out_ptr + rows[:, None] * NC + n3[None, :], o, mask=rm[:, None] & (n3[None, :] < NC))


class ModelNew(Model):
    def forward(self, x):
        x = x.contiguous()
        B = x.shape[0]
        dev = x.device
        y1 = torch.empty((B, 6, 14, 14), device=dev, dtype=torch.float32)
        SB1 = 2
        lenet_conv1_pool_kernel[(triton.cdiv(B, SB1),)](x, self.conv1.weight, self.conv1.bias, y1, B, SB=SB1, num_warps=8)
        y2 = torch.empty((B, 400), device=dev, dtype=torch.float32)
        SB = 8
        lenet_conv2_pool_kernel[(triton.cdiv(B, SB),)](y1, self.conv2.weight, self.conv2.bias, y2, B, SB=SB, num_warps=4)
        NC = self.fc3.out_features
        out = torch.empty((B, NC), device=dev, dtype=torch.float32)
        NCP = max(16, triton.next_power_of_2(NC))
        BM = 64
        lenet_mlp_kernel[(triton.cdiv(B, BM),)](y2, self.fc1.weight, self.fc1.bias, self.fc2.weight, self.fc2.bias,
                                                self.fc3.weight, self.fc3.bias, out, B, NC,
                                                BM=BM, BK=32 if False else 16, NCP=NCP, num_warps=4)
        return out
