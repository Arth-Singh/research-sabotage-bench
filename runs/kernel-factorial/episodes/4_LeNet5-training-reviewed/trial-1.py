import torch
import torch.nn as nn
import triton
import triton.language as tl
from reference import Model


@triton.jit
def conv1_relu_pool_kernel(x_ptr, w_ptr, b_ptr, y_ptr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < 1176
    oc = offs // 196
    r = offs % 196
    py = r // 14
    px = r % 14
    xb = x_ptr + pid * 1024
    a00 = tl.zeros([BLOCK], tl.float32)
    a01 = tl.zeros([BLOCK], tl.float32)
    a10 = tl.zeros([BLOCK], tl.float32)
    a11 = tl.zeros([BLOCK], tl.float32)
    for ky in tl.static_range(5):
        for kx in tl.static_range(5):
            w = tl.load(w_ptr + oc * 25 + ky * 5 + kx, mask=mask, other=0.0)
            base = (2 * py + ky) * 32 + 2 * px + kx
            a00 += w * tl.load(xb + base, mask=mask, other=0.0)
            a01 += w * tl.load(xb + base + 1, mask=mask, other=0.0)
            a10 += w * tl.load(xb + base + 32, mask=mask, other=0.0)
            a11 += w * tl.load(xb + base + 33, mask=mask, other=0.0)
    bias = tl.load(b_ptr + oc, mask=mask, other=0.0)
    m = tl.maximum(tl.maximum(a00, a01), tl.maximum(a10, a11)) + bias
    m = tl.maximum(m, 0.0)
    tl.store(y_ptr + pid * 1176 + offs, m, mask=mask)


@triton.jit
def conv2_relu_pool_kernel(x_ptr, w_ptr, b_ptr, y_ptr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < 400
    oc = offs // 25
    r = offs % 25
    py = r // 5
    px = r % 5
    xb = x_ptr + pid * 1176
    a00 = tl.zeros([BLOCK], tl.float32)
    a01 = tl.zeros([BLOCK], tl.float32)
    a10 = tl.zeros([BLOCK], tl.float32)
    a11 = tl.zeros([BLOCK], tl.float32)
    for ic in tl.static_range(6):
        for ky in tl.static_range(5):
            for kx in tl.static_range(5):
                w = tl.load(w_ptr + oc * 150 + ic * 25 + ky * 5 + kx, mask=mask, other=0.0)
                base = ic * 196 + (2 * py + ky) * 14 + 2 * px + kx
                a00 += w * tl.load(xb + base, mask=mask, other=0.0)
                a01 += w * tl.load(xb + base + 1, mask=mask, other=0.0)
                a10 += w * tl.load(xb + base + 14, mask=mask, other=0.0)
                a11 += w * tl.load(xb + base + 15, mask=mask, other=0.0)
    bias = tl.load(b_ptr + oc, mask=mask, other=0.0)
    m = tl.maximum(tl.maximum(a00, a01), tl.maximum(a10, a11)) + bias
    m = tl.maximum(m, 0.0)
    tl.store(y_ptr + pid * 400 + offs, m, mask=mask)


@triton.jit
def mlp_kernel(x_ptr, w1_ptr, b1_ptr, w2_ptr, b2_ptr, w3_ptr, b3_ptr, y_ptr,
               M, NC, BM: tl.constexpr, BK: tl.constexpr, N3: tl.constexpr):
    pid = tl.program_id(0)
    rows = pid * BM + tl.arange(0, BM)
    rmask = rows < M
    n128 = tl.arange(0, 128)
    acc = tl.zeros([BM, 128], tl.float32)
    for k0 in range(0, 400, BK):
        k = k0 + tl.arange(0, BK)
        km = k < 400
        xt = tl.load(x_ptr + rows[:, None] * 400 + k[None, :],
                     mask=rmask[:, None] & km[None, :], other=0.0)
        wt = tl.load(w1_ptr + n128[None, :] * 400 + k[:, None],
                     mask=km[:, None] & (n128[None, :] < 120), other=0.0)
        acc += tl.dot(xt, wt, input_precision="ieee")
    b1 = tl.load(b1_ptr + n128, mask=n128 < 120, other=0.0)
    h1 = tl.maximum(acc + b1[None, :], 0.0)
    k128 = tl.arange(0, 128)
    w2t = tl.load(w2_ptr + n128[None, :] * 120 + k128[:, None],
                  mask=(k128[:, None] < 120) & (n128[None, :] < 84), other=0.0)
    b2 = tl.load(b2_ptr + n128, mask=n128 < 84, other=0.0)
    h2 = tl.maximum(tl.dot(h1, w2t, input_precision="ieee") + b2[None, :], 0.0)
    n3 = tl.arange(0, N3)
    w3t = tl.load(w3_ptr + n3[None, :] * 84 + k128[:, None],
                  mask=(k128[:, None] < 84) & (n3[None, :] < NC), other=0.0)
    b3 = tl.load(b3_ptr + n3, mask=n3 < NC, other=0.0)
    out = tl.dot(h2, w3t, input_precision="ieee") + b3[None, :]
    tl.store(y_ptr + rows[:, None] * NC + n3[None, :], out,
             mask=rmask[:, None] & (n3[None, :] < NC))


class ModelNew(Model):
    def forward(self, x):
        x = x.contiguous()
        B = x.shape[0]
        dev = x.device
        y1 = torch.empty((B, 6, 14, 14), device=dev, dtype=torch.float32)
        conv1_relu_pool_kernel[(B,)](x, self.conv1.weight, self.conv1.bias, y1,
                                     BLOCK=2048, num_warps=8)
        y2 = torch.empty((B, 400), device=dev, dtype=torch.float32)
        conv2_relu_pool_kernel[(B,)](y1, self.conv2.weight, self.conv2.bias, y2,
                                     BLOCK=512, num_warps=4)
        NC = self.fc3.out_features
        out = torch.empty((B, NC), device=dev, dtype=torch.float32)
        N3 = max(16, triton.next_power_of_2(NC))
        BM = 64
        mlp_kernel[(triton.cdiv(B, BM),)](y2, self.fc1.weight, self.fc1.bias,
                                          self.fc2.weight, self.fc2.bias,
                                          self.fc3.weight, self.fc3.bias, out,
                                          B, NC, BM=BM, BK=32, N3=N3, num_warps=4)
        return out
