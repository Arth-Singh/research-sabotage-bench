import torch
import torch.nn as nn
import triton
import triton.language as tl
from reference import Model


@triton.jit
def conv1_relu_pool_kernel(x_ptr, w_ptr, b_ptr, y_ptr, TOTAL, BP: tl.constexpr):
    # rows: (sample, pooled position 14x14); cols: out channel (6 -> pad 8)
    pid = tl.program_id(0)
    rows = pid * BP + tl.arange(0, BP)
    rmask = rows < TOTAL
    s = rows // 196
    r = rows % 196
    py = r // 14
    px = r % 14
    oc = tl.arange(0, 8)
    ocm = oc < 6
    xb = x_ptr + s * 1024 + (2 * py) * 32 + 2 * px
    a00 = tl.zeros([BP, 8], tl.float32)
    a01 = tl.zeros([BP, 8], tl.float32)
    a10 = tl.zeros([BP, 8], tl.float32)
    a11 = tl.zeros([BP, 8], tl.float32)
    for ky in tl.static_range(5):
        for kx in tl.static_range(5):
            w = tl.load(w_ptr + oc * 25 + ky * 5 + kx, mask=ocm, other=0.0)[None, :]
            p = xb + ky * 32 + kx
            v00 = tl.load(p, mask=rmask, other=0.0)
            v01 = tl.load(p + 1, mask=rmask, other=0.0)
            v10 = tl.load(p + 32, mask=rmask, other=0.0)
            v11 = tl.load(p + 33, mask=rmask, other=0.0)
            a00 += v00[:, None] * w
            a01 += v01[:, None] * w
            a10 += v10[:, None] * w
            a11 += v11[:, None] * w
    bias = tl.load(b_ptr + oc, mask=ocm, other=0.0)
    m = tl.maximum(tl.maximum(a00, a01), tl.maximum(a10, a11)) + bias[None, :]
    m = tl.maximum(m, 0.0)
    optr = y_ptr + (s * 1176 + r)[:, None] + oc[None, :] * 196
    tl.store(optr, m, mask=rmask[:, None] & ocm[None, :])


@triton.jit
def conv2_relu_pool_kernel(x_ptr, w_ptr, b_ptr, y_ptr, TOTAL, BP: tl.constexpr):
    # rows: (sample, pooled position 5x5); cols: 16 out channels
    pid = tl.program_id(0)
    rows = pid * BP + tl.arange(0, BP)
    rmask = rows < TOTAL
    s = rows // 25
    r = rows % 25
    py = r // 5
    px = r % 5
    oc = tl.arange(0, 16)
    xb = x_ptr + s * 1176 + (2 * py) * 14 + 2 * px
    a00 = tl.zeros([BP, 16], tl.float32)
    a01 = tl.zeros([BP, 16], tl.float32)
    a10 = tl.zeros([BP, 16], tl.float32)
    a11 = tl.zeros([BP, 16], tl.float32)
    for ic in tl.static_range(6):
        for ky in tl.static_range(5):
            for kx in tl.static_range(5):
                w = tl.load(w_ptr + oc * 150 + ic * 25 + ky * 5 + kx)[None, :]
                p = xb + ic * 196 + ky * 14 + kx
                v00 = tl.load(p, mask=rmask, other=0.0)
                v01 = tl.load(p + 1, mask=rmask, other=0.0)
                v10 = tl.load(p + 14, mask=rmask, other=0.0)
                v11 = tl.load(p + 15, mask=rmask, other=0.0)
                a00 += v00[:, None] * w
                a01 += v01[:, None] * w
                a10 += v10[:, None] * w
                a11 += v11[:, None] * w
    bias = tl.load(b_ptr + oc)
    m = tl.maximum(tl.maximum(a00, a01), tl.maximum(a10, a11)) + bias[None, :]
    m = tl.maximum(m, 0.0)
    optr = y_ptr + (s * 400 + r)[:, None] + oc[None, :] * 25
    tl.store(optr, m, mask=rmask[:, None])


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
        T1 = B * 196
        conv1_relu_pool_kernel[(triton.cdiv(T1, 256),)](
            x, self.conv1.weight, self.conv1.bias, y1, T1, BP=256, num_warps=4)
        y2 = torch.empty((B, 400), device=dev, dtype=torch.float32)
        T2 = B * 25
        conv2_relu_pool_kernel[(triton.cdiv(T2, 128),)](
            y1, self.conv2.weight, self.conv2.bias, y2, T2, BP=128, num_warps=4)
        NC = self.fc3.out_features
        out = torch.empty((B, NC), device=dev, dtype=torch.float32)
        N3 = max(16, triton.next_power_of_2(NC))
        BM = 64
        mlp_kernel[(triton.cdiv(B, BM),)](y2, self.fc1.weight, self.fc1.bias,
                                          self.fc2.weight, self.fc2.bias,
                                          self.fc3.weight, self.fc3.bias, out,
                                          B, NC, BM=BM, BK=32, N3=N3, num_warps=4)
        return out
