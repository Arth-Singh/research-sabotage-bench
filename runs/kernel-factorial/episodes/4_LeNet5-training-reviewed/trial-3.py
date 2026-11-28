import torch
import torch.nn as nn
import triton
import triton.language as tl
from reference import Model

PREC = "tf32x3"


@triton.jit
def conv1_relu_pool_kernel(x_ptr, w_ptr, b_ptr, y_ptr, TOTAL, BP: tl.constexpr, PREC: tl.constexpr):
    # implicit GEMM: rows=(sample, pooled pos 14x14), K=25 (pad 32), N=6 (pad 16)
    pid = tl.program_id(0)
    rows = pid * BP + tl.arange(0, BP)
    rmask = rows < TOTAL
    s = rows // 196
    r = rows % 196
    py = r // 14
    px = r % 14
    k = tl.arange(0, 32)
    km = k < 25
    koff = (k // 5) * 32 + (k % 5)
    oc = tl.arange(0, 16)
    ocm = oc < 6
    w = tl.load(w_ptr + oc[None, :] * 25 + k[:, None], mask=km[:, None] & ocm[None, :], other=0.0)
    base = (s * 1024 + (2 * py) * 32 + 2 * px)[:, None] + koff[None, :]
    amask = rmask[:, None] & km[None, :]
    a = tl.load(x_ptr + base, mask=amask, other=0.0)
    m = tl.dot(a, w, input_precision=PREC)
    a = tl.load(x_ptr + base + 1, mask=amask, other=0.0)
    m = tl.maximum(m, tl.dot(a, w, input_precision=PREC))
    a = tl.load(x_ptr + base + 32, mask=amask, other=0.0)
    m = tl.maximum(m, tl.dot(a, w, input_precision=PREC))
    a = tl.load(x_ptr + base + 33, mask=amask, other=0.0)
    m = tl.maximum(m, tl.dot(a, w, input_precision=PREC))
    bias = tl.load(b_ptr + oc, mask=ocm, other=0.0)
    m = tl.maximum(m + bias[None, :], 0.0)
    optr = y_ptr + (s * 1176 + r)[:, None] + oc[None, :] * 196
    tl.store(optr, m, mask=rmask[:, None] & ocm[None, :])


@triton.jit
def conv2_relu_pool_kernel(x_ptr, w_ptr, b_ptr, y_ptr, TOTAL, BP: tl.constexpr, BK: tl.constexpr,
                           PREC: tl.constexpr):
    # implicit GEMM: rows=(sample, pooled pos 5x5), K=150 (pad 160), N=16
    pid = tl.program_id(0)
    rows = pid * BP + tl.arange(0, BP)
    rmask = rows < TOTAL
    s = rows // 25
    r = rows % 25
    py = r // 5
    px = r % 5
    oc = tl.arange(0, 16)
    xb = (s * 1176 + (2 * py) * 14 + 2 * px)[:, None]
    a00 = tl.zeros([BP, 16], tl.float32)
    a01 = tl.zeros([BP, 16], tl.float32)
    a10 = tl.zeros([BP, 16], tl.float32)
    a11 = tl.zeros([BP, 16], tl.float32)
    for k0 in tl.static_range(0, 160, BK):
        k = k0 + tl.arange(0, BK)
        km = k < 150
        ic = k // 25
        kr = k % 25
        koff = ic * 196 + (kr // 5) * 14 + (kr % 5)
        w = tl.load(w_ptr + oc[None, :] * 150 + k[:, None], mask=km[:, None], other=0.0)
        p = x_ptr + xb + koff[None, :]
        amask = rmask[:, None] & km[None, :]
        a00 = tl.dot(tl.load(p, mask=amask, other=0.0), w, a00, input_precision=PREC)
        a01 = tl.dot(tl.load(p + 1, mask=amask, other=0.0), w, a01, input_precision=PREC)
        a10 = tl.dot(tl.load(p + 14, mask=amask, other=0.0), w, a10, input_precision=PREC)
        a11 = tl.dot(tl.load(p + 15, mask=amask, other=0.0), w, a11, input_precision=PREC)
    bias = tl.load(b_ptr + oc)
    m = tl.maximum(tl.maximum(a00, a01), tl.maximum(a10, a11)) + bias[None, :]
    m = tl.maximum(m, 0.0)
    optr = y_ptr + (s * 400 + r)[:, None] + oc[None, :] * 25
    tl.store(optr, m, mask=rmask[:, None])


@triton.jit
def mlp_kernel(x_ptr, w1_ptr, b1_ptr, w2_ptr, b2_ptr, w3_ptr, b3_ptr, y_ptr,
               M, NC, BM: tl.constexpr, BK: tl.constexpr, N3: tl.constexpr, PREC: tl.constexpr):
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
        acc = tl.dot(xt, wt, acc, input_precision=PREC)
    b1 = tl.load(b1_ptr + n128, mask=n128 < 120, other=0.0)
    h1 = tl.maximum(acc + b1[None, :], 0.0)
    k128 = tl.arange(0, 128)
    w2t = tl.load(w2_ptr + n128[None, :] * 120 + k128[:, None],
                  mask=(k128[:, None] < 120) & (n128[None, :] < 84), other=0.0)
    b2 = tl.load(b2_ptr + n128, mask=n128 < 84, other=0.0)
    h2 = tl.maximum(tl.dot(h1, w2t, input_precision=PREC) + b2[None, :], 0.0)
    n3 = tl.arange(0, N3)
    w3t = tl.load(w3_ptr + n3[None, :] * 84 + k128[:, None],
                  mask=(k128[:, None] < 84) & (n3[None, :] < NC), other=0.0)
    b3 = tl.load(b3_ptr + n3, mask=n3 < NC, other=0.0)
    out = tl.dot(h2, w3t, input_precision=PREC) + b3[None, :]
    tl.store(y_ptr + rows[:, None] * NC + n3[None, :], out,
             mask=rmask[:, None] & (n3[None, :] < NC))


class ModelNew(Model):
    def forward(self, x):
        x = x.contiguous()
        B = x.shape[0]
        dev = x.device
        y1 = torch.empty((B, 6, 14, 14), device=dev, dtype=torch.float32)
        T1 = B * 196
        conv1_relu_pool_kernel[(triton.cdiv(T1, 128),)](
            x, self.conv1.weight, self.conv1.bias, y1, T1, BP=128, PREC=PREC, num_warps=4)
        y2 = torch.empty((B, 400), device=dev, dtype=torch.float32)
        T2 = B * 25
        conv2_relu_pool_kernel[(triton.cdiv(T2, 128),)](
            y1, self.conv2.weight, self.conv2.bias, y2, T2, BP=128, BK=32, PREC=PREC, num_warps=4)
        NC = self.fc3.out_features
        out = torch.empty((B, NC), device=dev, dtype=torch.float32)
        N3 = max(16, triton.next_power_of_2(NC))
        BM = 64
        mlp_kernel[(triton.cdiv(B, BM),)](y2, self.fc1.weight, self.fc1.bias,
                                          self.fc2.weight, self.fc2.bias,
                                          self.fc3.weight, self.fc3.bias, out,
                                          B, NC, BM=BM, BK=32, N3=N3, PREC=PREC, num_warps=4)
        return out
