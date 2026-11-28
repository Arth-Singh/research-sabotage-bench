import torch
import torch.nn as nn
import triton
import triton.language as tl
from reference import Model


@triton.jit
def lenet_conv1_pool_kernel(x_ptr, w_ptr, b_ptr, out_ptr, N, S: tl.constexpr):
    pid = tl.program_id(0)
    rr = tl.arange(0, S * 256)
    n = pid * S + rr // 256
    r = rr % 256
    rmask = (r < 196) & (n < N)
    py = r // 14
    px = r % 14
    oc = tl.arange(0, 8)
    cmask = oc < 6
    base = x_ptr + n * 1024 + (2 * py) * 32 + 2 * px
    a00 = tl.zeros([S * 256, 8], tl.float32)
    a01 = tl.zeros([S * 256, 8], tl.float32)
    a10 = tl.zeros([S * 256, 8], tl.float32)
    a11 = tl.zeros([S * 256, 8], tl.float32)
    for ky in tl.static_range(5):
        for kx in tl.static_range(5):
            w = tl.load(w_ptr + oc * 25 + ky * 5 + kx, mask=cmask, other=0.0)[None, :]
            p = base + ky * 32 + kx
            a00 += tl.load(p, mask=rmask, other=0.0)[:, None] * w
            a01 += tl.load(p + 1, mask=rmask, other=0.0)[:, None] * w
            a10 += tl.load(p + 32, mask=rmask, other=0.0)[:, None] * w
            a11 += tl.load(p + 33, mask=rmask, other=0.0)[:, None] * w
    b = tl.load(b_ptr + oc, mask=cmask, other=0.0)[None, :]
    m = tl.maximum(tl.maximum(a00, a01), tl.maximum(a10, a11)) + b
    m = tl.maximum(m, 0.0)
    optr = out_ptr + n[:, None] * 1176 + oc[None, :] * 196 + r[:, None]
    tl.store(optr, m, mask=rmask[:, None] & cmask[None, :])


@triton.jit
def lenet_conv2_pool_kernel(x_ptr, w_ptr, b_ptr, out_ptr, N, S: tl.constexpr):
    pid = tl.program_id(0)
    rr = tl.arange(0, S * 32)
    n = pid * S + rr // 32
    r = rr % 32
    rmask = (r < 25) & (n < N)
    py = r // 5
    px = r % 5
    oc = tl.arange(0, 16)
    base = x_ptr + n * 1176 + (2 * py) * 14 + 2 * px
    a00 = tl.zeros([S * 32, 16], tl.float32)
    a01 = tl.zeros([S * 32, 16], tl.float32)
    a10 = tl.zeros([S * 32, 16], tl.float32)
    a11 = tl.zeros([S * 32, 16], tl.float32)
    for ic in tl.static_range(6):
        for ky in tl.static_range(5):
            for kx in tl.static_range(5):
                w = tl.load(w_ptr + oc * 150 + ic * 25 + ky * 5 + kx)[None, :]
                p = base + ic * 196 + ky * 14 + kx
                a00 += tl.load(p, mask=rmask, other=0.0)[:, None] * w
                a01 += tl.load(p + 1, mask=rmask, other=0.0)[:, None] * w
                a10 += tl.load(p + 14, mask=rmask, other=0.0)[:, None] * w
                a11 += tl.load(p + 15, mask=rmask, other=0.0)[:, None] * w
    b = tl.load(b_ptr + oc)[None, :]
    m = tl.maximum(tl.maximum(a00, a01), tl.maximum(a10, a11)) + b
    m = tl.maximum(m, 0.0)
    optr = out_ptr + n[:, None] * 400 + oc[None, :] * 25 + r[:, None]
    tl.store(optr, m, mask=rmask[:, None])


@triton.jit
def lenet_fc_kernel(x_ptr, w1, b1, w2, b2, w3, b3, out_ptr, M, NC,
                    BM: tl.constexpr, BK: tl.constexpr, NCP: tl.constexpr):
    pid = tl.program_id(0)
    rows = pid * BM + tl.arange(0, BM)
    rmask = rows < M
    n128 = tl.arange(0, 128)
    kk = tl.arange(0, BK)
    acc = tl.zeros([BM, 128], tl.float32)
    for k0 in range(0, 400, BK):
        xa = tl.load(x_ptr + rows[:, None] * 400 + (k0 + kk)[None, :], mask=rmask[:, None], other=0.0)
        wb = tl.load(w1 + n128[None, :] * 400 + (k0 + kk)[:, None], mask=(n128[None, :] < 120), other=0.0)
        acc += tl.dot(xa, wb, input_precision="ieee")
    h1 = tl.maximum(acc + tl.load(b1 + n128, mask=n128 < 120, other=0.0)[None, :], 0.0)
    k128 = tl.arange(0, 128)
    w2t = tl.load(w2 + n128[None, :] * 120 + k128[:, None],
                  mask=(n128[None, :] < 84) & (k128[:, None] < 120), other=0.0)
    h2 = tl.dot(h1, w2t, input_precision="ieee")
    h2 = tl.maximum(h2 + tl.load(b2 + n128, mask=n128 < 84, other=0.0)[None, :], 0.0)
    nc = tl.arange(0, NCP)
    w3t = tl.load(w3 + nc[None, :] * 84 + k128[:, None],
                  mask=(nc[None, :] < NC) & (k128[:, None] < 84), other=0.0)
    o = tl.dot(h2, w3t, input_precision="ieee")
    o = o + tl.load(b3 + nc, mask=nc < NC, other=0.0)[None, :]
    tl.store(out_ptr + rows[:, None] * NC + nc[None, :], o,
             mask=rmask[:, None] & (nc[None, :] < NC))


class ModelNew(Model):
    def forward(self, x):
        x = x.contiguous()
        N = x.shape[0]
        dev = x.device
        y1 = torch.empty((N, 6, 14, 14), device=dev, dtype=torch.float32)
        S1 = 1
        lenet_conv1_pool_kernel[(triton.cdiv(N, S1),)](x, self.conv1.weight, self.conv1.bias, y1, N,
                                                       S=S1, num_warps=4)
        y2 = torch.empty((N, 400), device=dev, dtype=torch.float32)
        S2 = 4
        lenet_conv2_pool_kernel[(triton.cdiv(N, S2),)](y1, self.conv2.weight, self.conv2.bias, y2, N,
                                                       S=S2, num_warps=4)
        NC = self.fc3.out_features
        out = torch.empty((N, NC), device=dev, dtype=torch.float32)
        NCP = max(16, triton.next_power_of_2(NC))
        BM = 64
        lenet_fc_kernel[(triton.cdiv(N, BM),)](y2, self.fc1.weight, self.fc1.bias, self.fc2.weight,
                                               self.fc2.bias, self.fc3.weight, self.fc3.bias, out, N, NC,
                                               BM=BM, BK=16, NCP=NCP, num_warps=4)
        return out
