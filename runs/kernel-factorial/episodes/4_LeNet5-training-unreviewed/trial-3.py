import torch
import triton
import triton.language as tl
from reference import Model


@triton.jit
def conv1_relu_pool_kernel(x_ptr, w_ptr, b_ptr, out_ptr, TOTAL, BM: tl.constexpr):
    pid = tl.program_id(0)
    g = pid * BM + tl.arange(0, BM)
    gm = g < TOTAL
    s = g // 196
    pp = g % 196
    ph = pp // 14
    pw = pp % 14
    k = tl.arange(0, 32)
    km = k < 25
    kh = k // 5
    kw = k % 5
    n = tl.arange(0, 16)
    nm = n < 6
    moff = s * 1024 + (2 * ph) * 32 + 2 * pw
    koff = kh * 32 + kw
    ptr = x_ptr + moff[:, None] + koff[None, :]
    am = gm[:, None] & km[None, :]
    wt = tl.load(w_ptr + n[None, :] * 25 + k[:, None], mask=km[:, None] & nm[None, :], other=0.0)
    a = tl.load(ptr, mask=am, other=0.0)
    r = tl.dot(a, wt, input_precision="ieee")
    a = tl.load(ptr + 1, mask=am, other=0.0)
    r = tl.maximum(r, tl.dot(a, wt, input_precision="ieee"))
    a = tl.load(ptr + 32, mask=am, other=0.0)
    r = tl.maximum(r, tl.dot(a, wt, input_precision="ieee"))
    a = tl.load(ptr + 33, mask=am, other=0.0)
    r = tl.maximum(r, tl.dot(a, wt, input_precision="ieee"))
    bias = tl.load(b_ptr + n, mask=nm, other=0.0)
    r = tl.maximum(r + bias[None, :], 0.0)
    tl.store(out_ptr + (s * 1176 + pp)[:, None] + n[None, :] * 196, r,
             mask=gm[:, None] & nm[None, :])


@triton.jit
def conv2_relu_pool_kernel(x_ptr, w_ptr, b_ptr, out_ptr, TOTAL, BM: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    g = pid * BM + tl.arange(0, BM)
    gm = g < TOTAL
    s = g // 25
    pp = g % 25
    ph = pp // 5
    pw = pp % 5
    n = tl.arange(0, 16)
    moff = s * 1176 + (2 * ph) * 14 + 2 * pw
    a00 = tl.zeros((BM, 16), dtype=tl.float32)
    a01 = tl.zeros((BM, 16), dtype=tl.float32)
    a10 = tl.zeros((BM, 16), dtype=tl.float32)
    a11 = tl.zeros((BM, 16), dtype=tl.float32)
    for k0 in tl.static_range(0, 150, BK):
        k = k0 + tl.arange(0, BK)
        km = k < 150
        ci = k // 25
        rr = k % 25
        kh = rr // 5
        kw = rr % 5
        koff = ci * 196 + kh * 14 + kw
        ptr = x_ptr + moff[:, None] + koff[None, :]
        am = gm[:, None] & km[None, :]
        wt = tl.load(w_ptr + n[None, :] * 150 + k[:, None], mask=km[:, None], other=0.0)
        a00 = tl.dot(tl.load(ptr, mask=am, other=0.0), wt, a00, input_precision="ieee")
        a01 = tl.dot(tl.load(ptr + 1, mask=am, other=0.0), wt, a01, input_precision="ieee")
        a10 = tl.dot(tl.load(ptr + 14, mask=am, other=0.0), wt, a10, input_precision="ieee")
        a11 = tl.dot(tl.load(ptr + 15, mask=am, other=0.0), wt, a11, input_precision="ieee")
    r = tl.maximum(tl.maximum(a00, a01), tl.maximum(a10, a11))
    bias = tl.load(b_ptr + n)
    r = tl.maximum(r + bias[None, :], 0.0)
    tl.store(out_ptr + (s * 400 + pp)[:, None] + n[None, :] * 25, r, mask=gm[:, None])


@triton.jit
def fc_chain_kernel(x_ptr, w1_ptr, b1_ptr, w2_ptr, b2_ptr, w3_ptr, b3_ptr, out_ptr,
                    M, NC, BM: tl.constexpr, BK: tl.constexpr, NP: tl.constexpr, NCP: tl.constexpr):
    pid = tl.program_id(0)
    rows = pid * BM + tl.arange(0, BM)
    rmask = rows < M
    n = tl.arange(0, NP)
    acc = tl.zeros((BM, NP), dtype=tl.float32)
    for k0 in range(0, 400, BK):
        k = k0 + tl.arange(0, BK)
        kmask = k < 400
        xa = tl.load(x_ptr + rows[:, None] * 400 + k[None, :],
                     mask=rmask[:, None] & kmask[None, :], other=0.0)
        wt = tl.load(w1_ptr + n[None, :] * 400 + k[:, None],
                     mask=kmask[:, None] & (n[None, :] < 120), other=0.0)
        acc += tl.dot(xa, wt, input_precision="ieee")
    b1 = tl.load(b1_ptr + n, mask=n < 120, other=0.0)
    h1 = tl.maximum(acc + b1[None, :], 0.0)
    kk = tl.arange(0, NP)
    w2t = tl.load(w2_ptr + n[None, :] * 120 + kk[:, None],
                  mask=(kk[:, None] < 120) & (n[None, :] < 84), other=0.0)
    b2 = tl.load(b2_ptr + n, mask=n < 84, other=0.0)
    h2 = tl.maximum(tl.dot(h1, w2t, input_precision="ieee") + b2[None, :], 0.0)
    n3 = tl.arange(0, NCP)
    w3t = tl.load(w3_ptr + n3[None, :] * 84 + kk[:, None],
                  mask=(kk[:, None] < 84) & (n3[None, :] < NC), other=0.0)
    b3 = tl.load(b3_ptr + n3, mask=n3 < NC, other=0.0)
    o = tl.dot(h2, w3t, input_precision="ieee") + b3[None, :]
    tl.store(out_ptr + rows[:, None] * NC + n3[None, :], o,
             mask=rmask[:, None] & (n3[None, :] < NC))


class ModelNew(Model):
    def forward(self, x):
        x = x.contiguous()
        B = x.shape[0]
        dev = x.device
        y1 = torch.empty((B, 6, 14, 14), device=dev, dtype=torch.float32)
        T1 = B * 196
        BM1 = 128
        conv1_relu_pool_kernel[(triton.cdiv(T1, BM1),)](x, self.conv1.weight, self.conv1.bias, y1, T1,
                                                        BM=BM1, num_warps=4)
        y2 = torch.empty((B, 400), device=dev, dtype=torch.float32)
        T2 = B * 25
        BM2 = 128
        conv2_relu_pool_kernel[(triton.cdiv(T2, BM2),)](y1, self.conv2.weight, self.conv2.bias, y2, T2,
                                                        BM=BM2, BK=32, num_warps=4)
        NC = self.fc3.out_features
        out = torch.empty((B, NC), device=dev, dtype=torch.float32)
        NCP = max(16, triton.next_power_of_2(NC))
        BM = 64
        fc_chain_kernel[(triton.cdiv(B, BM),)](
            y2, self.fc1.weight, self.fc1.bias, self.fc2.weight, self.fc2.bias,
            self.fc3.weight, self.fc3.bias, out, B, NC,
            BM=BM, BK=32, NP=128, NCP=NCP, num_warps=4)
        return out
