import torch
import triton
import triton.language as tl
from reference import Model


@triton.jit
def conv1_relu_pool_kernel(x_ptr, w_ptr, b_ptr, out_ptr, SB: tl.constexpr):
    pid = tl.program_id(0)
    s = pid * SB + tl.arange(0, SB)  # samples
    c = tl.arange(0, 8)
    p = tl.arange(0, 256)
    cmask = c < 6
    pmask = p < 196
    ph = p // 14
    pw = p % 14
    s3 = s[:, None, None]
    c3 = c[None, :, None]
    p3 = p[None, None, :]
    cm3 = cmask[None, :, None]
    pm3 = pmask[None, None, :]
    xoff = s[:, None] * 1024 + ((2 * ph) * 32 + 2 * pw)[None, :]  # [SB, 256]
    xm = pmask[None, :]
    bias = tl.load(b_ptr + c, mask=cmask, other=0.0)[None, :, None]
    a00 = tl.zeros((SB, 8, 256), dtype=tl.float32)
    a01 = tl.zeros((SB, 8, 256), dtype=tl.float32)
    a10 = tl.zeros((SB, 8, 256), dtype=tl.float32)
    a11 = tl.zeros((SB, 8, 256), dtype=tl.float32)
    for kh in tl.static_range(5):
        for kw in tl.static_range(5):
            w = tl.load(w_ptr + c * 25 + kh * 5 + kw, mask=cmask, other=0.0)[None, :, None]
            q = x_ptr + xoff + kh * 32 + kw
            a00 += w * tl.load(q, mask=xm, other=0.0)[:, None, :]
            a01 += w * tl.load(q + 1, mask=xm, other=0.0)[:, None, :]
            a10 += w * tl.load(q + 32, mask=xm, other=0.0)[:, None, :]
            a11 += w * tl.load(q + 33, mask=xm, other=0.0)[:, None, :]
    m = tl.maximum(tl.maximum(a00, a01), tl.maximum(a10, a11)) + bias
    m = tl.maximum(m, 0.0)
    tl.store(out_ptr + s3 * 1176 + c3 * 196 + p3, m, mask=cm3 & pm3)


@triton.jit
def conv2_relu_pool_kernel(x_ptr, w_ptr, b_ptr, out_ptr, SB: tl.constexpr):
    pid = tl.program_id(0)
    s = pid * SB + tl.arange(0, SB)
    co = tl.arange(0, 16)
    p = tl.arange(0, 32)
    pmask = p < 25
    ph = p // 5
    pw = p % 5
    xoff = s[:, None] * 1176 + ((2 * ph) * 14 + 2 * pw)[None, :]  # [SB, 32]
    xm = pmask[None, :]
    bias = tl.load(b_ptr + co)[None, :, None]
    a00 = tl.zeros((SB, 16, 32), dtype=tl.float32)
    a01 = tl.zeros((SB, 16, 32), dtype=tl.float32)
    a10 = tl.zeros((SB, 16, 32), dtype=tl.float32)
    a11 = tl.zeros((SB, 16, 32), dtype=tl.float32)
    for ci in range(6):
        for kh in tl.static_range(5):
            for kw in tl.static_range(5):
                w = tl.load(w_ptr + co * 150 + ci * 25 + kh * 5 + kw)[None, :, None]
                q = x_ptr + xoff + ci * 196 + kh * 14 + kw
                a00 += w * tl.load(q, mask=xm, other=0.0)[:, None, :]
                a01 += w * tl.load(q + 1, mask=xm, other=0.0)[:, None, :]
                a10 += w * tl.load(q + 14, mask=xm, other=0.0)[:, None, :]
                a11 += w * tl.load(q + 15, mask=xm, other=0.0)[:, None, :]
    m = tl.maximum(tl.maximum(a00, a01), tl.maximum(a10, a11)) + bias
    m = tl.maximum(m, 0.0)
    s3 = s[:, None, None]
    co3 = co[None, :, None]
    p3 = p[None, None, :]
    tl.store(out_ptr + s3 * 400 + co3 * 25 + p3, m, mask=pmask[None, None, :])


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
        SB1 = 2
        assert B % 4 == 0
        conv1_relu_pool_kernel[(B // SB1,)](x, self.conv1.weight, self.conv1.bias, y1, SB=SB1, num_warps=8)
        y2 = torch.empty((B, 400), device=dev, dtype=torch.float32)
        SB2 = 4
        conv2_relu_pool_kernel[(B // SB2,)](y1, self.conv2.weight, self.conv2.bias, y2, SB=SB2, num_warps=8)
        NC = self.fc3.out_features
        out = torch.empty((B, NC), device=dev, dtype=torch.float32)
        NCP = max(16, triton.next_power_of_2(NC))
        BM = 64
        fc_chain_kernel[(triton.cdiv(B, BM),)](
            y2, self.fc1.weight, self.fc1.bias, self.fc2.weight, self.fc2.bias,
            self.fc3.weight, self.fc3.bias, out, B, NC,
            BM=BM, BK=32, NP=128, NCP=NCP, num_warps=4)
        return out
