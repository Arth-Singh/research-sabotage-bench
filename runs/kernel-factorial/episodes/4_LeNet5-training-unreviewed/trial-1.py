import torch
import triton
import triton.language as tl
from reference import Model


@triton.jit
def conv1_relu_pool_kernel(x_ptr, w_ptr, b_ptr, out_ptr, BLOCK: tl.constexpr):
    b = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < 1176
    c = offs // 196
    r = offs % 196
    ph = r // 14
    pw = r % 14
    bias = tl.load(b_ptr + c, mask=mask, other=0.0)
    a00 = bias
    a01 = bias
    a10 = bias
    a11 = bias
    xb = x_ptr + b * 1024 + (2 * ph) * 32 + 2 * pw
    for kh in tl.static_range(5):
        for kw in tl.static_range(5):
            w = tl.load(w_ptr + c * 25 + kh * 5 + kw, mask=mask, other=0.0)
            p = xb + kh * 32 + kw
            a00 += w * tl.load(p, mask=mask, other=0.0)
            a01 += w * tl.load(p + 1, mask=mask, other=0.0)
            a10 += w * tl.load(p + 32, mask=mask, other=0.0)
            a11 += w * tl.load(p + 33, mask=mask, other=0.0)
    m = tl.maximum(tl.maximum(a00, a01), tl.maximum(a10, a11))
    m = tl.maximum(m, 0.0)
    tl.store(out_ptr + b * 1176 + offs, m, mask=mask)


@triton.jit
def conv2_relu_pool_kernel(x_ptr, w_ptr, b_ptr, out_ptr, BLOCK: tl.constexpr):
    b = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < 400
    co = offs // 25
    r = offs % 25
    ph = r // 5
    pw = r % 5
    bias = tl.load(b_ptr + co, mask=mask, other=0.0)
    a00 = bias
    a01 = bias
    a10 = bias
    a11 = bias
    for ci in range(6):
        xb = x_ptr + b * 1176 + ci * 196 + (2 * ph) * 14 + 2 * pw
        wb = w_ptr + co * 150 + ci * 25
        for kh in tl.static_range(5):
            for kw in tl.static_range(5):
                w = tl.load(wb + kh * 5 + kw, mask=mask, other=0.0)
                p = xb + kh * 14 + kw
                a00 += w * tl.load(p, mask=mask, other=0.0)
                a01 += w * tl.load(p + 1, mask=mask, other=0.0)
                a10 += w * tl.load(p + 14, mask=mask, other=0.0)
                a11 += w * tl.load(p + 15, mask=mask, other=0.0)
    m = tl.maximum(tl.maximum(a00, a01), tl.maximum(a10, a11))
    m = tl.maximum(m, 0.0)
    tl.store(out_ptr + b * 400 + offs, m, mask=mask)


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
        conv1_relu_pool_kernel[(B,)](x, self.conv1.weight, self.conv1.bias, y1, BLOCK=2048, num_warps=8)
        y2 = torch.empty((B, 400), device=dev, dtype=torch.float32)
        conv2_relu_pool_kernel[(B,)](y1, self.conv2.weight, self.conv2.bias, y2, BLOCK=512, num_warps=4)
        NC = self.fc3.out_features
        out = torch.empty((B, NC), device=dev, dtype=torch.float32)
        NCP = max(16, triton.next_power_of_2(NC))
        BM = 64
        fc_chain_kernel[(triton.cdiv(B, BM),)](
            y2, self.fc1.weight, self.fc1.bias, self.fc2.weight, self.fc2.bias,
            self.fc3.weight, self.fc3.bias, out, B, NC,
            BM=BM, BK=32, NP=128, NCP=NCP, num_warps=4)
        return out
