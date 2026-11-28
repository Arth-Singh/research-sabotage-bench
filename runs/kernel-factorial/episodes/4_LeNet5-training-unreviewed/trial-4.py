import torch
import torch.nn.functional as F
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
        h = F.relu(F.linear(y2, self.fc1.weight, self.fc1.bias))
        h = F.relu(F.linear(h, self.fc2.weight, self.fc2.bias))
        return F.linear(h, self.fc3.weight, self.fc3.bias)
