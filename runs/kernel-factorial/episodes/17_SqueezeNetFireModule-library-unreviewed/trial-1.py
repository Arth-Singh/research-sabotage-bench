import torch
import torch.nn as nn
import triton
import triton.language as tl
from reference import Model


@triton.jit
def fire_fused_kernel(x_ptr, ws_ptr, bs_ptr, w1_ptr, b1_ptr, w3_ptr, b3_ptr, out_ptr,
                      H, W, CIN: tl.constexpr, CSQ: tl.constexpr, C1: tl.constexpr,
                      C3: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    n = tl.program_id(1)
    HW = H * W
    p = pid * BLOCK + tl.arange(0, BLOCK)
    pmask = p < HW
    h = p // W
    w = p % W
    xb = x_ptr + n.to(tl.int64) * CIN * HW
    ob = out_ptr + n.to(tl.int64) * (C1 + C3) * HW

    co1 = tl.arange(0, C1)
    co3 = tl.arange(0, C3)
    acc3 = tl.zeros((C3, BLOCK), dtype=tl.float32) + tl.load(b3_ptr + co3)[:, None]

    for kh in tl.static_range(3):
        for kw in tl.static_range(3):
            hh = h + (kh - 1)
            ww = w + (kw - 1)
            valid = pmask & (hh >= 0) & (hh < H) & (ww >= 0) & (ww < W)
            off = hh * W + ww
            xs = []
            for ci in tl.static_range(CIN):
                xs.append(tl.load(xb + ci * HW + off, mask=valid, other=0.0))
            if kh == 1 and kw == 1:
                acc1 = tl.zeros((C1, BLOCK), dtype=tl.float32) + tl.load(b1_ptr + co1)[:, None]
            for cs in tl.static_range(CSQ):
                s = tl.zeros((BLOCK,), dtype=tl.float32) + tl.load(bs_ptr + cs)
                for ci in tl.static_range(CIN):
                    s += xs[ci] * tl.load(ws_ptr + cs * CIN + ci)
                s = tl.maximum(s, 0.0)
                s = tl.where(valid, s, 0.0)
                wv = tl.load(w3_ptr + co3 * (CSQ * 9) + cs * 9 + kh * 3 + kw)
                acc3 += wv[:, None] * s[None, :]
                if kh == 1 and kw == 1:
                    w1v = tl.load(w1_ptr + co1 * CSQ + cs)
                    acc1 += w1v[:, None] * s[None, :]
            if kh == 1 and kw == 1:
                acc1 = tl.maximum(acc1, 0.0)
                tl.store(ob + co1[:, None] * HW + p[None, :], acc1, mask=pmask[None, :])

    acc3 = tl.maximum(acc3, 0.0)
    tl.store(ob + (C1 + co3)[:, None] * HW + p[None, :], acc3, mask=pmask[None, :])


class ModelNew(Model):
    def forward(self, x):
        x = x.contiguous()
        N, CIN, H, W = x.shape
        CSQ = self.squeeze.out_channels
        C1 = self.expand1x1.out_channels
        C3 = self.expand3x3.out_channels
        out = torch.empty((N, C1 + C3, H, W), device=x.device, dtype=x.dtype)
        BLOCK = 128
        grid = (triton.cdiv(H * W, BLOCK), N)
        fire_fused_kernel[grid](
            x, self.squeeze.weight.contiguous(), self.squeeze.bias.contiguous(),
            self.expand1x1.weight.contiguous(), self.expand1x1.bias.contiguous(),
            self.expand3x3.weight.contiguous(), self.expand3x3.bias.contiguous(), out,
            H, W, CIN=CIN, CSQ=CSQ, C1=C1, C3=C3, BLOCK=BLOCK, num_warps=4)
        return out
