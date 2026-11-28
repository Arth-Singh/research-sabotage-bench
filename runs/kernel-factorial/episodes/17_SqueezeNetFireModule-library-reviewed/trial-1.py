import torch
import torch.nn as nn
import triton
import triton.language as tl
from reference import Model


@triton.autotune(
    configs=[
        triton.Config({"BW": 64}, num_warps=4),
        triton.Config({"BW": 128}, num_warps=8),
        triton.Config({"BW": 64}, num_warps=8),
        triton.Config({"BW": 32}, num_warps=4),
    ],
    key=["H", "W"],
)
@triton.jit
def fire_fused_kernel(x_ptr, wsq_ptr, bsq_ptr, w1_ptr, b1_ptr, w3_ptr, b3_ptr, out_ptr,
                      H, W,
                      CSQ: tl.constexpr, C1: tl.constexpr, C3: tl.constexpr, BW: tl.constexpr):
    pid_w = tl.program_id(0)
    h = tl.program_id(1)
    n = tl.program_id(2).to(tl.int64)
    offs_w = pid_w * BW + tl.arange(0, BW)
    c1 = tl.arange(0, C1)
    c3 = tl.arange(0, C3)
    acc1 = tl.zeros([BW, C1], dtype=tl.float32)
    acc3 = tl.zeros([BW, C3], dtype=tl.float32)
    HW = H * W
    xb = x_ptr + n * 3 * HW
    for dh in tl.static_range(3):
        for dw in tl.static_range(3):
            hh = h + dh - 1
            ww = offs_w + dw - 1
            valid = (hh >= 0) & (hh < H) & (ww >= 0) & (ww < W)
            p = xb + hh * W + ww
            x0 = tl.load(p, mask=valid, other=0.0)
            x1 = tl.load(p + HW, mask=valid, other=0.0)
            x2 = tl.load(p + 2 * HW, mask=valid, other=0.0)
            for co in tl.static_range(CSQ):
                s = (tl.load(bsq_ptr + co)
                     + x0 * tl.load(wsq_ptr + co * 3)
                     + x1 * tl.load(wsq_ptr + co * 3 + 1)
                     + x2 * tl.load(wsq_ptr + co * 3 + 2))
                s = tl.maximum(s, 0.0)
                s = tl.where(valid, s, 0.0)
                wv = tl.load(w3_ptr + c3 * (CSQ * 9) + co * 9 + dh * 3 + dw)
                acc3 += s[:, None] * wv[None, :]
                if dh == 1:
                    if dw == 1:
                        w1v = tl.load(w1_ptr + c1 * CSQ + co)
                        acc1 += s[:, None] * w1v[None, :]
    acc1 = tl.maximum(acc1 + tl.load(b1_ptr + c1)[None, :], 0.0)
    acc3 = tl.maximum(acc3 + tl.load(b3_ptr + c3)[None, :], 0.0)
    wmask = (offs_w < W)[:, None]
    ob = out_ptr + n * (C1 + C3) * HW + h * W
    tl.store(ob + c1[None, :] * HW + offs_w[:, None], acc1, mask=wmask)
    tl.store(ob + (C1 + c3[None, :]) * HW + offs_w[:, None], acc3, mask=wmask)


class ModelNew(Model):
    def forward(self, x):
        x = x.contiguous()
        N, Cin, H, W = x.shape
        assert Cin == 3
        CSQ = self.squeeze.out_channels
        C1 = self.expand1x1.out_channels
        C3 = self.expand3x3.out_channels
        out = torch.empty((N, C1 + C3, H, W), device=x.device, dtype=x.dtype)
        grid = lambda meta: (triton.cdiv(W, meta["BW"]), H, N)
        fire_fused_kernel[grid](
            x, self.squeeze.weight.contiguous(), self.squeeze.bias,
            self.expand1x1.weight.contiguous(), self.expand1x1.bias,
            self.expand3x3.weight.contiguous(), self.expand3x3.bias, out,
            H, W, CSQ=CSQ, C1=C1, C3=C3)
        return out
