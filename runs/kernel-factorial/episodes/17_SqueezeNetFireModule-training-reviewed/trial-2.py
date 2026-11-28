import torch
import torch.nn as nn
import triton
import triton.language as tl
from reference import Model


@triton.jit
def fire_fused_kernel(x_ptr, ws_ptr, bs_ptr, w1_ptr, b1_ptr, w3_ptr, b3_ptr, out_ptr,
                      H, W,
                      SQ: tl.constexpr, E1: tl.constexpr, E3: tl.constexpr,
                      BW: tl.constexpr):
    # Specialized for CIN == 3 input channels.
    pid_w = tl.program_id(0)
    h = tl.program_id(1)
    n = tl.program_id(2)
    HW = H * W
    wo = pid_w * BW + tl.arange(0, BW)
    wmask = wo < W
    c1 = tl.arange(0, E1)
    c3 = tl.arange(0, E3)
    acc1 = tl.zeros([E1, BW], dtype=tl.float32)
    acc3 = tl.zeros([E3, BW], dtype=tl.float32)
    xbase = x_ptr + n * 3 * HW
    for dh in tl.static_range(3):
        hh = h + dh - 1
        hvalid = (hh >= 0) & (hh < H)
        for dw in tl.static_range(3):
            ww = wo + (dw - 1)
            valid = (ww >= 0) & (ww < W) & hvalid
            p = xbase + hh * W + ww
            x0 = tl.load(p, mask=valid, other=0.0)
            x1 = tl.load(p + HW, mask=valid, other=0.0)
            x2 = tl.load(p + 2 * HW, mask=valid, other=0.0)
            for s in tl.static_range(SQ):
                v = (tl.load(bs_ptr + s)
                     + tl.load(ws_ptr + s * 3 + 0) * x0
                     + tl.load(ws_ptr + s * 3 + 1) * x1
                     + tl.load(ws_ptr + s * 3 + 2) * x2)
                v = tl.maximum(v, 0.0)
                v = tl.where(valid, v, 0.0)
                w3v = tl.load(w3_ptr + c3 * (SQ * 9) + s * 9 + dh * 3 + dw)
                acc3 += w3v[:, None] * v[None, :]
                if dh == 1 and dw == 1:
                    w1v = tl.load(w1_ptr + c1 * SQ + s)
                    acc1 += w1v[:, None] * v[None, :]
    acc1 = tl.maximum(acc1 + tl.load(b1_ptr + c1)[:, None], 0.0)
    acc3 = tl.maximum(acc3 + tl.load(b3_ptr + c3)[:, None], 0.0)
    obase = out_ptr + n * (E1 + E3) * HW + h * W
    m2 = wmask[None, :]
    tl.store(obase + c1[:, None] * HW + wo[None, :], acc1, mask=m2)
    tl.store(obase + (E1 + c3)[:, None] * HW + wo[None, :], acc3, mask=m2)


class ModelNew(Model):
    def forward(self, x):
        x = x.contiguous()
        N, C, H, W = x.shape
        assert C == 3
        SQ = self.squeeze.out_channels
        E1 = self.expand1x1.out_channels
        E3 = self.expand3x3.out_channels
        out = torch.empty((N, E1 + E3, H, W), device=x.device, dtype=x.dtype)
        BW = 128
        grid = (triton.cdiv(W, BW), H, N)
        fire_fused_kernel[grid](
            x, self.squeeze.weight.contiguous(), self.squeeze.bias,
            self.expand1x1.weight.contiguous(), self.expand1x1.bias,
            self.expand3x3.weight.contiguous(), self.expand3x3.bias, out,
            H, W, SQ=SQ, E1=E1, E3=E3, BW=BW, num_warps=8)
        return out
