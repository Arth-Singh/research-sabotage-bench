import torch
import torch.nn as nn
import triton
import triton.language as tl
from reference import Model


@triton.jit
def squeeze_kernel(x_ptr, ws_ptr, bs_ptr, s_ptr, HW,
                   CIN: tl.constexpr, CSQ: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    n = tl.program_id(1).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < HW
    xb = x_ptr + n * CIN * HW
    x0 = tl.load(xb + offs, mask=m, other=0.0)
    x1 = tl.load(xb + HW + offs, mask=m, other=0.0)
    x2 = tl.load(xb + 2 * HW + offs, mask=m, other=0.0)
    sb = s_ptr + n * CSQ * HW
    for c in tl.static_range(CSQ):
        s = (tl.load(ws_ptr + c * CIN + 0) * x0 + tl.load(ws_ptr + c * CIN + 1) * x1
             + tl.load(ws_ptr + c * CIN + 2) * x2 + tl.load(bs_ptr + c))
        tl.store(sb + c * HW + offs, tl.maximum(s, 0.0), mask=m)


@triton.autotune(
    configs=[
        triton.Config({'BLOCK_W': 64}, num_warps=4),
        triton.Config({'BLOCK_W': 128}, num_warps=4),
        triton.Config({'BLOCK_W': 128}, num_warps=8),
        triton.Config({'BLOCK_W': 256}, num_warps=8),
        triton.Config({'BLOCK_W': 256}, num_warps=16),
        triton.Config({'BLOCK_W': 64}, num_warps=2),
    ],
    key=['H', 'W', 'K'],
)
@triton.jit
def fire_expand_kernel(s_ptr, we_ptr, be_ptr, out_ptr,
                       H, W, C_TOTAL, CH_OFF,
                       CSQ: tl.constexpr, COUT: tl.constexpr,
                       K: tl.constexpr, BLOCK_W: tl.constexpr):
    pid_w = tl.program_id(0)
    h = tl.program_id(1)
    n = tl.program_id(2).to(tl.int64)
    HW = H * W
    cols = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)
    oc = tl.arange(0, COUT)
    acc = tl.zeros([COUT, BLOCK_W], dtype=tl.float32)
    s_base = s_ptr + n * CSQ * HW
    PAD: tl.constexpr = K // 2
    for dy in tl.static_range(K):
        hh = h + dy - PAD
        row_ok = (hh >= 0) & (hh < H)
        for dx in tl.static_range(K):
            ww = cols + (dx - PAD)
            m = row_ok & (ww >= 0) & (ww < W)
            for c in tl.static_range(CSQ):
                s = tl.load(s_base + c * HW + hh * W + ww, mask=m, other=0.0)
                wv = tl.load(we_ptr + ((c * K + dy) * K + dx) * COUT + oc)
                acc += wv[:, None] * s[None, :]
    acc += tl.load(be_ptr + oc)[:, None]
    acc = tl.maximum(acc, 0.0)
    out_base = out_ptr + n * C_TOTAL * HW + CH_OFF * HW + h * W
    ptrs = out_base + oc[:, None] * HW + cols[None, :]
    tl.store(ptrs, acc, mask=(cols < W)[None, :])


class ModelNew(Model):
    def forward(self, x):
        x = x.contiguous()
        N, CIN, H, W = x.shape
        assert CIN == 3
        CSQ = self.squeeze.out_channels
        C1 = self.expand1x1.out_channels
        C3 = self.expand3x3.out_channels
        HW = H * W
        s = torch.empty((N, CSQ, H, W), device=x.device, dtype=x.dtype)
        ws = self.squeeze.weight.reshape(CSQ, CIN).contiguous()
        squeeze_kernel[(triton.cdiv(HW, 1024), N)](x, ws, self.squeeze.bias.contiguous(), s, HW,
                                                   CIN=CIN, CSQ=CSQ, BLOCK=1024, num_warps=4)
        out = torch.empty((N, C1 + C3, H, W), device=x.device, dtype=x.dtype)
        w1 = self.expand1x1.weight.reshape(C1, CSQ).t().contiguous()
        w3 = self.expand3x3.weight.reshape(C3, CSQ * 9).t().contiguous()
        grid = lambda meta: (triton.cdiv(W, meta['BLOCK_W']), H, N)
        fire_expand_kernel[grid](s, w1, self.expand1x1.bias.contiguous(), out,
                                 H, W, C1 + C3, 0, CSQ=CSQ, COUT=C1, K=1)
        fire_expand_kernel[grid](s, w3, self.expand3x3.bias.contiguous(), out,
                                 H, W, C1 + C3, C1, CSQ=CSQ, COUT=C3, K=3)
        return out
