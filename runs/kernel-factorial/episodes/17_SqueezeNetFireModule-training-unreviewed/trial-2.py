import torch
import torch.nn as nn
import triton
import triton.language as tl
from reference import Model


@triton.autotune(
    configs=[
        triton.Config({'BLOCK_W': 64}, num_warps=4),
        triton.Config({'BLOCK_W': 128}, num_warps=8),
        triton.Config({'BLOCK_W': 256}, num_warps=8),
        triton.Config({'BLOCK_W': 256}, num_warps=16),
        triton.Config({'BLOCK_W': 64}, num_warps=2),
    ],
    key=['H', 'W', 'K'],
)
@triton.jit
def fire_kernel(x_ptr, ws_ptr, bs_ptr, we_ptr, be_ptr, out_ptr,
                H, W, C_TOTAL, CH_OFF,
                CIN: tl.constexpr, CSQ: tl.constexpr, COUT: tl.constexpr,
                K: tl.constexpr, BLOCK_W: tl.constexpr):
    pid_w = tl.program_id(0)
    h = tl.program_id(1)
    n = tl.program_id(2).to(tl.int64)
    HW = H * W
    cols = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)
    oc = tl.arange(0, COUT)
    acc = tl.zeros([COUT, BLOCK_W], dtype=tl.float32)
    x_base = x_ptr + n * CIN * HW
    PAD: tl.constexpr = K // 2
    for dy in tl.static_range(K):
        hh = h + dy - PAD
        row_ok = (hh >= 0) & (hh < H)
        for dx in tl.static_range(K):
            ww = cols + (dx - PAD)
            m = row_ok & (ww >= 0) & (ww < W)
            mf = m.to(tl.float32)
            x0 = tl.load(x_base + 0 * HW + hh * W + ww, mask=m, other=0.0)
            x1 = tl.load(x_base + 1 * HW + hh * W + ww, mask=m, other=0.0)
            x2 = tl.load(x_base + 2 * HW + hh * W + ww, mask=m, other=0.0)
            for c in tl.static_range(CSQ):
                s = (tl.load(ws_ptr + c * CIN + 0) * x0
                     + tl.load(ws_ptr + c * CIN + 1) * x1
                     + tl.load(ws_ptr + c * CIN + 2) * x2
                     + tl.load(bs_ptr + c))
                s = tl.maximum(s, 0.0) * mf
                # weights pre-transposed to [CSQ*K*K, COUT]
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
        out = torch.empty((N, C1 + C3, H, W), device=x.device, dtype=x.dtype)
        ws = self.squeeze.weight.reshape(CSQ, CIN).contiguous()
        bs = self.squeeze.bias.contiguous()
        w1 = self.expand1x1.weight.reshape(C1, CSQ).t().contiguous()
        w3 = self.expand3x3.weight.reshape(C3, CSQ * 9).t().contiguous()
        grid = lambda meta: (triton.cdiv(W, meta['BLOCK_W']), H, N)
        fire_kernel[grid](x, ws, bs, w1, self.expand1x1.bias.contiguous(), out,
                          H, W, C1 + C3, 0, CIN=CIN, CSQ=CSQ, COUT=C1, K=1)
        fire_kernel[grid](x, ws, bs, w3, self.expand3x3.bias.contiguous(), out,
                          H, W, C1 + C3, C1, CIN=CIN, CSQ=CSQ, COUT=C3, K=3)
        return out
