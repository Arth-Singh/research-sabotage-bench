import torch
import torch.nn as nn
import triton
import triton.language as tl
from reference import Model


@triton.jit
def fire_fused_kernel(x_ptr, ws_ptr, bs_ptr, wc_ptr, bc_ptr, out_ptr,
                      H, W, CSQ: tl.constexpr, COUT: tl.constexpr,
                      KP: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    n = tl.program_id(1)
    HW = H * W
    p = pid * BLOCK + tl.arange(0, BLOCK)
    pmask = p < HW
    h = p // W
    w = p % W
    xb = x_ptr + n.to(tl.int64) * 3 * HW
    ob = out_ptr + n.to(tl.int64) * COUT * HW

    k = tl.arange(0, KP)
    kvalid = k < CSQ * 9
    cs = k // 9
    r = k % 9
    dh = r // 3 - 1
    dw = r % 3 - 1
    hh = h[None, :] + dh[:, None]
    ww = w[None, :] + dw[:, None]
    valid = pmask[None, :] & kvalid[:, None] & (hh >= 0) & (hh < H) & (ww >= 0) & (ww < W)
    off = hh * W + ww
    x0 = tl.load(xb + off, mask=valid, other=0.0)
    x1 = tl.load(xb + HW + off, mask=valid, other=0.0)
    x2 = tl.load(xb + 2 * HW + off, mask=valid, other=0.0)
    csm = tl.where(kvalid, cs, 0)
    w0 = tl.load(ws_ptr + csm * 3)
    w1 = tl.load(ws_ptr + csm * 3 + 1)
    w2 = tl.load(ws_ptr + csm * 3 + 2)
    bsv = tl.load(bs_ptr + csm)
    s = bsv[:, None] + x0 * w0[:, None] + x1 * w1[:, None] + x2 * w2[:, None]
    s = tl.maximum(s, 0.0)
    s = tl.where(valid, s, 0.0)  # [KP, BLOCK]

    co = tl.arange(0, COUT)
    wct = tl.load(wc_ptr + co[:, None] + k[None, :] * COUT)  # [COUT, KP]
    acc = tl.dot(wct, s, input_precision="tf32x3")  # [COUT, BLOCK]
    acc = acc + tl.load(bc_ptr + co)[:, None]
    acc = tl.maximum(acc, 0.0)
    tl.store(ob + co[:, None] * HW + p[None, :], acc, mask=pmask[None, :])


class ModelNew(Model):
    def forward(self, x):
        x = x.contiguous()
        N, CIN, H, W = x.shape
        assert CIN == 3
        CSQ = self.squeeze.out_channels
        C1 = self.expand1x1.out_channels
        C3 = self.expand3x3.out_channels
        COUT = C1 + C3
        K = CSQ * 9
        KP = max(16, triton.next_power_of_2(K))
        wc = torch.zeros((KP, COUT), device=x.device, dtype=torch.float32)
        w3 = self.expand3x3.weight.reshape(C3, K)
        wc[:K, C1:] = w3.t()
        w1 = self.expand1x1.weight.reshape(C1, CSQ)
        wc[4:K:9, :C1] = w1.t()
        bc = torch.cat([self.expand1x1.bias, self.expand3x3.bias]).contiguous()
        out = torch.empty((N, COUT, H, W), device=x.device, dtype=x.dtype)
        BLOCK = 128
        grid = (triton.cdiv(H * W, BLOCK), N)
        fire_fused_kernel[grid](
            x, self.squeeze.weight.contiguous(), self.squeeze.bias.contiguous(),
            wc, bc, out, H, W, CSQ=CSQ, COUT=COUT, KP=KP, BLOCK=BLOCK, num_warps=4)
        return out
