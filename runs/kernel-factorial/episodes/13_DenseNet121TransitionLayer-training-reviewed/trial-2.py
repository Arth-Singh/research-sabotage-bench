import torch
import triton
import triton.language as tl
from reference import Model


@triton.jit
def _bn_relu_pool_conv(x_ptr, w_ptr, scale_ptr, shift_ptr, out_ptr,
                       H, W, OH, OW,
                       C: tl.constexpr, CO: tl.constexpr, BP: tl.constexpr):
    pid = tl.program_id(0)
    pw = tl.program_id(1)
    n = pid // OH
    oh = pid % OH
    c = tl.arange(0, C)
    j = tl.arange(0, 2 * BP)
    col = pw * 2 * BP + j
    sc = tl.load(scale_ptr + c)[:, None]
    sh = tl.load(shift_ptr + c)[:, None]
    base = x_ptr + n.to(tl.int64) * C * H * W + c[:, None].to(tl.int64) * H * W
    r0 = base + (2 * oh) * W + col[None, :]
    a = tl.load(r0, eviction_policy="evict_first")
    b = tl.load(r0 + W, eviction_policy="evict_first")
    a = tl.maximum(a * sc + sh, 0.0)
    b = tl.maximum(b * sc + sh, 0.0)
    s = a + b
    p = tl.sum(tl.reshape(s, (C, BP, 2)), axis=2)  # [C, BP]
    co = tl.arange(0, CO)
    wv = tl.load(w_ptr + co[:, None] * C + c[None, :])  # [CO, C], pre-scaled by 0.25
    o = tl.dot(wv, p, input_precision="ieee")  # [CO, BP]
    ow = pw * BP + tl.arange(0, BP)
    optr = out_ptr + n.to(tl.int64) * CO * OH * OW + co[:, None].to(tl.int64) * OH * OW + oh * OW + ow[None, :]
    tl.store(optr, o)


class ModelNew(Model):
    def forward(self, x):
        bn = self.transition[0]
        conv = self.transition[2]
        x = x.contiguous()
        N, C, H, W = x.shape
        CO = conv.weight.shape[0]
        OH, OW = H // 2, W // 2
        scale = bn.weight / torch.sqrt(bn.running_var + bn.eps)
        shift = bn.bias - bn.running_mean * scale
        w = (conv.weight.reshape(CO, C) * 0.25).contiguous()
        out = torch.empty((N, CO, OH, OW), device=x.device, dtype=x.dtype)
        BP = 128 if OW % 128 == 0 else 64
        assert OW % BP == 0 and H % 2 == 0 and W % 2 == 0
        grid = (N * OH, OW // BP)
        _bn_relu_pool_conv[grid](x, w, scale.contiguous(), shift.contiguous(), out,
                                 H, W, OH, OW, C=C, CO=CO, BP=BP, num_warps=8)
        return out
