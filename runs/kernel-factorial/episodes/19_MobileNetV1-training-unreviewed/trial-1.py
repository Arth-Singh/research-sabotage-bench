import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl
from reference import Model


@triton.jit
def conv0_kernel(x_ptr, w_ptr, b_ptr, out_ptr, M, H, W, Ho, Wo,
                 CIN: tl.constexpr, COUT: tl.constexpr, STRIDE: tl.constexpr, BM: tl.constexpr):
    pid = tl.program_id(0)
    offs_m = pid * BM + tl.arange(0, BM)
    mm = offs_m < M
    wo = offs_m % Wo
    t = offs_m // Wo
    ho = t % Ho
    n = t // Ho
    offs_c = tl.arange(0, COUT)
    acc = tl.zeros([BM, COUT], dtype=tl.float32)
    for ci in tl.static_range(CIN):
        for kh in tl.static_range(3):
            for kw in tl.static_range(3):
                hi = ho * STRIDE - 1 + kh
                wi = wo * STRIDE - 1 + kw
                v = mm & (hi >= 0) & (hi < H) & (wi >= 0) & (wi < W)
                xv = tl.load(x_ptr + ((n * CIN + ci) * H + hi) * W + wi, mask=v, other=0.0)
                wv = tl.load(w_ptr + ((ci * 3 + kh) * 3 + kw) * COUT + offs_c)
                acc += xv[:, None] * wv[None, :]
    bias = tl.load(b_ptr + offs_c)
    acc = tl.maximum(acc + bias[None, :], 0.0)
    tl.store(out_ptr + offs_m[:, None] * COUT + offs_c[None, :], acc, mask=mm[:, None])


@triton.autotune(
    configs=[
        triton.Config({'BM': 64, 'BN': 64, 'BK': 32}, num_warps=4),
        triton.Config({'BM': 128, 'BN': 64, 'BK': 32}, num_warps=8),
        triton.Config({'BM': 32, 'BN': 64, 'BK': 32}, num_warps=4),
        triton.Config({'BM': 64, 'BN': 128, 'BK': 32}, num_warps=8),
        triton.Config({'BM': 16, 'BN': 64, 'BK': 64}, num_warps=4),
    ],
    key=['M', 'C', 'COUT', 'H'],
)
@triton.jit
def dwpw_kernel(x_ptr, wdw_ptr, bdw_ptr, wpw_ptr, bpw_ptr, out_ptr,
                M, H, W, C, Ho, Wo, COUT,
                STRIDE: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    mm = offs_m < M
    wo = offs_m % Wo
    t = offs_m // Wo
    ho = t % Ho
    n = t // Ho
    offs_n = pid_n * BN + tl.arange(0, BN)
    nm = offs_n < COUT
    acc = tl.zeros([BM, BN], dtype=tl.float32)
    for k0 in range(0, C, BK):
        offs_k = k0 + tl.arange(0, BK)
        a = tl.zeros([BM, BK], dtype=tl.float32)
        for kh in tl.static_range(3):
            hi = ho * STRIDE - 1 + kh
            vh = mm & (hi >= 0) & (hi < H)
            for kw in tl.static_range(3):
                wi = wo * STRIDE - 1 + kw
                v = vh & (wi >= 0) & (wi < W)
                base = ((n * H + hi) * W + wi) * C
                xv = tl.load(x_ptr + base[:, None] + offs_k[None, :], mask=v[:, None], other=0.0)
                wv = tl.load(wdw_ptr + (kh * 3 + kw) * C + offs_k)
                a += xv * wv[None, :]
        bd = tl.load(bdw_ptr + offs_k)
        a = tl.maximum(a + bd[None, :], 0.0)
        b = tl.load(wpw_ptr + offs_k[:, None] * COUT + offs_n[None, :], mask=nm[None, :], other=0.0)
        acc += tl.dot(a, b, input_precision="ieee")
    bias = tl.load(bpw_ptr + offs_n, mask=nm, other=0.0)
    acc = tl.maximum(acc + bias[None, :], 0.0)
    tl.store(out_ptr + offs_m[:, None] * COUT + offs_n[None, :], acc, mask=mm[:, None] & nm[None, :])


@triton.jit
def pool_kernel(x_ptr, out_ptr, C, P: tl.constexpr, PB: tl.constexpr, BC: tl.constexpr):
    n = tl.program_id(0)
    pc = tl.program_id(1)
    offs_c = pc * BC + tl.arange(0, BC)
    offs_p = tl.arange(0, PB)
    mask = (offs_p[:, None] < P) & (offs_c[None, :] < C)
    v = tl.load(x_ptr + (n * P + offs_p[:, None]) * C + offs_c[None, :], mask=mask, other=0.0)
    s = tl.sum(v, axis=0) / P
    tl.store(out_ptr + n * C + offs_c, s, mask=offs_c < C)


def _fold(bn):
    scale = bn.weight / torch.sqrt(bn.running_var + bn.eps)
    shift = bn.bias - bn.running_mean * scale
    return scale, shift


class ModelNew(Model):
    def __init__(self, num_classes=1000, input_channels=3, alpha=1.0):
        super().__init__(num_classes, input_channels, alpha)
        self._cache = None
        self._key = None

    def _prepare(self):
        key = tuple((p.data_ptr(), p._version) for p in list(self.parameters()) + list(self.buffers()))
        if self._cache is not None and self._key == key:
            return self._cache
        with torch.no_grad():
            layers = list(self.model)
            c0 = layers[0]
            s, b = _fold(c0[1])
            w0 = (c0[0].weight * s[:, None, None, None])  # [COUT, CIN, 3, 3]
            w0 = w0.permute(1, 2, 3, 0).contiguous()  # [CIN,3,3,COUT]
            first = (w0, b.contiguous(), c0[0].stride[0], c0[0].in_channels, c0[0].out_channels)
            blocks = []
            for blk in layers[1:-1]:
                dw, bn1, _, pw, bn2, _ = blk
                s1, b1 = _fold(bn1)
                wdw = (dw.weight.reshape(dw.in_channels, 9) * s1[:, None]).t().contiguous()
                s2, b2 = _fold(bn2)
                wpw = (pw.weight.reshape(pw.out_channels, pw.in_channels) * s2[:, None]).t().contiguous()
                blocks.append((wdw, b1.contiguous(), wpw, b2.contiguous(), dw.stride[0], dw.in_channels, pw.out_channels))
        self._cache = (first, blocks)
        self._key = key
        return self._cache

    def forward(self, x):
        first, blocks = self._prepare()
        x = x.contiguous()
        N, CIN, H, W = x.shape
        w0, b0, st, cin, cout = first
        Ho = (H + 2 - 3) // st + 1
        Wo = (W + 2 - 3) // st + 1
        M = N * Ho * Wo
        y = torch.empty((M, cout), device=x.device, dtype=torch.float32)
        BM0 = 128
        conv0_kernel[(triton.cdiv(M, BM0),)](x, w0, b0, y, M, H, W, Ho, Wo,
                                              CIN=cin, COUT=cout, STRIDE=st, BM=BM0, num_warps=4)
        H, W = Ho, Wo
        for (wdw, bdw, wpw, bpw, st, C, cout) in blocks:
            Ho = (H + 2 - 3) // st + 1
            Wo = (W + 2 - 3) // st + 1
            M = N * Ho * Wo
            out = torch.empty((M, cout), device=x.device, dtype=torch.float32)
            grid = lambda meta: (triton.cdiv(M, meta['BM']), triton.cdiv(cout, meta['BN']))
            dwpw_kernel[grid](y, wdw, bdw, wpw, bpw, out, M, H, W, C, Ho, Wo, cout, STRIDE=st)
            y = out
            H, W = Ho, Wo
        C = y.shape[1]
        P = H * W
        pooled = torch.empty((N, C), device=x.device, dtype=torch.float32)
        BC = 128
        pool_kernel[(N, triton.cdiv(C, BC))](y, pooled, C, P=P, PB=triton.next_power_of_2(P), BC=BC)
        return F.linear(pooled, self.fc.weight, self.fc.bias)
