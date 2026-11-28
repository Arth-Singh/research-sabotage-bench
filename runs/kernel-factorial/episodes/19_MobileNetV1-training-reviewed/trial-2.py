import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl
from reference import Model


@triton.jit
def conv1_bn_relu_kernel(x_ptr, w_ptr, b_ptr, out_ptr, M, H, W, Ho, Wo,
                         CIN: tl.constexpr, COUT: tl.constexpr, BM: tl.constexpr):
    # x: NCHW, w: [CIN*9, COUT] (BN folded), out: NHWC
    pid = tl.program_id(0)
    offs_m = pid * BM + tl.arange(0, BM)
    mmask = offs_m < M
    ow = offs_m % Wo
    t = offs_m // Wo
    oh = t % Ho
    nb = t // Ho
    offs_c = tl.arange(0, COUT)
    acc = tl.zeros((BM, COUT), dtype=tl.float32)
    for ci in tl.static_range(CIN):
        for kh in tl.static_range(3):
            ih = oh * 2 - 1 + kh
            hok = (ih >= 0) & (ih < H)
            for kw in tl.static_range(3):
                iw = ow * 2 - 1 + kw
                ok = mmask & hok & (iw >= 0) & (iw < W)
                xv = tl.load(x_ptr + ((nb * CIN + ci) * H + ih) * W + iw, mask=ok, other=0.0)
                wv = tl.load(w_ptr + ((ci * 3 + kh) * 3 + kw) * COUT + offs_c)
                acc += xv[:, None] * wv[None, :]
    b = tl.load(b_ptr + offs_c)
    acc = tl.maximum(acc + b[None, :], 0.0)
    tl.store(out_ptr + offs_m[:, None] * COUT + offs_c[None, :], acc, mask=mmask[:, None])


@triton.autotune(
    configs=[
        triton.Config({'BM': 64, 'BN': 64, 'BK': 32}, num_warps=4),
        triton.Config({'BM': 128, 'BN': 64, 'BK': 32}, num_warps=4),
        triton.Config({'BM': 64, 'BN': 128, 'BK': 32}, num_warps=4),
        triton.Config({'BM': 128, 'BN': 128, 'BK': 32}, num_warps=8),
        triton.Config({'BM': 32, 'BN': 64, 'BK': 32}, num_warps=4),
        triton.Config({'BM': 32, 'BN': 128, 'BK': 32}, num_warps=4),
        triton.Config({'BM': 64, 'BN': 64, 'BK': 64}, num_warps=4),
        triton.Config({'BM': 128, 'BN': 64, 'BK': 64}, num_warps=8),
        triton.Config({'BM': 64, 'BN': 128, 'BK': 64}, num_warps=8),
        triton.Config({'BM': 32, 'BN': 64, 'BK': 64}, num_warps=4),
    ],
    key=['M', 'C', 'Cout', 'STRIDE'],
)
@triton.jit
def dw_pw_fused_kernel(x_ptr, wdw_ptr, bdw_ptr, wpw_ptr, bpw_ptr, out_ptr,
                       M, H, W, C, Ho, Wo, Cout,
                       STRIDE: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
                       BK: tl.constexpr):
    # NHWC depthwise 3x3 (+BN+ReLU) computed on the fly as the A tile of a
    # pointwise GEMM [M, C] x [C, Cout] (+BN+ReLU).
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    mmask = offs_m < M
    ow = offs_m % Wo
    t = offs_m // Wo
    oh = t % Ho
    nb = t // Ho
    offs_n = pid_n * BN + tl.arange(0, BN)
    nmask = offs_n < Cout
    offs_k = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, C, BK):
        kk = k0 + offs_k
        a = tl.zeros((BM, BK), dtype=tl.float32)
        for kh in tl.static_range(3):
            ih = oh * STRIDE - 1 + kh
            hok = (ih >= 0) & (ih < H)
            for kw in tl.static_range(3):
                iw = ow * STRIDE - 1 + kw
                ok = mmask & hok & (iw >= 0) & (iw < W)
                base = ((nb * H + ih) * W + iw) * C
                xv = tl.load(x_ptr + base[:, None] + kk[None, :], mask=ok[:, None], other=0.0)
                wv = tl.load(wdw_ptr + (kh * 3 + kw) * C + kk)
                a += xv * wv[None, :]
        bd = tl.load(bdw_ptr + kk)
        a = tl.maximum(a + bd[None, :], 0.0)
        b = tl.load(wpw_ptr + kk[:, None] * Cout + offs_n[None, :], mask=nmask[None, :], other=0.0)
        acc = tl.dot(a, b, acc, input_precision="tf32x3")
    bp = tl.load(bpw_ptr + offs_n, mask=nmask, other=0.0)
    acc = tl.maximum(acc + bp[None, :], 0.0)
    tl.store(out_ptr + offs_m[:, None] * Cout + offs_n[None, :], acc,
             mask=mmask[:, None] & nmask[None, :])


def _fold(bn):
    scale = bn.weight / torch.sqrt(bn.running_var + bn.eps)
    bias = bn.bias - bn.running_mean * scale
    return scale, bias


class ModelNew(Model):
    def __init__(self, num_classes=1000, input_channels=3, alpha=1.0):
        super().__init__(num_classes, input_channels, alpha)
        self._cache = None
        self._graphs = {}

    @torch.no_grad()
    def _prepare(self):
        layers = list(self.model.children())
        conv, bn = layers[0][0], layers[0][1]
        s, b = _fold(bn)
        w = conv.weight * s[:, None, None, None]  # [Cout, Cin, 3, 3]
        cin = w.shape[1]
        w1 = w.permute(1, 2, 3, 0).reshape(cin * 9, -1).contiguous().float()
        first = (w1, b.contiguous().float(), cin, w.shape[0])
        blocks = []
        for blk in layers[1:-1]:
            dw, bn1, _, pw, bn2, _ = list(blk.children())
            s1, b1 = _fold(bn1)
            wdw = (dw.weight[:, 0] * s1[:, None, None]).permute(1, 2, 0).reshape(9, -1).contiguous()
            s2, b2 = _fold(bn2)
            wpw = (pw.weight[:, :, 0, 0] * s2[:, None]).t().contiguous()  # [C, Cout]
            blocks.append((wdw, b1.contiguous(), wpw, b2.contiguous(), dw.stride[0],
                           wdw.shape[1], wpw.shape[1]))
        self._cache = (first, blocks)

    def _run(self, x):
        (w1, b1, cin, c0), blocks = self._cache
        N, _, H, W = x.shape
        Ho = (H + 2 - 3) // 2 + 1
        Wo = (W + 2 - 3) // 2 + 1
        M = N * Ho * Wo
        y = torch.empty((N, Ho, Wo, c0), device=x.device, dtype=torch.float32)
        BM = 128
        conv1_bn_relu_kernel[(triton.cdiv(M, BM),)](x, w1, b1, y, M, H, W, Ho, Wo,
                                                    CIN=cin, COUT=c0, BM=BM, num_warps=4)
        H, W = Ho, Wo
        for (wdw, bdw, wpw, bpw, st, C, Cout) in blocks:
            Ho = (H + 2 - 3) // st + 1
            Wo = (W + 2 - 3) // st + 1
            M = N * Ho * Wo
            out = torch.empty((N, Ho, Wo, Cout), device=x.device, dtype=torch.float32)
            grid = lambda meta: (triton.cdiv(Cout, meta['BN']), triton.cdiv(M, meta['BM']))
            dw_pw_fused_kernel[grid](y, wdw, bdw, wpw, bpw, out, M, H, W, C, Ho, Wo, Cout,
                                     STRIDE=st)
            y = out
            H, W = Ho, Wo
        # AvgPool2d(7) on 7x7 map == global mean
        pooled = y.mean(dim=(1, 2))
        return F.linear(pooled, self.fc.weight, self.fc.bias)

    def forward(self, x):
        if self._cache is None:
            self._prepare()
        x = x.contiguous().float()
        if not x.is_cuda:
            return self._run(x)
        key = (tuple(x.shape), x.device)
        g = self._graphs.get(key)
        if g is None:
            out = self._run(x)  # eager run: triggers compile + autotune
            torch.cuda.synchronize()
            try:
                sx = x.clone()
                s = torch.cuda.Stream()
                s.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(s):
                    self._run(sx)
                torch.cuda.current_stream().wait_stream(s)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    sout = self._run(sx)
                self._graphs[key] = (graph, sx, sout)
            except Exception:
                self._graphs[key] = False
            return out
        if g is False:
            return self._run(x)
        graph, sx, sout = g
        sx.copy_(x)
        graph.replay()
        return sout.clone()
