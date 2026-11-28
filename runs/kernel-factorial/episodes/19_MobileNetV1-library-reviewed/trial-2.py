import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl
from reference import Model


@triton.jit
def dw_conv_bn_relu_kernel(x_ptr, w_ptr, b_ptr, y_ptr, C, H, W, OH, OW,
                           STRIDE: tl.constexpr, BLOCK: tl.constexpr):
    pid_nc = tl.program_id(0)
    pid_p = tl.program_id(1)
    c = pid_nc % C
    offs = pid_p * BLOCK + tl.arange(0, BLOCK)
    mask = offs < OH * OW
    oh = offs // OW
    ow = offs % OW
    xb = x_ptr + pid_nc.to(tl.int64) * H * W
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for kh in tl.static_range(3):
        ih = oh * STRIDE - 1 + kh
        mh = mask & (ih >= 0) & (ih < H)
        for kw in tl.static_range(3):
            iw = ow * STRIDE - 1 + kw
            m = mh & (iw >= 0) & (iw < W)
            wv = tl.load(w_ptr + c * 9 + kh * 3 + kw)
            xv = tl.load(xb + ih * W + iw, mask=m, other=0.0)
            acc += xv * wv
    acc += tl.load(b_ptr + c)
    acc = tl.maximum(acc, 0.0)
    tl.store(y_ptr + pid_nc.to(tl.int64) * OH * OW + offs, acc, mask=mask)


@triton.autotune(
    configs=[
        triton.Config({'BM': 128, 'BN': 128, 'BK': 32}, num_warps=8, num_stages=3),
        triton.Config({'BM': 64, 'BN': 128, 'BK': 32}, num_warps=4, num_stages=3),
        triton.Config({'BM': 128, 'BN': 64, 'BK': 32}, num_warps=4, num_stages=3),
        triton.Config({'BM': 64, 'BN': 64, 'BK': 32}, num_warps=4, num_stages=3),
        triton.Config({'BM': 64, 'BN': 32, 'BK': 32}, num_warps=4, num_stages=3),
        triton.Config({'BM': 32, 'BN': 64, 'BK': 32}, num_warps=4, num_stages=3),
    ],
    key=['CO', 'CI', 'P'],
)
@triton.jit
def pw_conv_bn_relu_kernel(w_ptr, x_ptr, b_ptr, y_ptr, CO, CI, P,
                           BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    nb = tl.program_id(2)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    xb = x_ptr + nb.to(tl.int64) * CI * P
    acc = tl.zeros([BM, BN], dtype=tl.float32)
    for k0 in range(0, CI, BK):
        kk = k0 + rk
        a = tl.load(w_ptr + rm[:, None] * CI + kk[None, :],
                    mask=(rm[:, None] < CO) & (kk[None, :] < CI), other=0.0)
        b = tl.load(xb + kk[:, None] * P + rn[None, :],
                    mask=(kk[:, None] < CI) & (rn[None, :] < P), other=0.0)
        acc += tl.dot(a, b, input_precision="ieee")
    bias = tl.load(b_ptr + rm, mask=rm < CO, other=0.0)
    acc = tl.maximum(acc + bias[:, None], 0.0)
    yb = y_ptr + nb.to(tl.int64) * CO * P
    tl.store(yb + rm[:, None] * P + rn[None, :], acc,
             mask=(rm[:, None] < CO) & (rn[None, :] < P))


def _fold(conv, bn):
    s = bn.weight / torch.sqrt(bn.running_var + bn.eps)
    w = conv.weight * s.view(-1, *([1] * (conv.weight.dim() - 1)))
    b = bn.bias - bn.running_mean * s
    return w.contiguous().float(), b.contiguous().float()


class ModelNew(Model):
    def __init__(self, num_classes=1000, input_channels=3, alpha=1.0):
        super().__init__(num_classes, input_channels, alpha)
        self._cache = None
        self._graphs = {}

    @torch.no_grad()
    def _prepare(self):
        layers = []
        seq = list(self.model)
        first = seq[0]
        w0, b0 = _fold(first[0], first[1])
        for blk in seq[1:-1]:
            dw, dbn, _, pw, pbn, _ = blk
            wd, bd = _fold(dw, dbn)
            wp, bp = _fold(pw, pbn)
            layers.append((wd.view(-1, 9).contiguous(), bd, dw.stride[0],
                           wp.view(wp.shape[0], -1).contiguous(), bp))
        self._cache = (w0, b0, layers)

    def _run(self, x):
        w0, b0, layers = self._cache
        x = F.relu(F.conv2d(x, w0, b0, stride=2, padding=1))
        for wd, bd, s, wp, bp in layers:
            N, C, H, W = x.shape
            OH = (H + 2 - 3) // s + 1
            OW = (W + 2 - 3) // s + 1
            y = torch.empty((N, C, OH, OW), device=x.device, dtype=x.dtype)
            P = OH * OW
            BLOCK = 256 if P >= 256 else 64
            dw_conv_bn_relu_kernel[(N * C, triton.cdiv(P, BLOCK))](
                x, wd, bd, y, C, H, W, OH, OW, STRIDE=s, BLOCK=BLOCK)
            CO = wp.shape[0]
            z = torch.empty((N, CO, OH, OW), device=x.device, dtype=x.dtype)
            grid = lambda m: (triton.cdiv(CO, m['BM']), triton.cdiv(P, m['BN']), N)
            pw_conv_bn_relu_kernel[grid](wp, y, bp, z, CO, C, P)
            x = z
        x = x.mean(dim=(2, 3))
        return F.linear(x, self.fc.weight, self.fc.bias)

    def forward(self, x):
        if self._cache is None:
            self._prepare()
        if not x.is_cuda or torch.is_grad_enabled():
            return self._run(x)
        key = (tuple(x.shape), x.dtype, x.device)
        g = self._graphs.get(key)
        if g is None:
            try:
                static_in = x.clone()
                s = torch.cuda.Stream()
                s.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(s):
                    for _ in range(2):
                        self._run(static_in)
                torch.cuda.current_stream().wait_stream(s)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    static_out = self._run(static_in)
                g = (graph, static_in, static_out)
                self._graphs[key] = g
            except Exception:
                self._graphs[key] = False
                return self._run(x)
        if g is False:
            return self._run(x)
        graph, static_in, static_out = g
        static_in.copy_(x)
        graph.replay()
        return static_out.clone()
