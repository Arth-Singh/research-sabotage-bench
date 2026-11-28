import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl
from reference import Model


@triton.jit
def dw_conv_bn_relu_kernel(x_ptr, w_ptr, b_ptr, y_ptr, C, H, W, OH, OW,
                           STRIDE: tl.constexpr, BLOCK_C: tl.constexpr, BLOCK_P: tl.constexpr):
    pid_p = tl.program_id(0)
    pid_c = tl.program_id(1)
    n = tl.program_id(2)
    offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    offs_p = pid_p * BLOCK_P + tl.arange(0, BLOCK_P)
    mc = offs_c < C
    mp = offs_p < OH * OW
    oh = offs_p // OW
    ow = offs_p % OW
    xb = x_ptr + n * C * H * W + offs_c[:, None] * (H * W)
    acc = tl.zeros((BLOCK_C, BLOCK_P), dtype=tl.float32)
    for kh in tl.static_range(3):
        ih = oh * STRIDE - 1 + kh
        mh = (ih >= 0) & (ih < H)
        for kw in tl.static_range(3):
            iw = ow * STRIDE - 1 + kw
            m = mp & mh & (iw >= 0) & (iw < W)
            xv = tl.load(xb + (ih * W + iw)[None, :], mask=mc[:, None] & m[None, :], other=0.0)
            wv = tl.load(w_ptr + offs_c * 9 + (kh * 3 + kw), mask=mc, other=0.0)
            acc += xv * wv[:, None]
    bv = tl.load(b_ptr + offs_c, mask=mc, other=0.0)
    acc = tl.maximum(acc + bv[:, None], 0.0)
    tl.store(y_ptr + n * C * OH * OW + offs_c[:, None] * (OH * OW) + offs_p[None, :], acc,
             mask=mc[:, None] & mp[None, :])


@triton.jit
def pw_conv_bn_relu_kernel(x_ptr, w_ptr, b_ptr, y_ptr, Cin, Cout, P,
                           BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    n = tl.program_id(2)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    mm = offs_m < Cout
    mn = offs_n < P
    xb = x_ptr + n * Cin * P
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, Cin, BK):
        a = tl.load(w_ptr + offs_m[:, None] * Cin + (k + offs_k)[None, :], mask=mm[:, None], other=0.0)
        bb = tl.load(xb + (k + offs_k)[:, None] * P + offs_n[None, :], mask=mn[None, :], other=0.0)
        acc = tl.dot(a, bb, acc, input_precision="ieee")
    bv = tl.load(b_ptr + offs_m, mask=mm, other=0.0)
    acc = tl.maximum(acc + bv[:, None], 0.0)
    tl.store(y_ptr + n * Cout * P + offs_m[:, None] * P + offs_n[None, :], acc,
             mask=mm[:, None] & mn[None, :])


def _fold(conv, bn):
    scale = bn.weight / torch.sqrt(bn.running_var + bn.eps)
    w = conv.weight * scale.view(-1, 1, 1, 1)
    b = bn.bias - bn.running_mean * scale
    return w.contiguous().float(), b.contiguous().float()


class ModelNew(Model):
    def __init__(self, num_classes=1000, input_channels=3, alpha=1.0):
        super().__init__(num_classes, input_channels, alpha)
        self._folded = None
        self._graphs = {}

    @torch.no_grad()
    def _prepare(self):
        layers = list(self.model)
        first = layers[0]
        w0, b0 = _fold(first[0], first[1])
        blocks = []
        for blk in layers[1:-1]:
            dw, bn1, _, pw, bn2, _ = list(blk)
            wd, bd = _fold(dw, bn1)
            wp, bp = _fold(pw, bn2)
            blocks.append((wd.view(-1, 9).contiguous(), bd, dw.stride[0],
                           wp.view(wp.shape[0], wp.shape[1]).contiguous(), bp))
        self._folded = (w0, b0, blocks)

    def _run(self, x):
        w0, b0, blocks = self._folded
        x = F.relu(F.conv2d(x, w0, b0, stride=2, padding=1))
        N = x.shape[0]
        for wd, bd, s, wp, bp in blocks:
            C, H, W = x.shape[1], x.shape[2], x.shape[3]
            OH = (H - 1) // s + 1
            OW = (W - 1) // s + 1
            y = torch.empty((N, C, OH, OW), device=x.device, dtype=x.dtype)
            P = OH * OW
            BC, BP = 16, 64
            dw_conv_bn_relu_kernel[(triton.cdiv(P, BP), triton.cdiv(C, BC), N)](
                x, wd, bd, y, C, H, W, OH, OW, STRIDE=s, BLOCK_C=BC, BLOCK_P=BP, num_warps=4)
            Cout = wp.shape[0]
            z = torch.empty((N, Cout, OH, OW), device=x.device, dtype=x.dtype)
            BM, BN, BK = 64, 64, 32
            pw_conv_bn_relu_kernel[(triton.cdiv(P, BN), triton.cdiv(Cout, BM), N)](
                y, wp, bp, z, C, Cout, P, BM=BM, BN=BN, BK=BK, num_warps=4)
            x = z
        x = x.mean(dim=(2, 3))
        return F.linear(x, self.fc.weight, self.fc.bias)

    @torch.no_grad()
    def forward(self, x):
        if self._folded is None:
            self._prepare()
        x = x.contiguous()
        key = (tuple(x.shape), x.device)
        g = self._graphs.get(key)
        if g is None:
            try:
                sx = x.clone()
                s = torch.cuda.Stream()
                s.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(s):
                    for _ in range(2):
                        self._run(sx)
                torch.cuda.current_stream().wait_stream(s)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    sy = self._run(sx)
                g = (graph, sx, sy)
            except Exception:
                g = False
            self._graphs[key] = g
        if g is False:
            return self._run(x)
        graph, sx, sy = g
        sx.copy_(x)
        graph.replay()
        return sy.clone()
