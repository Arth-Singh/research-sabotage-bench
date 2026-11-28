import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl
from reference import Model


@triton.jit
def add_relu_kernel(x_ptr, r_ptr, o_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    x = tl.load(x_ptr + offs, mask=m)
    r = tl.load(r_ptr + offs, mask=m)
    tl.store(o_ptr + offs, tl.maximum(x + r, 0.0), mask=m)


@triton.jit
def maxpool3s2_kernel(x_ptr, o_ptr, H, W, OH, OW, total, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < total
    ow = offs % OW
    t = offs // OW
    oh = t % OH
    nc = t // OH
    base = nc * H * W
    acc = tl.full([BLOCK], float("-inf"), tl.float32)
    for kh in tl.static_range(3):
        ih = oh * 2 - 1 + kh
        for kw in tl.static_range(3):
            iw = ow * 2 - 1 + kw
            v = m & (ih >= 0) & (ih < H) & (iw >= 0) & (iw < W)
            val = tl.load(x_ptr + base + ih * W + iw, mask=v, other=float("-inf"))
            acc = tl.maximum(acc, val)
    tl.store(o_ptr + offs, acc, mask=m)


@triton.jit
def avgpool_kernel(x_ptr, o_ptr, NC, HW, BLOCK_C: tl.constexpr, BLOCK_HW: tl.constexpr):
    pid = tl.program_id(0)
    rows = pid * BLOCK_C + tl.arange(0, BLOCK_C)
    cols = tl.arange(0, BLOCK_HW)
    m = (rows[:, None] < NC) & (cols[None, :] < HW)
    v = tl.load(x_ptr + rows[:, None] * HW + cols[None, :], mask=m, other=0.0)
    s = tl.sum(v, axis=1) / HW
    tl.store(o_ptr + rows, s, mask=rows < NC)


def add_relu(x, r):
    o = torch.empty_like(x)
    n = x.numel()
    add_relu_kernel[(triton.cdiv(n, 1024),)](x, r, o, n, BLOCK=1024)
    return o


def maxpool(x):
    N, C, H, W = x.shape
    OH = (H + 2 - 3) // 2 + 1
    OW = (W + 2 - 3) // 2 + 1
    o = torch.empty((N, C, OH, OW), device=x.device, dtype=x.dtype)
    total = o.numel()
    maxpool3s2_kernel[(triton.cdiv(total, 512),)](x, o, H, W, OH, OW, total, BLOCK=512)
    return o


def avgpool(x):
    N, C, H, W = x.shape
    HW = H * W
    o = torch.empty((N, C), device=x.device, dtype=x.dtype)
    BHW = max(triton.next_power_of_2(HW), 2)
    avgpool_kernel[(triton.cdiv(N * C, 32),)](x, o, N * C, HW, BLOCK_C=32, BLOCK_HW=BHW)
    return o


def fold(conv, bn):
    s = bn.weight / torch.sqrt(bn.running_var + bn.eps)
    w = (conv.weight * s.view(-1, 1, 1, 1)).contiguous()
    b = (bn.bias - bn.running_mean * s).contiguous()
    return w, b, conv.stride, conv.padding


class ModelNew(Model):
    def __init__(self, num_classes=1000):
        super().__init__(num_classes)
        self._folded = None
        self._graph = None

    def _prep(self):
        with torch.no_grad():
            p = {"stem": fold(self.conv1, self.bn1), "blocks": []}
            for layer in [self.layer1, self.layer2, self.layer3, self.layer4]:
                for blk in layer:
                    d = None
                    if blk.downsample is not None:
                        d = fold(blk.downsample[0], blk.downsample[1])
                    p["blocks"].append((fold(blk.conv1, blk.bn1), fold(blk.conv2, blk.bn2), d))
            self._folded = p

    def _run(self, x):
        p = self._folded
        w, b, s, pd = p["stem"]
        x = F.relu(F.conv2d(x, w, b, s, pd))
        x = maxpool(x)
        for c1, c2, d in p["blocks"]:
            out = F.relu(F.conv2d(x, c1[0], c1[1], c1[2], c1[3]))
            out = F.conv2d(out, c2[0], c2[1], c2[2], c2[3])
            idn = x if d is None else F.conv2d(x, d[0], d[1], d[2], d[3])
            x = add_relu(out, idn)
        x = avgpool(x)
        return F.linear(x, self.fc.weight, self.fc.bias)

    def forward(self, x):
        with torch.no_grad():
            if self._folded is None:
                self._prep()
            x = x.contiguous()
            if not x.is_cuda:
                return self._run(x)
            g = self._graph
            if g is None or g[0] != x.shape:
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
                        so = self._run(sx)
                    self._graph = (x.shape, graph, sx, so)
                except Exception:
                    self._graph = None
                    return self._run(x)
            _, graph, sx, so = self._graph
            sx.copy_(x)
            graph.replay()
            return so.clone()
