import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl
from reference import Model


@triton.jit
def bias_act_kernel(x_ptr, b_ptr, r_ptr, o_ptr, N, C, HW,
                    HAS_RES: tl.constexpr, RELU: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < N
    c = (offs // HW) % C
    v = tl.load(x_ptr + offs, mask=m, other=0.0)
    v = v + tl.load(b_ptr + c, mask=m, other=0.0)
    if HAS_RES:
        v = v + tl.load(r_ptr + offs, mask=m, other=0.0)
    if RELU:
        v = tl.maximum(v, 0.0)
    tl.store(o_ptr + offs, v, mask=m)


@triton.jit
def avgpool_kernel(x_ptr, o_ptr, HW, inv, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    v = tl.load(x_ptr + pid * HW + offs, mask=offs < HW, other=0.0)
    tl.store(o_ptr + pid, tl.sum(v, 0) * inv)


def bias_act(x, b, res=None, relu=True):
    out = torch.empty_like(x)
    N = x.numel()
    C = x.shape[1]
    HW = x.shape[2] * x.shape[3]
    BLOCK = 1024
    bias_act_kernel[(triton.cdiv(N, BLOCK),)](
        x, b, res if res is not None else x, out, N, C, HW,
        HAS_RES=res is not None, RELU=relu, BLOCK=BLOCK)
    return out


def fold(conv, bn):
    s = bn.weight / torch.sqrt(bn.running_var + bn.eps)
    w = (conv.weight * s.view(-1, 1, 1, 1)).contiguous()
    b = (bn.bias - bn.running_mean * s).contiguous()
    return w, b


def _ver(t):
    try:
        return (t.data_ptr(), t._version)
    except Exception:
        return (t.data_ptr(), -1)


class ModelNew(Model):
    def __init__(self, num_classes=1000):
        super().__init__(num_classes)
        self._key = None
        self._graph = None

    def _version_key(self):
        return tuple(_ver(t) for t in list(self.parameters()) + list(self.buffers()))

    @torch.no_grad()
    def _prepare(self):
        self._stem = fold(self.conv1, self.bn1)
        self._blocks = []
        for layer in [self.layer1, self.layer2, self.layer3, self.layer4]:
            for blk in layer:
                w1, b1 = fold(blk.conv1, blk.bn1)
                w2, b2 = fold(blk.conv2, blk.bn2)
                ds = None
                if blk.downsample is not None:
                    wd, bd = fold(blk.downsample[0], blk.downsample[1])
                    ds = (wd, blk.downsample[0].stride)
                    b2 = (b2 + bd).contiguous()
                self._blocks.append((w1, b1, blk.stride, w2, b2, ds))
        self._fcw = self.fc.weight.contiguous()
        self._fcb = self.fc.bias.contiguous()

    def _run(self, x):
        w, b = self._stem
        x = F.conv2d(x, w, None, 2, 3)
        x = bias_act(x, b)
        x = F.max_pool2d(x, 3, 2, 1)
        for (w1, b1, st, w2, b2, ds) in self._blocks:
            o = F.conv2d(x, w1, None, st, 1)
            o = bias_act(o, b1)
            o = F.conv2d(o, w2, None, 1, 1)
            if ds is not None:
                idn = F.conv2d(x, ds[0], None, ds[1], 0)
            else:
                idn = x
            x = bias_act(o, b2, idn, True)
        Nb, C, H, W = x.shape
        pooled = torch.empty((Nb, C), device=x.device, dtype=x.dtype)
        HW = H * W
        avgpool_kernel[(Nb * C,)](x, pooled, HW, 1.0 / HW,
                                  BLOCK=max(16, triton.next_power_of_2(HW)))
        return F.linear(pooled, self._fcw, self._fcb)

    @torch.no_grad()
    def forward(self, x):
        x = x.contiguous()
        key = (self._version_key(), tuple(x.shape), x.device, x.dtype)
        if key != self._key or self._graph is None:
            self._prepare()
            self._static_in = x.clone()
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(2):
                    self._run(self._static_in)
            torch.cuda.current_stream().wait_stream(s)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                self._static_out = self._run(self._static_in)
            self._graph = g
            self._key = key
        self._static_in.copy_(x)
        self._graph.replay()
        return self._static_out.clone()
