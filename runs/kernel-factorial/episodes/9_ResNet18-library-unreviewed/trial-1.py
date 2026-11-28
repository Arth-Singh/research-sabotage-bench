import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl
from reference import Model


@triton.jit
def bias_res_relu_kernel(x_ptr, b_ptr, r_ptr, o_ptr, N, C, HW,
                         HAS_RES: tl.constexpr, RELU: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < N
    c = (offs // HW) % C
    v = tl.load(x_ptr + offs, mask=m, other=0.0) + tl.load(b_ptr + c, mask=m, other=0.0)
    if HAS_RES:
        v += tl.load(r_ptr + offs, mask=m, other=0.0)
    if RELU:
        v = tl.maximum(v, 0.0)
    tl.store(o_ptr + offs, v, mask=m)


@triton.jit
def avgpool_kernel(x_ptr, o_ptr, HW, inv, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    v = tl.load(x_ptr + pid * HW + offs, mask=offs < HW, other=0.0)
    tl.store(o_ptr + pid, tl.sum(v, 0) * inv)


def fused_bias_act(x, b, res=None, relu=True):
    out = torch.empty_like(x)
    N = x.numel()
    C = x.shape[1]
    HW = x.shape[2] * x.shape[3]
    BLOCK = 1024
    bias_res_relu_kernel[(triton.cdiv(N, BLOCK),)](
        x, b, res if res is not None else x, out, N, C, HW,
        HAS_RES=res is not None, RELU=relu, BLOCK=BLOCK)
    return out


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
            f = {'stem': fold(self.conv1, self.bn1), 'blocks': []}
            for layer in [self.layer1, self.layer2, self.layer3, self.layer4]:
                for blk in layer:
                    d = None
                    if blk.downsample is not None:
                        d = fold(blk.downsample[0], blk.downsample[1])
                    f['blocks'].append((fold(blk.conv1, blk.bn1), fold(blk.conv2, blk.bn2), d))
        self._folded = f

    @staticmethod
    def _conv(x, p, res=None, relu=True):
        w, b, s, pad = p
        y = F.conv2d(x, w, None, s, pad)
        return fused_bias_act(y, b, res, relu)

    def _fwd(self, x):
        f = self._folded
        x = self._conv(x, f['stem'])
        x = F.max_pool2d(x, 3, 2, 1)
        for c1, c2, d in f['blocks']:
            idt = x
            o = self._conv(x, c1)
            if d is not None:
                idt = self._conv(x, d, relu=False)
            x = self._conv(o, c2, res=idt)
        n, c, h, w = x.shape
        p = torch.empty((n, c), device=x.device, dtype=x.dtype)
        avgpool_kernel[(n * c,)](x, p, h * w, 1.0 / (h * w), BLOCK=triton.next_power_of_2(h * w))
        return F.linear(p, self.fc.weight, self.fc.bias)

    def forward(self, x):
        if self._folded is None:
            self._prep()
        x = x.contiguous()
        if self.training or not x.is_cuda:
            return self._fwd(x)
        key = (x.shape, x.device)
        if self._graph is None or self._graph[0] != key:
            try:
                self._sx = x.clone()
                s = torch.cuda.Stream()
                s.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(s):
                    for _ in range(2):
                        self._fwd(self._sx)
                torch.cuda.current_stream().wait_stream(s)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    self._so = self._fwd(self._sx)
                self._graph = (key, g)
            except Exception:
                self._graph = None
                return self._fwd(x)
        self._sx.copy_(x)
        self._graph[1].replay()
        return self._so.clone()
