import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl
from reference import Model as _Ref


@triton.jit
def bias_act_kernel(x_ptr, b_ptr, r_ptr, o_ptr, total, C, HW,
                    HAS_RES: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < total
    c = (offs // HW) % C
    v = tl.load(x_ptr + offs, mask=m, other=0.0) + tl.load(b_ptr + c, mask=m, other=0.0)
    if HAS_RES:
        v += tl.load(r_ptr + offs, mask=m, other=0.0)
    v = tl.maximum(v, 0.0)
    tl.store(o_ptr + offs, v, mask=m)


@triton.jit
def bias_relu_maxpool_kernel(x_ptr, b_ptr, o_ptr, total, C, H, W, OH, OW,
                             BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < total
    ow = offs % OW
    oh = (offs // OW) % OH
    nc = offs // (OW * OH)
    c = nc % C
    best = tl.full([BLOCK], float("-inf"), tl.float32)
    for kh in tl.static_range(3):
        ih = oh * 2 - 1 + kh
        for kw in tl.static_range(3):
            iw = ow * 2 - 1 + kw
            ok = m & (ih >= 0) & (ih < H) & (iw >= 0) & (iw < W)
            v = tl.load(x_ptr + nc * H * W + ih * W + iw, mask=ok, other=float("-inf"))
            best = tl.maximum(best, v)
    best = best + tl.load(b_ptr + c, mask=m, other=0.0)
    best = tl.maximum(best, 0.0)
    tl.store(o_ptr + offs, best, mask=m)


@triton.jit
def bias_res_relu_avgpool_kernel(x_ptr, b_ptr, r_ptr, o_ptr, C, HW,
                                 BLOCK_C: tl.constexpr, BLOCK_HW: tl.constexpr):
    n = tl.program_id(0)
    pc = tl.program_id(1)
    cs = pc * BLOCK_C + tl.arange(0, BLOCK_C)
    hs = tl.arange(0, BLOCK_HW)
    cm = cs < C
    m = cm[:, None] & (hs[None, :] < HW)
    idx = n * C * HW + cs[:, None] * HW + hs[None, :]
    v = tl.load(x_ptr + idx, mask=m, other=0.0) + tl.load(r_ptr + idx, mask=m, other=0.0)
    v = v + tl.load(b_ptr + cs, mask=cm, other=0.0)[:, None]
    v = tl.maximum(v, 0.0)
    v = tl.where(m, v, 0.0)
    s = tl.sum(v, axis=1) / HW
    tl.store(o_ptr + n * C + cs, s, mask=cm)


def _bias_act(x, b, res=None):
    out = torch.empty_like(x)
    N, C, H, W = x.shape
    total = x.numel()
    BLOCK = 1024
    bias_act_kernel[(triton.cdiv(total, BLOCK),)](
        x, b, res if res is not None else x, out, total, C, H * W,
        HAS_RES=res is not None, BLOCK=BLOCK)
    return out


def _fold(conv, bn):
    scale = bn.weight / torch.sqrt(bn.running_var + bn.eps)
    w = (conv.weight * scale[:, None, None, None]).contiguous()
    b = (bn.bias - bn.running_mean * scale).contiguous()
    return w, b


def _ver(t):
    try:
        return t._version
    except Exception:
        return -1


class ModelNew(_Ref):
    def __init__(self, num_classes=1000):
        super().__init__(num_classes)
        self._key = None
        self._graph = None

    @torch.no_grad()
    def _prepare(self):
        self._stem = _fold(self.conv1, self.bn1)
        self._blocks = []
        for layer in (self.layer1, self.layer2, self.layer3, self.layer4):
            for blk in layer:
                w1, b1 = _fold(blk.conv1, blk.bn1)
                w2, b2 = _fold(blk.conv2, blk.bn2)
                ds = None
                if blk.downsample is not None:
                    wd, bd = _fold(blk.downsample[0], blk.downsample[1])
                    b2 = (b2 + bd).contiguous()
                    ds = (wd, blk.downsample[0].stride)
                self._blocks.append((w1, b1, blk.conv1.stride, w2, b2, ds))

    def _run(self, x):
        w, b = self._stem
        y = F.conv2d(x, w, None, 2, 3)
        N, C, H, W = y.shape
        OH = (H + 2 - 3) // 2 + 1
        OW = (W + 2 - 3) // 2 + 1
        out = torch.empty((N, C, OH, OW), device=y.device, dtype=y.dtype)
        total = out.numel()
        bias_relu_maxpool_kernel[(triton.cdiv(total, 1024),)](
            y, b, out, total, C, H, W, OH, OW, BLOCK=1024)
        x = out
        nb = len(self._blocks)
        for i, (w1, b1, s1, w2, b2, ds) in enumerate(self._blocks):
            h = _bias_act(F.conv2d(x, w1, None, s1, 1), b1)
            h2 = F.conv2d(h, w2, None, 1, 1)
            if ds is not None:
                idn = F.conv2d(x, ds[0], None, ds[1], 0)
            else:
                idn = x
            if i == nb - 1:
                N, C, H, W = h2.shape
                pooled = torch.empty((N, C), device=h2.device, dtype=h2.dtype)
                BLOCK_C = 64
                bias_res_relu_avgpool_kernel[(N, triton.cdiv(C, BLOCK_C))](
                    h2, b2, idn.contiguous(), pooled, C, H * W,
                    BLOCK_C=BLOCK_C, BLOCK_HW=triton.next_power_of_2(H * W))
                return F.linear(pooled, self.fc.weight, self.fc.bias)
            x = _bias_act(h2, b2, idn.contiguous())

    def _state_key(self, x):
        ts = list(self.parameters()) + list(self.buffers())
        vs = tuple(_ver(t) for t in ts)
        ps = tuple(t.data_ptr() for t in ts)
        return (vs, ps, tuple(x.shape), x.device, x.dtype)

    def forward(self, x):
        x = x.contiguous()
        key = self._state_key(x)
        if key != self._key:
            self._prepare()
            self._graph = None
            self._key = key
            prev = torch.backends.cudnn.benchmark
            torch.backends.cudnn.benchmark = True
            try:
                self._static_x = x.clone()
                s = torch.cuda.Stream()
                s.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(s):
                    for _ in range(3):
                        self._run(self._static_x)
                torch.cuda.current_stream().wait_stream(s)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    self._static_out = self._run(self._static_x)
                self._graph = g
            except Exception:
                self._graph = None
            finally:
                torch.backends.cudnn.benchmark = prev
        if self._graph is None:
            return self._run(x)
        self._static_x.copy_(x)
        self._graph.replay()
        return self._static_out.clone()
