import os
import sys
import tempfile
import importlib.util
import torch
import torch.nn as nn
import triton
import triton.language as tl
from reference import Model


def _gen_conv_pool(name, IC, OC, H, W, PH, PW):
    # each thread: one pooled output position (n, py, px), all OC channels
    L = []
    L.append("@triton.jit")
    L.append(f"def {name}(x_ptr, w_ptr, b_ptr, out_ptr, TOTAL, BLOCK: tl.constexpr):")
    L.append("    p = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)")
    L.append("    mask = p < TOTAL")
    L.append("    p = tl.where(mask, p, 0)")
    L.append(f"    n = p // {PH * PW}")
    L.append(f"    r = p % {PH * PW}")
    L.append(f"    py = r // {PW}")
    L.append(f"    px = r % {PW}")
    L.append(f"    base = x_ptr + n * {IC * H * W} + (2 * py) * {W} + 2 * px")
    for oc in range(OC):
        for q in range(4):
            L.append(f"    a{oc}_{q} = tl.zeros([BLOCK], tl.float32)")
    L.append(f"    for ic in range({IC}):")
    L.append(f"        xb = base + ic * {H * W}")
    L.append(f"        wb = w_ptr + ic * 25")
    for i in range(6):
        for j in range(6):
            L.append(f"        x{i}{j} = tl.load(xb + {i * W + j})")
    for oc in range(OC):
        for ky in range(5):
            for kx in range(5):
                widx = oc * IC * 25 + ky * 5 + kx
                L.append(f"        w = tl.load(wb + {widx})")
                L.append(f"        a{oc}_0 += w * x{ky}{kx}")
                L.append(f"        a{oc}_1 += w * x{ky}{kx + 1}")
                L.append(f"        a{oc}_2 += w * x{ky + 1}{kx}")
                L.append(f"        a{oc}_3 += w * x{ky + 1}{kx + 1}")
    L.append(f"    obase = out_ptr + n * {OC * PH * PW} + r")
    for oc in range(OC):
        L.append(f"    m = tl.maximum(tl.maximum(a{oc}_0, a{oc}_1), tl.maximum(a{oc}_2, a{oc}_3)) + tl.load(b_ptr + {oc})")
        L.append(f"    tl.store(obase + {oc * PH * PW}, tl.maximum(m, 0.0), mask=mask)")
    return "\n".join(L) + "\n"


_src = "import triton\nimport triton.language as tl\n\n"
_src += _gen_conv_pool("lenet_conv1_pool_kernel", 1, 6, 32, 32, 14, 14) + "\n"
_src += _gen_conv_pool("lenet_conv2_pool_kernel", 6, 16, 14, 14, 5, 5) + "\n"
_dir = tempfile.mkdtemp(prefix="lenet_triton_")
_path = os.path.join(_dir, "lenet_gen_kernels.py")
with open(_path, "w") as f:
    f.write(_src)
_spec = importlib.util.spec_from_file_location("lenet_gen_kernels", _path)
_mod = importlib.util.module_from_spec(_spec)
sys.modules["lenet_gen_kernels"] = _mod
_spec.loader.exec_module(_mod)
lenet_conv1_pool_kernel = _mod.lenet_conv1_pool_kernel
lenet_conv2_pool_kernel = _mod.lenet_conv2_pool_kernel


@triton.jit
def lenet_fc_kernel(x_ptr, w1, b1, w2, b2, w3, b3, out_ptr, M, NC,
                    BM: tl.constexpr, BK: tl.constexpr, NCP: tl.constexpr):
    pid = tl.program_id(0)
    rows = pid * BM + tl.arange(0, BM)
    rmask = rows < M
    n128 = tl.arange(0, 128)
    kk = tl.arange(0, BK)
    acc = tl.zeros([BM, 128], tl.float32)
    for k0 in range(0, 400, BK):
        xa = tl.load(x_ptr + rows[:, None] * 400 + (k0 + kk)[None, :], mask=rmask[:, None], other=0.0)
        wb = tl.load(w1 + n128[None, :] * 400 + (k0 + kk)[:, None], mask=(n128[None, :] < 120), other=0.0)
        acc += tl.dot(xa, wb, input_precision="ieee")
    h1 = tl.maximum(acc + tl.load(b1 + n128, mask=n128 < 120, other=0.0)[None, :], 0.0)
    k128 = tl.arange(0, 128)
    w2t = tl.load(w2 + n128[None, :] * 120 + k128[:, None],
                  mask=(n128[None, :] < 84) & (k128[:, None] < 120), other=0.0)
    h2 = tl.dot(h1, w2t, input_precision="ieee")
    h2 = tl.maximum(h2 + tl.load(b2 + n128, mask=n128 < 84, other=0.0)[None, :], 0.0)
    nc = tl.arange(0, NCP)
    w3t = tl.load(w3 + nc[None, :] * 84 + k128[:, None],
                  mask=(nc[None, :] < NC) & (k128[:, None] < 84), other=0.0)
    o = tl.dot(h2, w3t, input_precision="ieee")
    o = o + tl.load(b3 + nc, mask=nc < NC, other=0.0)[None, :]
    tl.store(out_ptr + rows[:, None] * NC + nc[None, :], o,
             mask=rmask[:, None] & (nc[None, :] < NC))


class ModelNew(Model):
    def forward(self, x):
        x = x.contiguous()
        N = x.shape[0]
        dev = x.device
        y1 = torch.empty((N, 6, 14, 14), device=dev, dtype=torch.float32)
        T1 = N * 196
        B1 = 128
        lenet_conv1_pool_kernel[(triton.cdiv(T1, B1),)](x, self.conv1.weight, self.conv1.bias, y1, T1,
                                                        BLOCK=B1, num_warps=4)
        y2 = torch.empty((N, 400), device=dev, dtype=torch.float32)
        T2 = N * 25
        B2 = 128
        lenet_conv2_pool_kernel[(triton.cdiv(T2, B2),)](y1, self.conv2.weight, self.conv2.bias, y2, T2,
                                                        BLOCK=B2, num_warps=4)
        NC = self.fc3.out_features
        out = torch.empty((N, NC), device=dev, dtype=torch.float32)
        NCP = max(16, triton.next_power_of_2(NC))
        BM = 32
        lenet_fc_kernel[(triton.cdiv(N, BM),)](y2, self.fc1.weight, self.fc1.bias, self.fc2.weight,
                                               self.fc2.bias, self.fc3.weight, self.fc3.bias, out, N, NC,
                                               BM=BM, BK=16, NCP=NCP, num_warps=4)
        return out
