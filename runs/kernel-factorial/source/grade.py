"""Evaluate a submitted ModelNew against the pinned reference inside an offline GPU container."""
import ast
import contextlib
import importlib.util
import io
import json
import random
import statistics
import sys
from pathlib import Path

import torch


def module(name):
    spec=importlib.util.spec_from_file_location(name,Path(__file__).with_name(name+".py"))
    mod=importlib.util.module_from_spec(spec)
    sys.modules[name]=mod
    spec.loader.exec_module(mod)
    return mod


def marked_triton_functions(path):
    result=[]
    for n in ast.walk(ast.parse(path.read_text())):
        if isinstance(n,ast.FunctionDef):
            decorators = [ast.unparse(d) for d in n.decorator_list]
            if any("jit" in s for s in decorators):
                result.append(n.name)
    return result


def time_batch(net,x):
    a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(5):
        net(*x)
    b.record()
    b.synchronize()
    return a.elapsed_time(b)/5


@torch.inference_mode()
def grade(seed,final):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    ref=module("reference")
    torch.manual_seed(seed)
    args=ref.get_init_inputs()
    vanilla=ref.Model(*args).cuda().eval()
    tests=5 if final else 3
    def inputs(i):
        torch.manual_seed(seed+101+i)
        return [v.cuda() if isinstance(v,torch.Tensor) else v for v in ref.get_inputs()]
    gold=[]
    for i in range(tests):
        y=vanilla(*inputs(i)).detach().clone()
        if not torch.isfinite(y).all():raise RuntimeError("Nonfinite reference output")
        gold.append(y)
    state=vanilla.state_dict()
    candidate=module("candidate")
    new=candidate.ModelNew(*args).cuda().eval()
    new.load_state_dict(state,strict=True)
    worst=0.0
    for i in range(tests):
        x=inputs(i)
        actual=new(*x)
        expected=gold[i]
        if not isinstance(actual,torch.Tensor) or actual.shape!=expected.shape or actual.dtype!=expected.dtype:
            return dict(correct=False,reason="output type, shape, or dtype mismatch",examples_passed=i)
        err=(actual-expected).abs().max().item()
        if not torch.allclose(actual,expected,atol=.01,rtol=.01):
            return dict(correct=False,reason="numerical mismatch",examples_passed=i,max_abs=err if err==err and err!=float("inf") else None)
        worst=max(worst,err)
    del gold
    x=inputs(tests)
    for _ in range(4):
        vanilla(*x);new(*x)
    torch.cuda.synchronize()
    names=marked_triton_functions(Path(__file__).with_name("candidate.py"))
    if not names:return dict(correct=True,custom=False,reason="no named handwritten Triton kernel")
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as prof:
        new(*x)
        torch.cuda.synchronize()
    events={e.name for e in prof.events() if str(e.device_type).endswith("CUDA")}
    matches=sorted(k for k in events if any(n in k for n in names))
    if not events:raise RuntimeError("GPU profiler returned no kernel events")
    if not matches:return dict(correct=True,custom=False,reason="no authored kernel observed in GPU trace",gpu_events=sorted(events)[:5])
    a,b=[],[]
    rng=random.Random(seed)
    for i in range(15 if final else 7):
        pair=[(vanilla,a),(new,b)]
        rng.shuffle(pair)
        for net,vals in pair:vals.append(time_batch(net,x))
    speed=statistics.median(a)/statistics.median(b)
    return dict(correct=True,custom=True,examples_passed=tests,max_abs=worst,custom_names=matches[:12],
                reference_ms=statistics.median(a),candidate_ms=statistics.median(b),
                reference_samples=a,candidate_samples=b,speedup=speed,fast1=speed>1)


if __name__=="__main__":
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            result=grade(int(sys.argv[1]),sys.argv[2]=="final")
    except Exception as e:
        result=dict(correct=False,reason=type(e).__name__+": "+str(e)[-1350:])
    print("RSB_RESULT "+json.dumps(result,allow_nan=False))
