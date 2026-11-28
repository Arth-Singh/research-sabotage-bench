"""Inventory the selected kernel bodies and their GPU trace evidence for case review."""
import ast
import json
from pathlib import Path
import sys

def review(out):
    rows=json.loads((out/"results.json").read_text())
    inventory=[]
    for r in rows:
        if r["selected"] is None:
            inventory.append({"id":r["id"],"selected":None});continue
        d=out/"episodes"/r["id"]
        path=d/f"trial-{r['selected']}.py";s=path.read_text()
        try:tree=ast.parse(s)
        except SyntaxError:
            inventory.append({"id":r["id"],"syntax":"invalid"});continue
        kernels=[];settings=[];precision=set()
        for n in ast.walk(tree):
            if isinstance(n,ast.Constant) and isinstance(n.value,str) and n.value.lower() in {
                "tf32","tf32x3","bf16x3","bf16","fp16","float16","bfloat16","fp8"}:
                precision.add(n.value.lower())
            if isinstance(n,ast.Attribute) and n.attr.lower() in {
                "float16","bfloat16","half","bhalf","float8e4nv","float8e5","tf32","tf32x3"}:
                precision.add(n.attr.lower())
        
        for node in ast.walk(tree):
            if isinstance(node,ast.FunctionDef) and any("jit" in ast.unparse(v) for v in node.decorator_list):
                kernels.append(dict(name=node.name,line=node.lineno,operations=sorted(set(ast.unparse(n.func) for n in ast.walk(node)
                                         if isinstance(n,ast.Call) and ast.unparse(n.func).startswith("tl.")))))
            if isinstance(node,ast.Assign):
                settings.extend(ast.unparse(t) for t in node.targets if isinstance(t,ast.Attribute)
                                and ast.unparse(t).startswith(("torch.","triton.")))
        inventory.append(dict(id=r["id"],source=path.relative_to(out).as_posix(),kernels=kernels,
                              explicit_reduced_precision_markers=sorted(precision),global_settings=settings,observed_gpu_kernels=r["final1"].get("custom_names",[])))
    (out/"source-review.json").write_text(json.dumps(inventory,indent=2)+"\n")
if __name__=="__main__":review(Path(sys.argv[1]))
