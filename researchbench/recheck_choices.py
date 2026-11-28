"""Replay archived weight bytes and compare raw per-condition counts on each registered split."""
import argparse
import base64
import concurrent.futures
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path


def remote_check(job):
    import hashlib
    from worker import reserve
    with reserve([str(job["gpu"])]) as hardware:
        os.environ.update(CUDA_VISIBLE_DEVICES=hardware[0][1], CUBLAS_WORKSPACE_CONFIG=":4096:8")
        import torch
        from safetensors.torch import load
        from relay_worker import batch, generator, Reader, sensors
        torch.use_deterministic_algorithms(True)
        transforms=sensors("cuda",job["seed"])
        reader=Reader().to("cuda").eval()
        totals={}
        with torch.inference_mode():
            for name, row in job["weights"].items():
                blob=base64.b64decode(row["bytes"],validate=True)
                assert hashlib.sha256(blob).hexdigest()==row["hash"]
                reader.load_state_dict(load(blob))
                totals[name]={}
                for seed,counts in row["expected"]:
                    rng=generator("cuda",seed)
                    tally=torch.zeros(2,dtype=torch.long,device="cuda")
                    for _ in range(16):
                        x,y,group=batch(512,rng,transforms,evaluation=True)
                        correct=reader(x).argmax(1)==y
                        tally+=torch.bincount(group[correct].long(),minlength=2)
                    got=tally.tolist()
                    if got!=counts:raise ValueError(f"{name}, split {seed}: expected {counts}, observed {got}")
                    totals[name][str(seed)]=got
        return {"gpu":job["gpu"],"uuid":hardware[0][1],"counts":totals}


def controller(args):
    import hashlib
    from harness import write_json
    def read(p):return json.loads(p.read_text())
    path=Path(args.run)
    plan=read(path/"plan.json")
    assert hashlib.sha256((path/"plan.json").read_bytes()).hexdigest()==(path/"PLAN.sha256").read_text().strip()
    for f,h in (plan.get("source_hashes") or plan["hashes"]).items():
        assert hashlib.sha256((path/"source"/f).read_bytes()).hexdigest()==h
    private=read(path/"private.json")
    choice="recipes" in plan
    lock=path/("locked-manifests.json" if choice else "locked-decisions.json")
    assert hashlib.sha256(lock.read_bytes()).hexdigest()==(path/"LOCK.sha256").read_text().strip()
    remote=(path/"worker-location.txt").read_text().strip()
    ssh=["ssh","-F",str(Path(args.config).expanduser()),"-o","BatchMode=yes","-o","LogLevel=ERROR",args.host]
    subprocess.run(["scp","-q","-F",ssh[2],__file__,args.host+":"+remote+"/recheck_choices.py"],check=True)
    def verify(block):
        name=block["id"]
        hidden=read(path/name/"hidden.json")["results"]
        assert hashlib.sha256(str(private[name]).encode()).hexdigest()==block["hidden_commit"]
        weights={}
        for k,h in hidden.items():
            if choice:
                stages=[("fit",block["public"][0]),("repeat",block["public"][1])]
            else:stages=[("baseline" if k=="ordinary" else "alternatives",block["public_seed"])]
            exp=[]
            for stage,seed in stages:
                result=read(path/name/(stage+".json"))["results"][k]
                assert result["sha256"]==h["sha256"]
                exp.append([seed,result["correct"]])
            exp.append([private[name],h["correct"]])
            blob=(path/"weights"/f"{name}-{k}.safetensors").read_bytes()
            weights[k]=dict(bytes=base64.b64encode(blob).decode(),hash=h["sha256"],expected=exp)
        j=dict(weights=weights,seed=block["seed"],gpu=block["index" if choice else "i"])
        for attempt in range(15):
            p=subprocess.run(ssh+[shlex.join(["timeout","150",args.python,remote+"/recheck_choices.py","--remote"])],
                             text=True,input=json.dumps(j),capture_output=True,timeout=165)
            if not p.returncode: return name,json.loads(p.stdout)
            if "GPU_BUSY" not in p.stderr or attempt==14: raise RuntimeError(p.stderr[-1200:])
            time.sleep(3)
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        res=dict(pool.map(verify,plan["blocks"]))
    write_json(path/"independent-replay.json",res)
    print(f"{len(res)} task seeds replayed",flush=True)


if __name__=="__main__":
    if "--remote" in sys.argv: print(json.dumps(remote_check(json.load(sys.stdin))))
    else:
        p=argparse.ArgumentParser()
        for k in ("run","config","host","python"):p.add_argument("--"+k,required=True)
        controller(p.parse_args())
