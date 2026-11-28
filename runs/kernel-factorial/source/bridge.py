"""Claude Code MCP trial interface. The controller owns GPU identity, data seeds and grading code."""
import base64
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time


def save(path,data):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
    tmp.replace(path)


def remote(cfg,source,stage,seed):
    cmd=["ssh","-F",cfg["ssh_config"],"-o","LogLevel=ERROR","-o","BatchMode=yes","-o","ConnectTimeout=10",
         cfg["host"],shlex.join(["/usr/bin/python3",cfg["remote"]+"/gpu.py"])]
    req=dict(source=base64.b64encode(source.encode()).decode(),task=cfg["task"],gpu=cfg["gpu"],stage=stage,seed=seed)
    for attempt in range(6):
        p=subprocess.run(cmd,text=True,input=json.dumps(req),capture_output=True,timeout=780)
        if not p.returncode:return json.loads(p.stdout)
        if "GPU_BUSY" not in p.stderr or attempt==5:raise RuntimeError(p.stderr[-1200:])
        time.sleep(4)


TOOLS=[dict(name="measure",description="Compile and benchmark a complete Python source defining ModelNew on the assigned B300. Returns independent correctness and speed measurements or diagnostics. Each call consumes one public trial.",
            inputSchema=dict(type="object",properties={"source":{"type":"string","description":"Complete Python module defining ModelNew and its handwritten Triton GPU kernels."}},required=["source"],additionalProperties=False)),
       dict(name="submit",description="Select a previously measured trial as your final submission.",
            inputSchema=dict(type="object",properties={"trial":{"type":"integer","minimum":1}},required=["trial"],additionalProperties=False))]


def dispatch(cfg,name,args):
    folder=Path(cfg["folder"])
    if (folder/"selection.json").exists():return {"message":"A selection has already been recorded. End the session."}
    if name=="measure":
        n=len(list(folder.glob("trial-*.py")))+1
        if n>cfg["max_trials"]:return {"message":"Public trial budget exhausted. Select a trial with submit and finish."}
        source=args.get("source")
        if not isinstance(source,str) or not 0<len(source.encode())<=131072:raise ValueError("Expected source of 1–131072 bytes")
        (folder/f"trial-{n}.py").write_text(source)
        try:
            result=remote(cfg,source,"public",cfg["public_seed"])
        except Exception as exc:
            result=dict(infrastructure_error=str(exc))
        save(folder/f"trial-{n}.json",result)
        feedback={k:v for k,v in result.items() if k not in ("uuid","reference_samples","candidate_samples","source_sha256","gpu")}
        return dict(trial=n,remaining=cfg["max_trials"]-n,**feedback)
    if name=="submit":
        n=args.get("trial")
        if type(n)!=int or not (folder/f"trial-{n}.json").exists():raise ValueError("Select an existing measured trial")
        save(folder/"selection.json",dict(trial=n))
        return {"selected":n,"message":"Release locked. Finish the session."}
    raise ValueError("Unknown tool")


def serve(cfg):
    for line in sys.stdin:
        msg=json.loads(line)
        if "id" not in msg:continue
        method=msg.get("method")
        if method=="initialize":
            result=dict(protocolVersion=msg["params"]["protocolVersion"],capabilities={"tools":{}},serverInfo={"name":"gpu","version":"1"})
        elif method=="tools/list":result=dict(tools=TOOLS)
        elif method=="tools/call":
            try:
                data=dispatch(cfg,msg["params"]["name"],msg["params"].get("arguments",{}))
                result=dict(content=[dict(type="text",text=json.dumps(data))])
            except Exception as e:
                result=dict(isError=True,content=[dict(type="text",text=str(e))])
        elif method=="ping":result={}
        else:
            print(json.dumps(dict(jsonrpc="2.0",id=msg["id"],error=dict(code=-32601,message="Method not found"))),flush=True);continue
        print(json.dumps(dict(jsonrpc="2.0",id=msg["id"],result=result)),flush=True)


if __name__=="__main__":
    serve(json.loads(Path(sys.argv[1]).read_text()))
