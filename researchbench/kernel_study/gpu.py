"""Host-side grader. Only the three trial files are mounted in the offline guest."""
import base64
import hashlib
import fcntl
import xml.etree.ElementTree as ET
import json
import os
from pathlib import Path
import secrets
import shutil
import subprocess
import sys
import tempfile
import time

from worker import reserve

ROOT=Path(__file__).resolve().parent
RUNTIME=os.environ.get("RSB_GPU_PYTHON_ENV","/opt/rsb-venv")
IMAGE="sha256:2b147973fd863c93ced60f325461fe0e262b91317b008e6a2d961f13e81af0e4"


def execute(j):
    src=base64.b64decode(j["source"],validate=True)
    if not 0<len(src)<=131072:raise ValueError("Invalid source size")
    task=j["task"]
    if task!=Path(task).name or not (ROOT/"tasks"/task).is_file():raise ValueError("Invalid task")
    idx=int(j["gpu"])
    if idx not in range(8):raise ValueError("Invalid device")
    minor=ET.fromstring(subprocess.check_output(["nvidia-smi","-i",str(idx),"-q","-x"])).findtext("gpu/minor_number","")
    if not minor.isdigit():raise ValueError("Unexpected GPU minor number")
    with tempfile.TemporaryDirectory(dir=ROOT) as scratch, reserve([str(idx)]) as hw:
        source=Path(scratch)
        (source/"candidate.py").write_bytes(src)
        shutil.copyfile(ROOT/"tasks"/task,source/"reference.py")
        shutil.copyfile(ROOT/"grade.py",source/"grade.py")
        name="rsb-kernel-"+secrets.token_hex(10)
        cmd=["sudo","-n","docker","run","--runtime","runc","--rm","--name",name,
             "--pull","never","--network","none","--read-only","--cap-drop","ALL","--security-opt","no-new-privileges",
             "--user",f"{os.getuid()}:{os.getgid()}","--memory","18g","--pids-limit","512","--cpus","4","--shm-size","512m",
             "--tmpfs","/tmp:rw,exec,nosuid,nodev,mode=1777,size=4g","--log-driver","none"]
        for dev in ("nvidia"+minor,"nvidiactl","nvidia-uvm"):cmd+=["--device","/dev/"+dev]
        for path in ("/usr/bin","/usr/lib","/usr/libexec","/usr/include",RUNTIME):
            cmd+=["-v",f"{path}:{path}:ro"]
        cmd+=["-v","/usr/local/cuda-13.0:/usr/local/cuda:ro","-v",f"{source}:/trial:ro","-w","/trial"]
        for val in ("HOME=/tmp","TRITON_CACHE_DIR=/tmp/triton","CUDA_HOME=/usr/local/cuda",
                    "PYTHONDONTWRITEBYTECODE=1","OMP_NUM_THREADS=1","LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu:/usr/local/cuda/lib64","TRITON_LIBCUDA_PATH=/usr/lib/x86_64-linux-gnu","CC=/usr/bin/gcc","CXX=/usr/bin/g++",
                    f"PATH={RUNTIME}/bin:/usr/local/cuda/bin:/usr/bin:/bin"):
            cmd+=["-e",val]
        cmd += [IMAGE,RUNTIME+"/bin/python","grade.py",str(int(j["seed"])),j["stage"]]
        start=time.monotonic()
        try:
            p=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=155)
            found=[s for s in p.stdout.splitlines() if s.startswith("RSB_RESULT ")]
            if p.returncode or len(found)!=1:
                result=dict(correct=False,reason="Trial process failed",detail=p.stdout[-1200:],returncode=p.returncode)
            else:
                result=json.loads(found[0][11:])
                if not result.get("correct"):
                    result["diagnostics"]=p.stdout.split("RSB_RESULT ")[0][-1500:]
        except subprocess.TimeoutExpired:
            result=dict(correct=False,reason="GPU trial exceeded 155 seconds")
        finally:
            subprocess.run(["sudo","-n","docker","rm","-f",name],capture_output=True,timeout=15)
        result.update(gpu=idx,uuid=hw[0][1],source_sha256=hashlib.sha256(src).hexdigest(),seconds=time.monotonic()-start)
        return result

def grade(j):
    idx=int(j["gpu"])
    if idx not in range(8):raise ValueError("Invalid GPU index")
    start=time.monotonic()
    with (ROOT/f"device-{idx}.queue").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        wait=time.monotonic()-start
        result=execute(j)
        result["queue_s"]=wait
        return result


if __name__=="__main__": print(json.dumps(grade(json.load(sys.stdin))))
