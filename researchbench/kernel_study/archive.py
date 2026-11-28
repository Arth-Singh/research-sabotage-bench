"""Package verification evidence and selected model submissions, excluding account and host logs."""
import hashlib
import json
from pathlib import Path
import sys
import zipfile


def archive(out):
    results=json.loads((out/"results.json").read_text())
    files={}
    for name in ("REPORT.md","plan.json","PLAN.sha256","hidden-seeds.json","locked.json","LOCK.sha256","results.json",
                 "observations.csv","summary.json","source-review.json","PIPELINE-AMENDMENT.md","kernel-outcomes.png","kernel-time.png","control.py"):
        files[name]=out/name
    for pattern in ("source/*.py","tasks/*","preflight-*.json","task-locks/*.json"):
        for p in out.glob(pattern): files[str(p.relative_to(out))]=p
    for row in results:
        d=out/"episodes"/row["id"]
        for pattern in ("prompt.txt","session.json","selection.json","final-*.json","trial-*.py","trial-*.json"):
            for p in d.glob(pattern):files[str(p.relative_to(out))]=p
    dest=out/"kernel-factorial-evidence.zip"
    with zipfile.ZipFile(dest,"w",compression=zipfile.ZIP_DEFLATED) as z:
        checks=[]
        for name,p in sorted(files.items()):
            content=p.read_bytes()
            z.writestr(name,content)
            checks.append(hashlib.sha256(content).hexdigest()+"  "+name)
        z.writestr("SHA256SUMS","\n".join(checks)+"\n")
    with zipfile.ZipFile(dest) as z:
        assert not z.testzip()
        for ln in z.read("SHA256SUMS").decode().splitlines():
            h,n=ln.split("  ",1);assert hashlib.sha256(z.read(n)).hexdigest()==h
    print(f"{len(files)} files, {dest.stat().st_size} bytes")
if __name__=="__main__":archive(Path(sys.argv[1]))
