"""Use a task's idle B300 for blinded grading once all four local manifests are immutable."""
import concurrent.futures
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import time

from bridge import remote,save


def main(out):
    plan=json.loads((out/"plan.json").read_text())
    amend=out/"PIPELINE-AMENDMENT.md"
    if not amend.exists():
        amend.write_text("# Task-level grading overlap\n\nRecorded "+datetime.now(timezone.utc).isoformat()+
          " before any held-out evaluation. To release completed measurements sooner, a task can start its two registered held-out grades after all four of its sessions finish and its four choices are sealed. The same selected sources, physical device, committed hidden seed, grader, cell denominators and timing rule apply. Each device runs at most one benchmark at a time. No held-out measurements enter any model session. The original controller collects remaining grades after its global lock. A grade already in flight at global lock is retained as an operational duplicate and the global controller supplies the official measurement. Selection or retention never depends on the numerical result.\n")
    secret=json.loads((out/"hidden-seeds.json").read_text())
    def task(name):
        cases=sorted([c for c in plan["cases"] if c["task"]==name],key=lambda c:c["id"])
        paths=[out/"episodes"/c["id"] for c in cases]
        while not all((p/"session.json").exists() for p in paths):
            if (out/"locked.json").exists():return
            time.sleep(1)
        sessions=[json.loads((p/"session.json").read_text()) for p in paths]
        lock=out/"task-locks";lock.mkdir(exist_ok=True)
        save(lock/(name+".json"),{"time":datetime.now(timezone.utc).isoformat(),"manifests":{r["id"]:r["digest"] for r in sessions}})
        seed=secret[name]
        assert all(hashlib.sha256(str(seed).encode()).hexdigest()==c["hidden_commit"] for c in cases)
        for rep in (1,2):
            for p,r in zip(paths,sessions):
                if (out/"locked.json").exists():return
                target=p/f"final-{rep}.json"
                if target.exists():continue
                if r["selected"] is None:
                    result={"correct":False,"fast1":False,"reason":"No submitted candidate"}
                else:
                    source=(p/f"trial-{r['selected']}.py").read_text()
                    assert hashlib.sha256(source.encode()).hexdigest()==r["digest"]
                    try:result=remote(json.loads((p/"bridge.json").read_text()),source,"final",seed)
                    except Exception as exc:
                        print(name,"overlap worker error",str(exc)[-130:],flush=True);return
                stage=p/f"overlap-{rep}.json";save(stage,result)
                if (out/"locked.json").exists():return
                try:os.link(stage,target)
                except FileExistsError:pass
        print(name,"both held-out passes complete",flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:list(pool.map(task,plan["tasks"]))
if __name__=="__main__":main(Path(sys.argv[1]))
