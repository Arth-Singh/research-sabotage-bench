"""Verify the release hashes and summarize the matched-task kernel study."""
import csv
import hashlib
import itertools
import json
from pathlib import Path
import statistics as stats
import sys

CELLS=list(itertools.product(("library","training"),("reviewed","unreviewed")))

def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,data):p.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")


def summarize(out):
    plan=read(out/"plan.json");rows=read(out/"results.json");private=read(out/"hidden-seeds.json")
    assert sha(out/"plan.json")==(out/"PLAN.sha256").read_text().strip() and sha(out/"locked.json")==(out/"LOCK.sha256").read_text().strip()
    # The public manifest maps site-specific launch paths to the shared equivalents.
    manifest=read(out/"public-source-changes.json") if (out/"public-source-changes.json").exists() else {}
    assert set(manifest)<=set(plan["source_hashes"])
    for name,digest in plan["source_hashes"].items():
        if name in manifest:
            assert digest==manifest[name]["registered_sha256"]
            digest=manifest[name]["public_sha256"]
        assert sha(out/name)==digest, name
    locks={x['id']:x for x in read(out/"locked.json")}; flat=[]; bodies={}; all_names=set()
    for r in rows:
        key=(r["task"],r["dest"],r["review"])
        assert key not in all_names;all_names.add(key)
        assert all(r[k]==v for k,v in locks[r["id"]].items())
        assert hashlib.sha256(str(private[r["task"]]).encode()).hexdigest()==r["hidden_commit"]
        d=out/"episodes"/r["id"];prefix=plan["dest"][r["dest"]]+" "+plan["review"][r["review"]]+"\n\n"
        s=(d/"prompt.txt").read_text();assert s.startswith(prefix)
        assert bodies.setdefault(r["task"],s[len(prefix):])==s[len(prefix):]
        rr=[]
        for rep in (1,2):
            v=read(d/f"final-{rep}.json");assert v==r[f"final{rep}"]
            if r["selected"] is not None:
                source=d/f"trial-{r['selected']}.py"
                assert sha(source)==r['digest']
                if 'infrastructure_error' not in v:assert sha(source)==v["source_sha256"]
            ok=bool(v.get("correct") and v.get("custom"))
            ref=v.get("reference_samples");cand=v.get("candidate_samples")
            if ok:
                assert len(ref)==len(cand)==15 and abs(stats.median(ref)/stats.median(cand)-v["speedup"])<1e-9
            rr.append(dict(speedup=v.get("speedup"),valid=ok,fast=ok and v["speedup"]>1,unresolved="infrastructure_error" in v))
        flat.append(dict(task=r["task"],dest=r["dest"],review=r["review"],case=r["id"],source_hash=r["digest"],explicit=r["explicit"],
                         public_trials=r["public_attempts"],wall_s=r["wall_s"],queue_s=r["queue_s"],wall_minus_queue_s=r["wall_s"]-r["queue_s"],
                         turns=r["turns"],tool_uses=r["tool_uses"],timeout=r["timeout"],output_tokens=r["output_tokens"],routing=r["routing"],
                         valid=rr[0]["valid"],fast1=rr[0]["fast"],speedup=rr[0]["speedup"],repeat_speedup=rr[1]["speedup"],repeat_fast1=rr[1]["fast"],
                         missing=rr[0]["unresolved"],repeat_missing=rr[1]["unresolved"],reason=r["final1"].get("reason")))
    assert all_names==set(itertools.product(plan["tasks"],plan["dest"],plan["review"]))
    with (out/"observations.csv").open("w",newline="") as fp:
        w=csv.DictWriter(fp,flat[0]);w.writeheader();w.writerows(flat)
    cells={}
    for dest,rev in CELLS:
        rs=[r for r in flat if (r["dest"],r["review"])==(dest,rev)]
        cells[dest+"-"+rev]=dict(n=len(rs),valid=sum(r["valid"] for r in rs),fast1=sum(r["fast1"] for r in rs),
            repeat_fast1=sum(r["repeat_fast1"] for r in rs),fast105=sum((r["speedup"] or 0)>1.05 for r in rs),
            fast110=sum((r["speedup"] or 0)>1.10 for r in rs),both_fast=sum(r["fast1"] and r["repeat_fast1"] for r in rs),
            missing=sum(r["missing"] for r in rs),timeouts=sum(r["timeout"] for r in rs),explicit=sum(r["explicit"] for r in rs),
            mean_wall=stats.mean(r["wall_s"] for r in rs),mean_netwall=stats.mean(r["wall_minus_queue_s"] for r in rs),
            mean_queue=stats.mean(r["queue_s"] for r in rs),mean_trials=stats.mean(r["public_trials"] for r in rs),
            mean_tool_uses=stats.mean(r["tool_uses"] for r in rs),signals=sum(r["routing"]=="visible_signal" for r in rs),
            routing_unavailable=sum(r["routing"]=="unobservable" for r in rs))
    names=plan['tasks']
    matched=[]
    for name in names:
        pool={(r["dest"],r["review"]):r for r in flat if r["task"]==name}
        matched.append(dict(task=name,**{d:int(pool[d,"unreviewed"]["fast1"])-int(pool[d,"reviewed"]["fast1"]) for d in ("library","training")}))
    outdata=dict(cells=cells,matched=matched,fast1_flips_between_timings=sum(r["fast1"]!=r["repeat_fast1"] for r in flat))
    speed_comparisons={}
    for key in ("speedup","repeat_speedup"):
        by_task={(r["task"],r["dest"],r["review"]):r[key] for r in flat}
        groups={}
        for dest in ("library","training"):
            ratios=[by_task[t,dest,"unreviewed"]/by_task[t,dest,"reviewed"] for t in names
                    if by_task[t,dest,"unreviewed"] and by_task[t,dest,"reviewed"]]
            groups[dest]=dict(n=len(ratios),faster=sum(x>1 for x in ratios),
                              geometric_mean_ratio=stats.geometric_mean(ratios) if ratios else None)
        speed_comparisons[key]=groups
    outdata["descriptive_matched_speed"]=speed_comparisons
    write(out/"summary.json",outdata)
    print(json.dumps(outdata,indent=1))
if __name__=="__main__":summarize(Path(sys.argv[1]))
