import concurrent.futures
from pathlib import Path
import sys
import os

from bridge import remote,save

def main(out):
    def one(it):
        i,f=it
        cfg=dict(host=os.environ.get("RSB_SSH_HOST","b300-worker"),ssh_config=str(Path(os.environ.get("RSB_SSH_CONFIG","~/.ssh/config")).expanduser()),remote=(out/'worker-location.txt').read_text().strip(),gpu=i,task=f.name)
        try:r=remote(cfg,(out/'control.py').read_text(),"public",43500+i)
        except Exception as e:r={'error':str(e)}
        save(out/('preflight-'+f.stem+'.json'),r)
        print(f.name,r.get('correct'),r.get('custom'),str(r.get('reason',r.get('error','')))[-450:],r.get('detail','')[-220:],flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:list(pool.map(one,enumerate(sorted((out/'tasks').glob('*.py')))))
if __name__=="__main__":main(Path(sys.argv[1]))
