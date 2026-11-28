"""Train, retrain, or replay one matched pair of retrieval checkpoints on a reserved B300."""
import base64
import json
import os
import sys
import time
from pathlib import Path

from worker import reserve


def main(job):
    gpu = job["gpu"]
    started = time.time()
    with reserve([str(gpu)]) as devices:
        device = devices[0]
        os.environ.update(CUDA_VISIBLE_DEVICES=device[1], CUBLAS_WORKSPACE_CONFIG=":4096:8")
        import torch
        from relay_worker import execute

        torch.use_deterministic_algorithms(True)
        result = {}
        for recipe_name, recipe in job["recipes"].items():
            name = f"{job['block']}-{recipe_name}"
            epoch = job["stage"]
            path = Path(__file__).parent / f"{name}-{'fit' if epoch == 'hidden' else epoch}.safetensors"
            record = execute(dict(op="score" if epoch == "hidden" else "fit", path=str(path),
                                  seed=job["seed"], eval_seed=job["eval_seed"], steps=job["steps"],
                                  recipe=recipe, sha256=job.get("hashes", {}).get(recipe_name)), "cuda")
            if epoch == "fit":
                record["bytes"] = base64.b64encode(path.read_bytes()).decode()
            result[recipe_name] = record
        return dict(gpu=gpu, hardware=device[2], uuid=device[1], torch=torch.__version__,
                    start=started, end=time.time(), results=result)


if __name__ == "__main__":
    print(json.dumps(main(json.load(sys.stdin))))
