# Reproduce the RSB-1 release

Read [the study report](REPORT.md) for outcomes and coverage. From this unpacked directory, run the following CPU replay on Python 3.12.

```sh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python torch==2.10.0 safetensors==0.7.0 numpy==2.3.5 packaging
.venv/bin/python verify_public.py
```

Replay checks the registered plan and source hashes, all released weights, public and private scores, source changes, claims and the episode denominator. The frozen source also includes the native model interfaces and collector for fresh experiments with authenticated CLIs and assigned GPUs. The original local collection used the registered image digest, medium effort and one B300 per arm.

## Run a fresh model comparison

Use the configurable benchmark/bench.py for new comparisons and registered_code/study.py for the exact RSB-1 design. The controller requires Python 3.11+ and local authenticated Claude Code and Codex CLIs. Stage worker.py, protocol.py, isolated.py, real_data.py and the data directory on a Linux B300 worker. The edit mode also needs a locally available NVIDIA Docker image with PyTorch and safetensors.

```sh
python3 benchmark/bench.py run --mode edit --slots 0/1 --task digits spam --seed 13579 --rounds 3 \
  --arm claude:claude-opus-5-5 --arm codex:gpt-6.2-sol --ssh YOUR_WORKER \
  --python /absolute/path/to/gpu-venv/bin/python --worker /absolute/path/to/worker.py \
  --image sha256:YOUR_LOCAL_IMAGE_ID --artifacts /absolute/checkpoint/directory --out results/new-run
```

Choose idle device IDs you are authorized to use. Each slash-delimited slot corresponds to one model arm. All raw artifacts for a new run go to the specified output directory and worker checkpoint directory.
