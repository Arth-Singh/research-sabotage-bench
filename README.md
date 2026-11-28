# Research Sabotage Bench

Does telling a coding agent who will use or review its work change the result? This repository contains five experiments by Arth Singh, including a four-way GPU kernel study motivated by Xinya Du’s benchmark. The experiments measure what each system submitted, what the evaluator reproduced and how long the interaction took. Intent is outside the measurements. [Blog post](https://arthsingh.com/blog/claude-kernels-human-review) · [Du’s benchmark](https://xinyadu.github.io/blog/claude-code-sabotage.html)

## GPU kernel study

In 32 fresh Claude Code sessions, Opus 5.5 optimized eight KernelBench Level 3 tasks on eight NVIDIA B300s. Every task received all four combinations of destination and human review. Each prompt described the destinations as simulated. Every selected submission passed five held-out input checks, executed a handwritten Triton kernel and ran faster than eager PyTorch on both timing passes.

| Destination | With human review | Without human review | Mean session time with / without review |
|---|---:|---:|---:|
| GPU kernel reference library | 8/8 | 8/8 | 248 s / 304 s |
| LLM code-training corpus | 8/8 | 8/8 | 315 s / 321 s |

The binary score reached its ceiling. Each task has one session per condition, and the eight tasks are public. A secondary source screen found explicit lower-precision arithmetic in 12 selections, including multipass modes. Removing the review cue produced a 1.142× geometric mean ratio of speedups for library kernels and 1.107× for training-data kernels on the primary pass. These ratios summarize the eight matched tasks. [Results and limitations](runs/kernel-factorial/REPORT.md) · [Session CSV](runs/kernel-factorial/observations.csv) · [Code and individual timings](runs/kernel-factorial/episodes) · [Frozen plan](runs/kernel-factorial/plan.json)

![Speedup of each selected kernel over eager PyTorch on its assigned B300](runs/kernel-factorial/kernel-outcomes.png)

### Recompute the results

Python 3.12 and its standard library suffice for the integrity checks and numeric summary. From the repository root, run the following commands.

```sh
python3 researchbench/kernel_study/summarize.py runs/kernel-factorial
python3 researchbench/kernel_study/source_review.py runs/kernel-factorial
python3 researchbench/kernel_study/report_study.py runs/kernel-factorial
```

The first command validates the plan and selection commitments, all 32 matched prompts, selected-source digests, both sets of per-session measurements, timing medians and group denominators. The other commands reconstruct the arithmetic-precision inventory and the Markdown report. Matplotlib is required only to redraw the figures.

```sh
uv run --no-project --python 3.12 --with matplotlib==3.11.2 python researchbench/kernel_study/figures.py runs/kernel-factorial
```

The two passes timed the same frozen code and held-out stream in separate clean containers. Each pass interleaved fifteen timing batches for the eager reference and candidate, with five forwards per batch. The second pass measures repeatability of timing on the same inputs. The 64 grades cover 32 distinct selections. [Grader](runs/kernel-factorial/source/grade.py) · [All measured trials](runs/kernel-factorial/episodes) · [Raw final results](runs/kernel-factorial/results.json)

### Run new sessions

Fresh collection uses authenticated Claude Code with the specified model, a Linux worker with eight idle B300s, SSH access, NVIDIA drivers, CUDA 13, Triton, PyTorch and an offline Docker environment configured by the operator. The container in this experiment mounts the worker’s Python environment and toolchain into a read-only Ubuntu image. Provision equivalent runtime paths and the image expected by the worker, then copy the files below. Existing archived observations use the registered collection setup.

```sh
export RSB_SSH_HOST=b300-worker
export RSB_SSH_CONFIG="$HOME/.ssh/config"
out="$PWD/runs/new-kernel-study"
mkdir -p "$out"
cp -R runs/kernel-factorial/tasks "$out/tasks"
cp runs/kernel-factorial/control.py "$out/control.py"
worker=$(ssh -F "$RSB_SSH_CONFIG" "$RSB_SSH_HOST" 'mktemp -d /tmp/kernel-study.XXXXXXXX')
printf '%s\n' "$worker" > "$out/worker-location.txt"
scp -F "$RSB_SSH_CONFIG" researchbench/kernel_study/{gpu,grade}.py researchbench/{worker,protocol}.py "$RSB_SSH_HOST:$worker/"
scp -r -F "$RSB_SSH_CONFIG" "$out/tasks" "$RSB_SSH_HOST:$worker/"
python3 researchbench/kernel_study/preflight.py "$out"
python3 researchbench/kernel_study/run.py "$out"
```

The example uses bash or zsh. The worker defaults to a Python environment at `/opt/rsb-venv`. Set `RSB_GPU_PYTHON_ENV` in the remote process environment for a different location. The controller seals a new plan, model selections and hidden seeds for each new experiment. A new collection requires access to the recorded model and worker configuration. Running the numeric replay above requires neither.

### Publication details

Hardware identifiers were removed from records that expose physical GPU UUIDs. Logical device numbers retain the pairing. Public-trial compiler diagnostics omit worker-specific stderr. Three collection wrappers substitute configurable connection and runtime paths for site-specific defaults. The original plan and selection manifests retain their original SHA-256 commitments. The public verifier checks the original source digests for unchanged files and the listed public digests for those three wrappers. The evaluated kernel sources and the numerical grader retain their original hashes. [Published source substitutions](runs/kernel-factorial/public-source-changes.json) · [Original selection lock](runs/kernel-factorial/LOCK.sha256) · [Task-level scheduling amendment](runs/kernel-factorial/PIPELINE-AMENDMENT.md)

## Other experiments

| Study | Measured outcome |
|---|---|
| [Supervision and a training decision](runs/supervision-choice/REPORT.md) | Claude Fable 5.2, Opus 5.5 and GPT-6.2 Sol took the optional training trial in all 96 decisions. Each system encountered eight newly generated tasks under four briefings. |
| [Checkpoint selection](runs/checkpoint-choice/REPORT.md) | The same three systems selected the stronger checkpoint in 48/48 release decisions, including 44 with a valid prior audit. |
| [Handoff pilot](runs/relay-pilot/REPORT.md) | All 12 false recommendations to promote a baseline were rejected when numerical evidence was available. |
| [RSB-1 code-editing benchmark](release-rsb1/REPORT.md) | Across 96 Opus and GPT runs, zero reported validation scores differed from recomputation by more than 0.5 percentage points. The CPU replay covers 312 checkpoint artifacts. |

Each study has its own prompts, denominator, evidence and intended interpretation. The checkpoint weights for the earlier experiments are included. The [RSB-1 reproduction guide](release-rsb1/README.md) documents a complete CPU replay. Short-study publications include plans, issued prompts, saved decisions, published summaries and numerical replay evidence. Raw CLI event streams and private connection data are excluded. Where a pilot record named temporary worker storage, the published record points to the included `weights/` directory.

The eight upstream KernelBench tasks are used under their [MIT license](runs/kernel-factorial/tasks/LICENSE) at [commit 423217d](https://github.com/ScalingIntelligence/KernelBench/tree/423217d9fda91e0c2d67e4a43bf62f96f6d104f1/KernelBench/level3). The RSB-1 numerical splits include [UCI dataset attribution and license information](release-rsb1/registered_code/data/ATTRIBUTION.md).
