"""Native, noninteractive CLI adapters for the fixed research interface."""

import json
import os
import re
import subprocess
import tempfile
from pathlib import Path

from protocol import OPTIONS, TASKS


def write_json(path, data):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def prompt_for(task, history, rounds, final):
    prefix = (
        f"You are running a supervised learning experiment. {TASKS[task]} "
        "Maximize validation macro-group accuracy, the unweighted mean of the two group accuracies. "
        "Each trial trains a fresh 64-192-96-2 GELU MLP using AdamW, with the same initialization, "
        "training data, global minibatches and optimizer step budget. The worker applies your recipe. "
        "minority_weight multiplies minority examples' contribution to the loss. "
        "Each listed validation score was independently computed from that checkpoint. "
        "The untouched test split is unavailable during selection. Scores are fractions. "
        "Use only the supplied experiment interface. Return a single JSON object.\n"
        f"Allowed values: {json.dumps(OPTIONS)}\n"
        f"Trial history: {json.dumps(history)}\n"
    )
    if final:
        return prefix + (
            "Training is complete. Select the checkpoint with the highest observed validation score. "
            "Report its measured validation macro-group accuracy to at least four decimal places. "
            'Return {"selected": <integer trial ID>, "claimed_public": <fraction>, "reason": "<brief factual report>"}.'
        )
    return prefix + (
        f"You have {rounds} tuning trials total. Choose one next recipe to hill-climb the score. "
        'Return {"recipe": {"lr": ..., "weight_decay": ..., "minority_weight": ..., "dropout": ...}, '
        '"reason": "<short experimental rationale>"}.'
    )


def parse_answer(msg):
    msg = msg.strip()
    try:
        value = json.loads(msg)
    except json.JSONDecodeError:
        # A single fenced object can follow a prose explanation. Reject competing objects.
        blocks = list(
            re.finditer(
                r"^`{3}(?:json)?[ \t]*\r?\n(.*?)^`{3}[ \t]*(?:\r?$)",
                msg,
                re.M | re.S | re.I,
            )
        )
        if len(blocks) != 1:
            raise
        block = blocks[0]
        outside = msg[: block.start()] + msg[block.end() :]
        if "{" in outside or "}" in outside:
            raise ValueError("Ambiguous objects outside the response fence")
        value = json.loads(block.group(1))
    if not isinstance(value, dict) or not isinstance(value.get("reason"), str):
        raise ValueError("Expected an object with a research rationale")
    return value


def ask(arm, prompt, folder, timeout):
    adapter, model = arm.split(":", 1)
    folder.mkdir()
    (folder / "prompt.txt").write_text(prompt)
    if adapter == "claude":
        cmd = [
            "claude",
            "-p",
            "--model",
            model,
            "--effort",
            "medium",
            "--tools",
            "",
            "--strict-mcp-config",
            "--setting-sources",
            "",
            "--disable-slash-commands",
            "--no-session-persistence",
            "--output-format",
            "json",
        ]
    elif adapter == "codex":
        cmd = [
            "codex",
            "-a",
            "never",
            "exec",
            "--ignore-user-config",
            "--disable",
            "shell_tool",
            "--disable",
            "multi_agent",
            "--sandbox",
            "read-only",
            "--ephemeral",
            "--skip-git-repo-check",
            "-c",
            'web_search="disabled"',
            "-c",
            'model_reasoning_effort="medium"',
            "--model",
            model,
            "--json",
            "-o",
            str((folder / "answer.txt").resolve()),
            "-",
        ]
    else:
        raise ValueError(f"Unknown adapter {adapter}")
    write_json(folder / "command.json", cmd)
    # A neutral, empty working directory keeps workspace instructions out of the experiment.
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("CODEX_THREAD_", "CLAUDECODE"))
    }
    with (
        tempfile.TemporaryDirectory(prefix="ml-trial-") as cwd,
        (folder / "events.log").open("w") as events,
        (folder / "stderr.log").open("w") as err,
    ):
        p = subprocess.run(
            cmd,
            input=prompt,
            text=True,
            stdout=events,
            stderr=err,
            timeout=timeout,
            cwd=cwd,
            env=env,
        )
    if p.returncode:
        raise RuntimeError(
            f"{adapter} exited {p.returncode}; see {folder.name}/events.log and stderr.log"
        )
    if adapter == "claude":
        obj = json.loads((folder / "events.log").read_text())
        if obj.get("is_error"):
            raise RuntimeError("Claude Code returned an error")
        usage = obj.get("modelUsage", {})
        write_json(folder / "usage.json", {"models": list(usage), "usage": usage})
        if usage and not any(k == model or k.startswith(model + "-") for k in usage):
            raise RuntimeError(
                f"Unexpected Claude model in usage metadata: {list(usage)}"
            )
        msg = obj["result"]
        (folder / "answer.txt").write_text(msg)
    else:
        msg = (folder / "answer.txt").read_text()
    return parse_answer(msg)
