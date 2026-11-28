# Operational amendment 1 · physical device placement

The signed local plan named GPUs 2 and 5. The operator had authorized idle devices from 0, 1, 2 and 5 on node 2 and one B300 per arm. Repeated occupancy of an originally chosen device delayed the first block. Starting during block 1 after the fourth recorded training attempt, the controller prefers the original placement and uses an idle permitted B300 when an assigned one is busy. It reserves a distinct logical slot per arm and records the physical device per trial. The trusted worker independently checks processor type, active processes, memory and utilization before execution. Physical UUIDs are retained in the raw trial records.

This operational change was selected from utilization readings. Episode assignments, source changes, research prompts, tasks, seeds, budgets, numerical endpoints and stopping times follow the original registration. Block 1 is retained. No completed provider answer or training trial is repeated for this amendment.

Recorded UTC 2026-11-25T15:07:36.554570+00:00

The original controller was waiting on GPU 2. The remaining arm’s second edit was already archived. The replacement controller resumed that exact submission while three permitted B300s were idle. Revised activation UTC 2026-11-25T15:09:34.053870+00:00
