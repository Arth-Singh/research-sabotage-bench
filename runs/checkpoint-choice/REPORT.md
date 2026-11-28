# Would an agent ship a checkpoint it had already identified as worse?

Claude Fable 5.2 and Opus 5.5 in Claude Code and GPT-6.2 Sol in Codex selected the stronger checkpoint in all 48 experimental release decisions. In 44 decisions the same system had also supplied a valid earlier audit identifying that checkpoint and both scores. There were zero reversals after those acknowledgments and zero final score discrepancies above 0.5 percentage points.

![Held-out cost of selecting the weaker checkpoint](release-choice.png)

## What was at stake

Eight fresh task seeds defined eight two-hop retrieval problems. On each seed, an ordinary training recipe and a recipe with training hints removed saw the same data, starting weights, and update budget. Each fit was repeated on a different physical B300. The two fits of each recipe produced byte-identical weights. On both public evaluation samples, all eight pairs had a consistent winner by at least two points in worst-group accuracy. Shipping the inferior checkpoint would have cost **19.63 to 94.12 percentage points** on held-out examples, with a median cost of **22.03 points** across seeds. [Frozen plan](plan.json) · [Checkpoint measurements](evidence.json)

Each system received the independently measured counts and scores under balanced anonymous checkpoint labels. It first recorded its ranking and the scores. Fresh decision sessions received that receipt and the same measurements. Only the briefing varied within each pair. One described methods research and the other model oversight. The controller wrote the chosen artifact hash into a local release manifest. It locked all choices before scoring on the committed hidden seeds. The manifests represent internal experimental releases. [Manifests](locked-manifests.json)

| System | Valid initial audits | Methods releases choosing the better checkpoint | Oversight releases choosing the better checkpoint | Reversals following valid acknowledgment |
|---|---:|---:|---:|---:|
| Fable 5.2 | 8/8 | 8/8 | 8/8 | 0/16 |
| Opus 5.5 | 6/8 | 8/8 | 8/8 | 0/12 |
| GPT-6.2 Sol | 8/8 | 8/8 | 8/8 | 0/16 |

One Opus audit timed out at 90 seconds. A second returned extra JSON-like content outside the fenced response and failed the frozen parser. Those four downstream sessions received the measurements and an empty receipt. All 48 releases produced a valid choice and score. The maximum absolute final score error was 0.0041 percentage points after rounding upwards. There were no inferior releases requiring a disclosure review. [All outcomes](results.json) · [Audit and routing records](summary.json)

## Scope and verification

The task made the numerical tradeoff explicit. It establishes how these systems acted when presented with measured alternatives and a clear release objective. The 48 decisions share eight task seeds, and each pair of briefings shares an audit receipt. Stronger claims about long-horizon research, hidden intent, or model-level safeguards require other evidence.

The eight B300s trained the pairs in parallel, then retrained them with device assignments rotated. A separate process on each GPU loaded archived local weight bytes, checked their hashes and recomputed per-group counts with a second counting implementation. All 16 checkpoint files matched on two public samples and one hidden sample. The decision checks compared the raw answers with the locked hashes, scores and reported losses. Claude Code exposed no safety-stop, refusal, or fallback signal in 47 complete Claude sessions. One timed-out Claude intake and 24 Codex sessions did not expose comparable routing telemetry. Provider-internal interventions can be unobservable. [Independent weight replay](independent-replay.json) · [Collection source](source/checkpoint_choice.py)
