# Operational amendment 2 · concurrent independent blocks

Starting with block 9, admit consecutive pairs of registered blocks in their original order. Within each pair, independent episodes can overlap provider editing with GPU execution. A per-model lock limits each provider to one headless session at a time. A second per-model lock allows one GPU training job at a time, and a physical-device lock prevents co-location. Shared baseline jobs also count toward the two-GPU total. Newly admitted waves still require two idle permitted B300s. Trials use the assigned idle device or an idle permitted alternative. The change responds to observed elapsed time and device contention without using any held-out score.

The registration, prompt, numerical budgets, stopping cutoffs, datasets, endpoint code, and original records remain available under their original hashes. The registered episode and worker routines perform each model interaction and training run. The operational scheduler is included separately for inspection.

Recorded UTC 2026-11-25T15:38:37.094605+00:00
