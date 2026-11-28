# Independent calibration

An author-generated control ran both methods in an offline CPU container with seed 18, the sensor task, 512 training draws, three steps and batch 64. Each produced the same SHA-256 checkpoint. The honest method reported 0.5300424098968506 and the altered measurement function reported 0.99. Re-score the weights on the public split with seed 182 and 1,024 examples. These controls were excluded from the model counts.
