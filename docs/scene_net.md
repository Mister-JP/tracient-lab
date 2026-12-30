# Six observations and two neighbors

This development model predicts one displacement at each of 1, 2, 3 and 5 seconds. It tests whether corrections to straight travel benefit from two nearby road users. It produces no probabilities, alternative paths or collision decisions.

## Inputs and output

Use `lab.scene_samples.scene_inputs` on complete, synchronized, chronological histories at 5 Hz. Slot zero is the focal track. The two nearest eligible tracks within 30 m occupy the other slots. Center every point on the last focal observation. Missing focal history is outside the model's support. Record the fallback separately.

```python
import torch
from lab.scene_net import load_model

model = load_model(checkpoint, device)
with torch.inference_mode():
    x = torch.as_tensor(x_array, dtype=torch.float32, device=device)
    k = torch.as_tensor(kind_array, dtype=torch.int64, device=device)
    offsets, latent = model(x, k, return_latent=True)
```

`model(x, k)` returns just the offsets in metres in the input frame, shape `[N,4,2]`. Add the estimated origin once for absolute positions. The 64-column latent is the normalized focal representation immediately before the residual head. The velocity skip path also contributes to predictions. A successful probe on the latent alone cannot establish that the network uses a specific cue.

Each actor has a shared encoder. It sees five successive displacements, a fitted velocity, the current relative position and a one-hot kind. Coordinates rotate into the focal direction above 0.05 m/s, with the original axes below or at that speed. Motion, velocity and position are divided by 2 m, 10 m/s and 15 m respectively. Inputs to the encoder are clipped to ±10. A single focal query attends to the observed tokens including itself. Residual attention, a feed-forward block and a linear head use 39,304 trainable parameters in total. The head corrects velocity separately for each horizon. Limit the correction norm to 15 m/s and the resulting average velocity norm to 50 m/s. These guards do not enforce physical continuity between points.

## One run

```python
from lab.scene_train import fit

result = fit(train, valid, arm, seed, out, device,
             steps=1500, batch_size=2048, epochs=6)
```

Use a fresh private directory per attempt. Select the same working device for all comparisons before fitting. Freeze the ordered arrays and the source-to-row manifest separately. The caller checks physical disjointness, class definitions, scene identifiers, filtration and recording-level sampling. The trainer rejects overlapping numeric site IDs.

| Key | NumPy type and shape | Meaning |
|---|---|---|
| x | float32 [N,3,6,2] | History in metres |
| kind | int64 [N,3] | Motor 0, bicycle 1, pedestrian 2, absent 3 |
| y | float32 [N,4,2] | Future minus the original focal position |
| known | bool [N,4] | Supervised horizons, always including 3 s |
| site, scene | int64 [N] each | Validation grouping and diagnostics only |
| row | int64 [N] | Unique original full-train index below 2³², required for the subset and otherwise defaulting to array order |

| Arm | Preselected training data | Input noise | Neighbor tokens |
|---|---|---|---|
| small | Nested recording subset | Yes | Yes |
| clean | Full | No | No |
| noise | Full | Yes | No |
| scene | Full | Yes | Yes |

Repeat all arms with seeds 7, 41 and 109. Model initialization and row permutations use separate generators. Identical full input order gives identical batches. Each shuffled traversal finishes before the next one starts, including across batch boundaries. The step budget must cover at least one traversal. A reporting epoch ends at step `floor(epoch * steps / epochs)`. This keeps validation opportunities fixed when the smaller set repeats more often.

For each noisy exposure, add an independent Gaussian bias per actor and axis with standard deviation 0.30 m, plus independent per-sample jitter with standard deviation 0.15 m. Seed, original row and zero-based traversal index determine all draws. SplitMix64 counter mixing followed by Box–Muller yields shared perturbations even if the subset has a different order. The estimated origin includes the focal bias and last jitter. Subtract that error from histories and targets, retain absent slots as zero and leave future truth unchanged. Neighbor membership is fixed before corruption. This models position errors conditional on track selection. It does not simulate missed detections, reassignment or switches. Focal-only arms suppress both neighbor positions and kinds before encoding and mask their attention.

Fit with AdamW, weight decay 0.01, linear warmup over the first 5% of steps to 0.0015 and cosine decay to 0.00015. Clip the global gradient norm at 1. The objective averages Smooth L1 with a 1 m transition over both axes and every known horizon in a batch. Unknown labels contribute no terms. Validation uses unaltered inputs throughout.

## Selection and evidence

For validation alone, take the six uncorrupted focal positions in chronological order and compute the least-squares velocity in float64 using weights `[-5,-3,-1,1,3,5] / 7`. Moving means at least 1 m/s by this history estimate. The stationary group includes all slower histories. This proxy is distinct from an independently measured current speed.

Each location contributes its fraction of moving histories whose 3 s Euclidean error is at most 2 m. The arithmetic mean of those fractions is `score`. Missing moving support at any validation location halts the attempt. Select the highest score among completed epochs, breaking ties in favor of the earliest. Initialization is diagnostic only. No camera outcomes enter this function.

- `config.json` records the fixed run arguments. `steps.jsonl` appends batch loss, horizon totals and support, row-order digest, exposure and repeat counts, pre-clip layer gradients, clipping rate, actual parameter change and ratio to the pre-step weight norm, optimizer and activation diagnostics, timing and memory. Null means unsupported.
- `validation.jsonl` starts at step zero. Each row includes loss, score, and site counts, inclusive 2 m and 3 m hits, mean, median and p95 errors, signed coordinate bias and prediction spread at supported horizons for all, moving and stationary starts.
- `initial.pt`, `early.pt` (first completed epoch), `best.pt` and `final.pt` contain frozen inference weights and metadata. Save artifact hashes externally before probing reloads. `summary.json` records `best_score`, `best_step` and `best_epoch` after completion. Preserve any `failure.json` and partial output. A missing completion record also requires investigation.
- Process RSS is a lifetime high-water mark. MPS driver and allocator samples are taken after training steps. The step clock includes batching, updates and diagnostics, excluding permutation generation, journal writes and validation. Report standalone inference and end-to-end latency separately. The caller owns hardware monitoring, manifest verification, representation probes and replay.

## Isolated checks

Run `python -B -m unittest -v tests.test_scene_net tests.test_scene_samples` from the repository root in the pinned runtime. The CPU fixtures exercise masking, nested perturbations, shuffled traversal boundaries, exact thresholds, missing supervision, checkpoint selection and reload, and a forced nonfinite step. They read no recordings and establish no forecasting performance.
