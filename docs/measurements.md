# What the learning window measures

## One decision at a time

Each input is a history ending at the issue time. Only `x` enters the predictor. A validation case with a known target and missing observation contributes zero hits. An unknown outcome contributes to coverage reporting but cannot be scored. Every saved prediction file contains the original roster, known mask, availability, site, group and timestamps. Ignore placeholder zeros wherever a mask is false.

For example, a system makes three calls on four known cases and gets two correct. Its full score is 2/4, conditional accuracy is 2/3 and coverage is 3/4. The supervised loss sees only the three usable examples. Counting the missing case as an easy negative would reward failure.

The seven generated tasks use eight samples at 5 Hz. They deliberately share tiny group sizes and contain missing labels and sensor gaps. The synthetic label called concept is the sign of a latent input and may only be a weak clue for a particular exercise. A separate random factor supplies the nuisance label. All synthetic splits come from the same generator. Different synthetic identifiers cannot demonstrate true transfer to new locations.

## Training size and selection

The last observation in the generated examples is captured 50 ms before the decision. Its arrival is 30 ms before the decision. S3 targets the decision time. S6 targets exactly three seconds after the decision. Each prediction head sees only the eight earlier captures.

Whole groups enter a seeded permutation. Each fraction takes a prefix rounded up. Equal counts retain the largest fraction. Data and model seeds are paired, so the seed range at partial sizes includes membership variation. The full training split is fixed. Validation stays the same across all cells.

Trainable parameters start from scratch. The linear model sees the entire standardized history flattened. Each transformer projects observations, adds learned time positions, attends within the already available history and uses the last token for one output. There is no per-token prediction of earlier instants. The decision can use every input up to issue time. A raw-data adapter must prove that offline preprocessing and cached features never include any later evidence.

Standardization uses only known and available training rows, with population standard deviation floored at 0.000001. Fitting uses Adam, fixed learning rate, float32, no clipping, dropout or learning rate schedule. Every epoch shuffles usable training rows. The loss is binary cross entropy on logits, or mean squared error averaged over vector components. Training loss averages pre-update batches weighted by case count. Validation uses the completed epoch. Nonfinite tensors and missing gradients stop the run.

Select the earliest minimum validation loss within each trial. Compare full-data models on mean selected loss across all declared seeds. An exact tie favors the smaller width, with zero representing linear. There is no early pruning. Checkpoint and model selection make validation optimistic. Only evaluate the frozen set of seeds on the separate exam. Report the mean of their individual scores. This is not an ensemble prediction.

## Reading a result

- Binary calls use probability at least 0.5. Positive and negative recall include known missing examples of that class. The confusion counts on observed rows sit beside missing positives and negatives. Precision is conditional on making the class call. F1 uses those same counts. Calibration bins have width 0.2, left inclusive, with 1 in the final bin. Brier error and mistakes at probabilities at most 0.1 or at least 0.9 use calls only.
- Vector hits use Euclidean distance at or below the recipe tolerance. Signed bias is prediction minus target by component. Median, 95th percentile and root mean square distance use called cases. These differ from the per-component training objective.
- Every non-linear trial is paired to the linear one at the same seed and fraction. Gain is a change in hit rate. Both missing counts as unchanged on a known case. Report wins and losses and the equal-group mean. The exploratory interval resamples whole known groups with replacement 500 times using seed 17. It ignores common sites and selection. It cannot establish a deployment guarantee or substitute for site-level uncertainty.
- A blank metric has no supported estimate. Inspect sites, lighting and independent event counts before interpreting any change. A high overall score may hide missing night coverage. Sufficient data, reliable labels, domain shift and acceptable performance need separate evidence.

## Inspect the model

Each epoch records parameter count, steps, throughput, learning rate, batch gradient norms averaged per block, relative net parameter movement and activations on up to 64 usable rows of the first validation batch. Relative movement is the norm of the epoch's net parameter change divided by the initial norm of that epoch. Zero starting norm yields no ratio. Check for a frozen block, abrupt loss of variance or runaway updates before inferring useful learning.

At initialization, first epoch, selected epoch and final epoch, the frozen model sees the first 256 usable examples per split at most. IDs are preserved. This bounded sample can be unrepresentative. Inspect it before drawing conclusions.

1. Fit a simple linear readout to recover the concept and the nuisance factor from training representations. Compare validation accuracy with a shared shuffled-label control and the standardized input. Ridge penalty is one with a free intercept. A missing class on either side suppresses the readout score.
2. Inspect the centered singular spectrum. Effective rank is the exponential of the entropy of normalized positive singular values. It is undefined at zero spectral mass. A low rank can reflect a simple useful representation or collapse.
3. Compare centered Gram matrices using linear centered kernel alignment. The same validation rows are compared to initialization and, for features immediately before the head at selected checkpoints, to the first seed at that fraction and width. For linear this is the standardized input. For transformers it is the last block's final token. Similarity cannot tell if the representation is correct.
4. Inspect Euclidean nearest neighbours from training for the last representation before the head. Replace the intended and comparison channels separately by their training means. Check loss changes and output changes. The mask can itself be unrealistic. A recoverable concept can still be ignored by the prediction head.

## Timing and verification

The selected checkpoint gets a warmup and up to 32 single-case inference measurements including host output transfer. Small-sample tails are descriptive. Process peak memory accumulates across successive trials. CUDA reports process peak allocations and MPS reports current allocations when selected. Model bytes include tensors and buffers. No timing claim covers decoding, camera queues, real-time delivery or a complete pipeline.

Keep the external digest, source revision, input approvals, events, checkpoints, probe files, predictions, runtime and study notes together. Use the versioned tests for independent counts. There is no operational pass/fail threshold embedded in a toy example. Every additional domain-specific metric, latency budget and ground truth audit belongs to the reviewed study and must be verified before a claim is made.
