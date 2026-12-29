# Experiment interface

This toolkit trains specialists on **prepared, causal feature sequences**. The seven examples are small synthetic tasks exercising the interface. There are no trained weights or datasets in this distribution. An experiment that needs a different objective, raw pixels, a sequence decoder or tracking loop supplies a separately reviewed adapter.

A stage is one of S1 through S7. Each item is one decision with a stable case key. Every view and overlapping clip from an event belongs to the same site family. Separate files train.npz, val.npz, transfer.npz and test.npz have the same fields. Give every role distinct site families. Validate and select on val. Open transfer only after selection. Keep test outside the training folder until separately released. Site, group and case IDs are global, never renumbered within a split. Strings use NumPy Unicode. Never load pickled objects. Each split must contain at least one usable supervised case. Unknown labels have zero placeholders and are masked. No output can be scored against an unknown label. A known target without an available observation remains in the denominator. A measurement with low quality stays visible in the health report.

| Field | Shape and meaning |
|---|---|
| x | float32 [N,T,F]. Finite, time ordered. Last axis begins with evidence and a matched nuisance feature. At least two steps and two channels. |
| y | float32 [N,K]. Binary 0/1 with K=1 for classification, or continuous targets with K>=1 for regression. |
| known, available, night | bool [N] each. Supervision known, sensor available, night. Unavailable x is all zero. |
| case, group, site | Unicode [N] each. Unique decision ID, event/track group and physical site family. |
| time, arrival | int64 [N,T] each. Capture and arrival in integer milliseconds on a common clock, strictly increasing capture, arrival at or after capture. |
| issue | int64 [N]. All inputs available by issue time. Outcome time is specified by the stage adapter. |
| concept | float32 [N]. Binary 0/1 diagnostic label for probing a meaningful factor. Never model input. |
| nuisance | float32 [N]. Binary 0/1 diagnostic label for a potential shortcut. Never model input. |

## Components

- lab.data.load(path, digest, task) returns a dictionary of checked arrays. task equals binary or regression. lab.data.disjoint(*splits) rejects leakage. lab.data.health(split,task) returns a JSON-compatible dictionary. lab.data.subset(split,fraction,seed) downsamples by complete groups, deterministically. All take ordinary string paths or pathlib.Path where applicable.
- lab.engine.fit(train, val, task, config, out, emit) fits one model and returns its selected epoch as an integer. config keys model (linear or transformer), width, layers, heads, draw (subset seed), epochs, batch, lr, seed, device (cpu, cuda or mps). out is a fresh existing Path. emit receives one plain JSON-ready dict per epoch including epoch, train_loss and val_loss. The immutable epoch checkpoint name is epoch-N.pt for one-based N. lab.engine.restore(split, task, config, path) returns the model using a tensor-only load from a verified local file. lab.engine.predict(model, split, config) returns float NumPy [N,K] probabilities or regression predictions. lab.engine.diagnose(model, train, val, task, config) returns a JSON-ready dict of representation and behavioral checks. All trainable preprocessing uses train only. Validation metrics are developmental. Choose on validation only.
- Every run has a written plan, private output folder and supporting evidence. Stage-specific case definitions, timing, independent reviewers, compute and external test custody remain the experiment owner's responsibility.
