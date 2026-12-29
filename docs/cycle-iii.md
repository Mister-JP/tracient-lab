# Cycle III · Can performance survive a change of intersection?

[Lab](../README.md) · [Implemented replays and CPU fixtures](replay.md) · [Seven specialist challenges](specialization.md) · [Prior coverage](coverage.md) · [Pilot contracts](sample-transfer.md) · [Learning evidence](learning.md)

A person disappears behind a truck. Before an alert can help, the system must recover the right person, measure how everyone is moving, anticipate a conflict and send the warning on time. The decisive comparison follows that same encounter from the first image through delivery. Each specialist must earn its cost in that chain.

**This is a design.** The current software supports sequence experiments and bounded diagnostics. The tables below describe work to build and verify. The private study record holds data permissions, exact targets, assignments, approved packages and launch decisions.

## Eleven decisions

The coordinator schedules one bounded assignment at a time. Begin with the first three specialists together, prioritizing contested identities. Survey missing evidence for every specialist from the start. A05 through A08 are controls to put in place **before the first fit** and reuse throughout development. A08 also covers changes made at A01.

| Phase | Question | Deliverable that advances the work |
|---|---|---|
| A01 | Can we reproduce the starting point? | Read-only map of revisions, rights, code, tests, claims and gaps. Separately review a clean integration base and reconcile it with the remote before implementation. |
| A02 | Which data would change the decision? | Catalogue every stage by physical target, independent examples, conditions, terms, storage and missing slices. Identify reserved families from metadata first. Route any sample opening through A03. |
| A03 | Can the sites stay independent? | Lock roles and access before inspection. Audit only released development samples. Verify timing, geometry, labels, negatives, overlap, duplicates and measurement error. Return to A02 for missing evidence. |
| A04 | What candidate could beat the strongest alternative? | Define inputs available by the deadline, outputs, uncertainty, controls, training objective, comparison budget, concrete failure cases and downstream gain for each specialist. |
| A05 | Is the data enough for the model? | Plan nested data and capacity comparisons, precision calculations and resource limits. Measure learning curves after clearance. Add examples where they change the decision. |
| A06 | What evidence does the model use? | Instrument the live learning window and failure ledger, validate diagnostics on known answers and define interventions before fitting. |
| A07 | Can it run on time? | Verify output parity, bounded queues, overload behaviour and timing from capture to delivery under realistic sustained load. |
| A08 | Can another engineer break or reproduce it? | Two independent full reviews plus the study review process below. Freeze code, split, checks, run instructions, resource envelope and all decision rules before execution. |
| A09 | Which specialists transfer? | Train the reviewed matrix, diagnose failures on development sites and repeat with reviewed revisions. Freeze eligible specialists and evaluate once on reserved specialist sites. |
| A10 | Does the system improve? | Replay raw streams in arrival order at development sites. Attribute changes to one component at a time, then measure interactions, false alarms, missed conflicts and warning lead. |
| A11 | Is the complete system ready for a final evaluation? | Lock the assembly and run its separate sealed system exam. Deliver a reproducible package and a fixture-tested handoff only on a pass. Stop before Virginia. |

## The performance standard

Start every iteration with the strongest reproducible baseline that uses the same information by the same deadline. Include the prior winner and a cheap control. Keep scratch, external pretraining and teacher-assisted results separate. Give each family a fair tuning budget and record every attempt.

1. **Find the largest recoverable loss.** Count missed cases by first failure and severity. On development data, replace a single imperfect input with independently verified evidence to estimate how much downstream performance might improve. Label this diagnostic clearly. Repeat with paired replacements if stages interact.
2. **Compete on the difficult cases.** Set a meaningful minimum change, an ambitious stretch target and an acceptable regression budget for every protected slice before opening results. Enter a genuinely different approach alongside the best incremental fix. Predict where each will lose.
3. **Make the gain survive.** Reproduce it across seeds and new development sites. Match deadlines, exposure and coverage. Remove the proposed mechanism, challenge the strongest alternative explanation, then measure the effect on the next stage. Inspect surprising wins as carefully as losses.
4. **Spend the remaining budget on the largest unresolved gap.** A small win leaves an open question. Carry the stable winner forward, rank the next attacks by recoverable errors per unit of compute, and pursue them within the approved search. Stop on a declared plateau, an exhausted budget, evidence of harm or a missing prerequisite. Record what would justify another attempt. A gate is a minimum standard, never the optimization target.

## Build once and measure every attempt

| Existing starting point | What to verify or build in reviewed changes |
|---|---|
| [Input contract](contract.md), `lab/data.py`, `traffic_data.py` and the pilot adapters | Versioned source adapters with units, body points, clocks, camera calibration, visibility, availability, uncertainty, missing reasons and provenance. Reuse contracts where they match. |
| `lab/plan.py`, `engine.py`, `experiment.py`, `records.py` and `device.py` | Thin per-study plans over shared training, deterministic resumes, device policies and immutable run receipts. Separate prediction from privileged scoring. Test all data paths including caches. |
| `lab/probes.py`, `inspectors.py`, `challenges.py`, `health.py`, `metrics.py` and `window.html` | Extend sequence diagnostics to each input type. Give reviewers matched cases, denominators and links to evidence. Include failed runs. |
| `lab/benchmark.py`, `transfer.py` and `tests/` | Distinguish replay on recorded tracks from a complete streaming replay. Add independent metric checks, integration fixtures, deadline stress tests and a prediction-only executable with no label access. |

Design one command per frozen attempt and a manifest-driven comparison over approved attempts. Use fresh destinations, fail closed on unknown versions and never resume against changed inputs. Record commit, environment, device, seeds, data and split fingerprints, model settings, update count, costs, checkpoints, outputs and reason for stopping. Keep raw data, logs and weights outside public source. Surface pending, failed and stopped runs alongside completed ones.

## Data, capacity and learning

- Count separate places, encounters and physical events after deduplication. Keep related views, sessions, actors, derived data and teacher inputs together. Split geographically before generating windows. Separate training, tuning, development transfer, specialist exam, system exam and final benchmark. A site used for diagnosis is development evidence thereafter.
- **The Cycle III scale schedule is 10%, 25%, 50%, 100% of whole training groups.** This follows the mandatory learning window and takes precedence over earlier illustrative grids, including the 75% example in [Learning experiments](learning.md). Do not combine grids. Predeclare independent nested group draws, record realized counts and show any fractions that round to the same membership once. Keep the same validation and development transfer rosters throughout. Vary event count within sites and number of sites separately.
- Plan small, medium and large models. Screen with three optimizer seeds. Confirm finalists with at least five including those three. Plan the resource envelope up front, including confirmation, matched compute and convergence checks. Start small, record every unrun cell and why, and justify scaling by observed support and learning curves under the approved rule. A narrower pilot needs its own reviewed scope and cannot establish a scaling result. Choose on validation only. The existing sequence runner transfers only the selected full-data configuration and its linear control. Plan a separate reviewed evaluation for transfer by size.
- **Check cost before launch.** The [sequence validator](../lab/plan.py) counts 4 arms (linear plus three widths) × 3 seeds × (3 partial fractions × 2 draws + 1 full fraction) = 84 nominal fits. Five seeds across that whole grid would require 140, beyond the 128-fit limit. Preselect a bounded finalist comparison and verify the actual implementation supports it. Check aggregate cost, the 4,096 fit-epoch cap, exposure and device limits. Reduce the approved scope if needed. Never split a study to evade a ceiling.
- If train and validation stall, check measurement quality, optimizer and missing cues first. If the gap widens, investigate memorization and diversity. If new sites keep helping, prioritize them over adjacent frames. Establish sufficiency with precision and learning-curve criteria set in advance. A large archive can still lack the needed events.
- For **every fit**, including controls and ablations, show data, training, representations, behaviour, transfer and system cost. Track class and site mix, exposure, losses, calibration, layer gradient and update norms, clipping, nonfinite values, memory and throughput. Save fixed diagnostic panels at initialization, early, best validation and final checkpoints across seeds. Check that logging preserves predictions and sampling.
- Inspect feature spectra, effective rank, dead channels, drift and nearest neighbours. Use small frozen-feature probes for the intended concept and for shortcuts such as camera identity. Split probes by group and compare to random labels and untrained features. Change the cue while holding irrelevant context fixed and perform the reverse check too. A probe indicates what can be read out. A controlled change in behaviour supports a stronger claim. Attention alone cannot establish reliance.

## Cost, review and release

Prefer GPU execution when correct and faster. Batch simultaneous views and actors within a bounded wait. Cache only past features, share encoders and decode multiple futures together. Check CUDA, Apple Silicon and CPU fallback where available, including mixed precision and optimized attention against a reference. Report unavailable hardware. Time uninstrumented runs after warmup and measure cold starts separately. Report p50, p95 and p99 delivery time, queue age, drops, late decisions, throughput, peak memory and accuracy changes.

Each code candidate starts from a known clean commit. Review the full repository and the intended design twice independently on the same bytes. Require three consecutive independent plan approvals for a real experiment and three new reviewers on its frozen results. The first two plan reviewers may cover both technical reviews explicitly. Changes invalidate affected approvals. Record objections, failures, fixes and reproductions. Never train from a dirty checkout.

Score sites equally alongside pooled counts, report uncertainty at the independent group level and show the weakest supported slice. For deployment claims use only observable inputs, including abstentions, missing detections and late answers in the relevant denominators. No tuning on either exam. A failed exam is retired. Keep the final 41 recordings closed until separately released for evaluation only.
