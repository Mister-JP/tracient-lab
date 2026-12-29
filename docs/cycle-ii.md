# Cycle II · From camera measurements to timely warnings

[Lab](../README.md) · [What the current software checks](coverage.md) · [Study procedure](study.md) · [Specialists](specialists.md) · [Learning experiments](learning.md)

**Planning document.** The lab currently accepts [prepared sequences](contract.md). A raw camera pipeline, joint scene decoder and warning system require additional reviewed implementations. No field inputs, results, votes or release authority ship here.

The question is whether a system can warn about the correct pair of people or vehicles early enough to help at a new intersection. A useful experiment identifies which decision could change, what it costs to change it and a result that would make us abandon the idea.

## Order of work

E identifies an assignment, S a specialist. Each row ends in a decision with an evidence record. Running the table as one job would bypass those decisions.

| ID | Decision | Required evidence before advancing |
|---|---|---|
| E01 | Which existing results can we reproduce? | Inventory the fitted trials, failed runs, controls and missing records. Verify frozen sources and reconstruct counts independently. Explain differences before using a baseline. |
| E02 | Can the reference answer the question? | Audit rights, common time, units, physical reference point, duplicates, label disagreements, independent event support and geographic separation. Assign roles before any new data inspection. |
| E03 | How few measurements can place a camera accurately? | Compare the supplied geometry, ground-plane projection, pose fitting and multi-view reconstruction. Check independent landmarks and moving actors across distance. |
| E04 | Which errors corrupt motion? | Hold the tracker and decision times fixed. Change point choice, temporal estimator, clocks and sensor combination separately. Compare both jitter and response delay. |
| E05 | What did the saved models learn? | Trace target and nuisance information across layers, seeds and checkpoints. Test whether the output actually depends on each concept. |
| E06 | Is capacity, data volume or diversity limiting transfer? | Run staged, paired learning curves. Compare full groups, matched budgets and validation-selected configurations. Preserve inconclusive results. |
| E07 | Can a different objective change behavior? | Compare one intervention at a time with a matched control. Keep changes only when the downstream benefit transfers. |
| E08 | Which candidate earns a specialist exam? | Run the [seven competitions](specialists.md), including simple controls. Lock every viable candidate and its timing, inputs, failure limits and intended operating conditions. |
| E09 | Does each required specialist pass independently? | A separate custodian scores frozen candidates once on reserved sites. Record all decisions. Block formal integration on missing or failed required evidence. |
| E10 | Do the qualified components work together? | Replay in arrival order from cold start. Keep per-actor provenance, no-calls, output times and both participants in every warning. |
| E11 | Which errors change warnings? | On development cases, change one observation at a time, then important combinations. Repeat learning and review for affected components. |
| E12 | Does the decision arrive in time? | Compare quality, tails of latency, memory and missed deadlines under controlled load, occlusion, clock drift and sensor loss. Requalify behavior-changing optimizations. |
| E13 | Does the locked system transfer? | Independently evaluate the complete stack on a second set of sealed locations. Verify delivered lead time, distinct confirmed events, ordinary traffic hours and the false-alarm budget. |
| E14 | Can the exact examined system be reproduced? | Verify the immutable package, recovery procedure and one-command interface on approved fixtures. Prepare the final benchmark handoff and stop before accessing it. |

## What gets frozen

1. **Question.** Record the previous attempt, mechanism, strongest rival, downstream decision, primary metric, eligible population, meaningful change, required support, uncertainty rule, critical slices, resource ceiling and stop condition. A number in a demo recipe is never a field threshold.
2. **Inputs.** Record the physical site family across all cameras, dates, crops, derived features, pretraining, teachers and evaluation roles. Establish data rights, scoring time and access before decoding new material. The sequence runner uses train, validation, transfer development and test, each requiring at least three distinct site families. Separate the specialist tests from the complete system examination and the final benchmark. Never split one road into extra sites to meet the rule.
3. **Implementation.** Pin the adapter, code, dependencies, case roster, scorer, device, training matrix and selection procedure. Include an independently computed example, a known-bad example and a prefix test. Changing data after the decision time must leave the earlier output unchanged.
4. **Evidence.** Preserve failed, stopped and unsupported runs. Freeze predictions before joining outcomes. Include the learning window, failure cases, paired comparisons, resource profile, review receipt and exact reproduction procedure.

## Independent checks

At least two independent readers inspect the complete logic and implementation against the requirements. For a formal study use three distinct reviewers on the exact plan package and three fresh reviewers on the exact evidence. Their perspectives are methods, failure analysis and reproduction. The first two seats can cover both full-scope reads when each records one. Authors cannot vote. Collect initial judgments separately before exposing other verdicts.

A revision or unresolved hold interrupts the approval sequence. Repair the cause and review the new digest from zero. A report-only change repeats evidence review. A change in scoring, code, model, inputs or split goes back to plan review. Retiring a failed sealed exam is irreversible. A signed negative result can close an investigation without advancing a candidate.

The [runner](study.md) checks a subset of these conditions. The coordinator must independently verify permissions, reviewer identities, exposure, approval scope and resource limits. A file digest establishes which bytes were inspected. A blinded examination requires a [separate prediction and scoring boundary](study.md#when-prediction-must-precede-scoring).

## Count the right outcomes

A verified positive with no call is a miss. For a negative opportunity record missing coverage separately from an observed negative. Unknown outcomes remain unknown. For prediction tasks show the all-known score and matched-call analysis with the number removed. For warnings, collapse repeat alerts by a frozen event rule and require the correct pair. Keep unverified alerts visible. Derive lead time from actual delivery, never from the first image alone.

Report every supported site and critical condition alongside pooled results. Resample independent sites and then dates or events when supported. When they are sparse, show exact paired counts and leave-one-site-out sensitivity. Report PASS, FAIL or UNKNOWN separately for data, learning, transfer, specialist confirmation, integration and system confirmation. Only a pass supports progression to the corresponding stronger claim.
