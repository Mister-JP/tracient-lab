# What the checks can establish

The [Cycle II study map](cycle-ii.md) and [learning comparisons](learning.md) describe future work. Use the checks below to identify which proposed tests still need an adapter or manual evidence.

Use this map alongside [the procedure](study.md). The public runner is for small supervised sequence experiments. The broader research plan asks whether a complete system can deliver a useful warning in time. No success in this repository certifies that claim.

## Common checks on every attempt

| Original question | Executable check | Remaining evidence |
|---|---|---|
| Is the input healthy? | [Loader](../lab/data.py) verifies byte digests, array types, finite values, placeholders, clock order, duplicates across roles and incompatible shapes. [Tests](../tests/test_data.py) try renamed copies and missing cases. | Survey units, exposure, reference point, raw near-duplicates, derivation and ownership. Capture and arrival must come from the acquisition system. |
| Are there enough observations? | [Support](../lab/health.py) counts distinct known and usable groups, positive and negative support, concentration, repeated inputs and empty site × light cells. [Tests](../tests/test_health.py) include a 47/48 score with no usable positive. | Establish external denominators, hours, date, weather, range, rare actors, effective independence, power and label quality. |
| Does additional data or capacity help? | [Matrix](../lab/plan.py) crosses whole-group fractions, draw seeds, optimizer seeds and widths. Actual memberships, steps, checkpoint scores, parameters and tokens survive. Rounded duplicate fractions are listed. | Increase the small grid only with a predeclared question. Use multiple draws and capacities, equal compute controls and matched volume versus diversity. |
| Does learning remain stable? | [Engine](../lab/engine.py) measures optimization, gradients, net movement, exposures, activation and throughput. The runner stops on a missing gradient or nonfinite tensor. [Tests](../tests/test_engine.py) cover optimization and failure. | No skipped batches, clipping, mixed precision or distributed optimizer are implemented. Add separate instrumentation before using them. |
| Which evidence survives? | [Probes](../lab/probes.py) and [inspectors](../lab/inspectors.py) measure intermediate representations, shuffled controls, variance, rank, similarities, neighbours and matched channel removals. Checkpoints include the untrained state. | Test plausible interventions against matched controls. Challenge attention explanations separately. Inspect native images and disagreements blind. |
| Can the result be misleading? | [Metrics](../lab/metrics.py) retain missing calls, signed bias, reliability, confidence versus coverage and paired changes. [Hand checks](../tests/test_metrics.py) fix expected denominators. | First wrong decision, disjoint events, delay costs and label uncertainty need native units. |
| Does it travel? | [Experiment](../lab/experiment.py) opens transfer after locking. [Tests](../tests/test_pipeline.py) invert its labels and require identical weights. Site and slice bounds can block the exam. | These are development checks. Assess site history, sampling and disclosure independently. A confirmation claim needs its own sealed evaluation. |
| Can I reconstruct it? | [Records](../lab/records.py) track artifacts at writing and reconcile at closure. The receipt includes the exact plan, runtime fingerprint, membership, epochs, selection, failure and release state. Pre-seal deletion, corruption and interrupted training are tested. | Maintain the external signed ledger, source archive, independent custody and all failed attempts. No crash recovery guarantee. |
| Will it run in time? | [Device probe](../lab/device.py) and runtime checks measure the selected model on warm individual inputs. | Measure cold and sustained end-to-end latency, stale frames, waiting, dropped calls, fallback and memory on the intended hardware. Compare compression and batching against reference accuracy. |

## Specific counterexamples

Run `python -m unittest tests.test_challenges -v`. These controls test the definition of success. They are independent of the tiny learned examples.

| Stage | Counterexample | Required before a field claim |
|---|---|---|
| S1 | An unavailable observation would make a conditional score look perfect. | Annotated boxes, empty views, per-class precision and recall, first detection, missed people and false boxes per hour |
| S2 | Two actors competing for one detection cannot both claim it. | Native cross-camera IDs, switches and merges, handover and recovery time |
| S3 | Replacing the endpoint and replacing displacement have different effects on a fixed forecast. | Independent centres, speed, calibrated axes, observation clocks and tolerances supported by ground truth |
| S4 | A blocked steady light and a flash have identical brightness. | Separate command, visibility and emission truth. Check brakes, hazards, early side calls, glare, quiet alarms and competing views |
| S5 | A neighbouring signal agrees during fitting and reverses elsewhere. | Real controlling heads, lane legality and phase transition evidence |
| S6 | A correct endpoint exists, but ranking chooses another. | Multi-actor paths and probabilities, 1/2/3/5-second results, interactions, missing tracks and ranking versus coverage |
| S7 | The same location is reached at different times. Duplicate and late deliveries earn no extra hits. | Adjudicated event timing, warnings per observed hour, missed conflicts and participant coverage |

## Boundary of this release

Manual obligations are blocking requirements for a scientific claim. The runner requires the associated evidence digests. It cannot establish that a camera clock, manual label or signed assertion is truthful. The prefix test detects one kind of hidden future dependence in a supplied builder. Run it on the actual feature builder at multiple prefixes. A valid array alone cannot prove chronology.

This version compares a linear network and transformer encoders trained from scratch. External weights, teachers, fine-tuning, distillation, motion tokens, native images, cross-view reconstruction and closed-loop replay need dedicated, reviewed adapters and controls. The specialist exam, integrated rehearsal, independent system exam and a final reserved site have separate authority. Never infer system readiness by multiplying or averaging the seven example scores.
