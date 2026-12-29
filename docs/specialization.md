# Seven specialists · What would change the warning?

[Roadmap](cycle-iii.md) · [Earlier model options](specialists.md) · [Pilot limits](sample-transfer.md)

An observation travels with its sensor, capture and arrival times, real observation age, visibility, frame of reference, physical point, uncertainty and reason for any missing value. Preserve alternatives when two identities or routes remain plausible. An old observation can support continuity once. Holding it for five ticks supplies no new evidence.

```text
Timed views → S1 detections → S2 identities ↔ S3 position and motion
                         ↘    S4 lamps linked to the same track   ↘
Map and visible signals → S5 permissions and phase → S6 joint futures → S7 delivered warning
```

S2 may start with coarse geometry from S3. Refine both causally, without feeding the answer back as a fresh measurement. S6 receives the full state from S2–S5. S7 accounts for footprint, timing, uncertainty and processing delay. Challenge every edge by withholding a source and by replacing it with verified evidence on development cases only.

**The quantities below are ambitious search targets.** They describe desired coverage, neither current holdings nor proof of sufficiency. Report independent sites, physical events, uncertainty and effective support per difficult condition. Compare scratch models, published controls, eligible external weights and distilled students in separate rows. Verify rights, code, model lineage and input compatibility before admitting any candidate. A named family is a proposal.

## S1 · Detect the road user before the view closes

Seek 500,000–2 million labelled frames across lighting, distance, weather, mounting angle and traffic density. Check the last labelled frame of every slice. Keep obscured, outside the frame, unlabeled and absent distinct.

- Compare a compact convolutional detector, a scratch attention detector and eligible DEIMv2, RF-DETR and YOLO controls. Test selective high resolution, thermal and past evidence separately.
- Match classes one to one. Show average precision, recall at fixed false detections, contact-point error, duplicate rate and time to first detection by pixel height. Inspect small riders and night misses.
- Keep the actor while varying the background, then remove the actor. Test whether gains persist on unseen cameras and improve track starts.

## S2 · Keep the right identity when another person is closer

Seek 100,000 distinct tracks including at least 20,000 difficult decisions. Count independent actors and crossings as well as start times. Separate artificial gaps from real disappearance, exit, re-entry and cross-camera handoff. Include new entrants and cases with **no correct candidate**.

1. Reproduce the cheap distance gate with one-to-one matching. Save the full candidate set before ranking. Plot true-match inclusion versus list length and cost. A missing match cannot be recovered by reranking.
2. On identical candidate lists compare motion history, visual similarity, geometric consistency and nearby actors alone and together. Try a compact pair scorer and an attention model that jointly assigns tracks, including the option to decline. Keep the same observations and allowed delay.
3. Separate search misses, ranking errors, conflicts during assignment, incorrect rejections and confident swaps. Show each denominator. Report accuracy on all eligible returns, false links on exits, coverage, time to recovery, switches, IDF1 and HOTA where continuous labels exist. Recalculate forecasts after a swap.
4. Match examples where the nearest candidate is wrong. Swap clothing evidence, drop one view, shuffle timing and remove neighbours. Check whether the winner actually uses the cue. Weight actors and sites separately so one long track cannot win the study.

## S3 · Recover a physical position and speed

Seek 100,000 independently referenced motion sequences with camera geometry, reliable clocks and an explicit measured body point. Verify static anchors on disjoint check points. Compare supplied calibration with 4, 8 and 16 well-spread ground correspondences where supported. Report fixed geometry and on-site calibration separately. Never fit on scored tracks.

- Compare bottom-centre projection, wheel or keypoint contact, multi-view rays and a learned geometry residual. Test distortion, grade, blind spots, timing offsets and vehicle length. Track reference error and uncertainty by range.
- Compare short robust histories, filtering and a causal temporal transformer. Test optional radar on identical supported starts. Measure location within 0.5/1/2/5 m, median and p95 error, speed, direction above a speed floor, stationary jitter, stop lag and uncertainty coverage.
- Restore position while preserving relative motion, then reverse the test. Smooth a reference separately if justified. Future observations cannot improve a live estimate.

## S4 · Read brake and indicator lamps early

Seek 50,000 distinct activations plus verified quiet exposure, grouped by vehicle and episode. Separate switch commands, visible flashes and eventual turns. Annotate vehicle-relative side, visibility and onset uncertainty. Brake and turn can coexist.

- Compare aligned brightness changes, pose plus lamp localization, temporal convolutions and joint video attention. Compare a single camera, automatic selection and fusion on the same track.
- Mask the actual lamp, occlude an adjacent patch, repeat one frame and test glare, a broken bulb, reflections and view changes. A correct turn inferred from steering cannot earn credit for a lamp.
- Report first sustained correct side at 1/2/3/5 seconds before the bend as nested thresholds, wrong side first, brake onset and release delay, state F1, coverage and false calls per verified quiet minute. Show how often no early flash was visible.

## S5 · Find the signal that governs this lane

Seek 100+ intersection layouts and 100,000+ transitions. Require verified lane connections, arrow meanings, capture times and signal-to-lane assignments. Keep controller state and visible head evidence separate.

- Challenge map rules and persistence with a head classifier, lane-to-head assignment and a temporal graph or attention model. Compare with direct controller input only when available by decision time.
- Exchange nearby heads, mask arrows and age the map. Check lane selection, governing head, phase accuracy, transition recall, latency, confidence on stale inputs and downstream departures. Preserve the possibility of a violation.

## S6 · Forecast the joint path and timing

Seek 1–10 million usable histories with complete neighbours, independent places and verified futures. Count actual encounters and vehicles behind overlapping windows. Keep identical initial evidence and candidate budgets within each comparison.

- Compare stationary and constant-motion controls, a route-and-progress model, scratch interaction attention and eligible HiVT or other published architectures. Test tracks alone, then map, neighbours, lamps and signals. Compare actual cues with corrected cues in a separate diagnostic.
- At 1/2/3/5 seconds show top-choice path and endpoint error, misses, within-distance rates, probability quality and joint consistency. Break down turn choice, along-route timing and lateral error. Label best-of-six as hindsight coverage.
- Remove the crossing actor, shift an observed phase and vary lamp availability. Verify future frames never affect an earlier answer. Keep lost actors and missing forecasts in the full-chain accounting.

## S7 · Deliver a useful warning without overwhelming the operator

Seek thousands of independently adjudicated conflicts and thousands of ordinary intersection-hours. Keep event definitions, actor pairs, review boundaries and opportunities to warn fixed. Close approaches and simulated conflicts can test mechanics separately. They cannot establish performance on real collisions.

- Compare a simple overlap rule, probabilistic footprint overlap and a learned pair-risk reader. Replay actual acquisition, queueing and delivery deadlines. Stress dropped sensors and crowded scenes.
- Report correct-pair event recall by minimum lead at a fixed false-alert ceiling, missed and late events, premature or repeated alerts, false alerts per ordinary intersection-hour, reliability and worst supported site. Match one warning to one eligible event under a frozen rule.
- Inspect near misses that look identical until late. Test swapped IDs, shifted clocks, harmless passes and missing inputs. Follow the largest remaining error back to its source before spending another training budget.
