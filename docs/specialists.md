# Which specialist changes the warning?

[Programme](cycle-ii.md) · [Learning study](learning.md) · [Existing coverage](coverage.md)

These are candidate comparisons for E03–E04 and E08–E12. The model names identify options to investigate. Listing one here says nothing about access, weights, measured quality or suitability. Before allocating compute, record the paper and implementation revision, licence, training ancestry, required sensors, causal inputs, cost and the reason for including or excluding it. Call an adaptation an adaptation.

## The shared observation

An observation carries its sensor and exposure ID, capture and arrival times, view, actor hypothesis, class, contact point convention, coordinate frame, uncertainty, provenance and visibility. Track memory records the last real observation separately from the current estimate. A held observation ages without adding a vote. A new ID cannot inherit an old ID's lamp history. Expire invalid states explicitly. Preserve many possible associations until there is enough evidence to decide.

Measure each specialist with verified upstream inputs for diagnosis and again with realistic upstream errors where available. Only the qualified chain measures the complete system. A training target, outcome or hindsight-selected camera never supplies a live input.

## S1 · Can a road user be seen?

Compare a fixed detector with eligible DEIMv2, RF-DETR and YOLO variants. Test native detail, selective high resolution, temporal evidence and RGB plus thermal on matched frames. Keep an RGB reference at the original resolution. Use class-specific matching and record the overlap rule, threshold selection and duplicate handling. Report precision, recall, average precision, localization, first detection time and misses by pixel height, range, lighting and occlusion. Audit unlabelled visible objects before calling unmatched detections false alarms. Track actual sensor visibility separately from label availability.

## S2 · Is it the same road user?

Compare a geometric gate and one-to-one assignment, ByteTrack-style recovery, appearance, graph or transformer association and time-limited memory. Test the same actor across views, competing identities, re-entry, a missing view and a gap after a close crossing. Include unmatched proposals. Report HOTA and IDF1 on identity-labelled streams, switches, handover delay, fragmentation, false merges and forecast loss after a switch. A positive pair score alone cannot verify continuity.

## S3 · Where is the actor and how are they moving?

**Geometry.** Compare supplied calibration, distortion-corrected planar homography, pose from surveyed 3D landmarks, multi-view rays, joint refinement and eligible BEVHeight-style or learned residual methods. Try nested sets of 4, 8 and 16 well-distributed points when available, with fixed unseen check points. Four planar pairs in general position can determine a homography. A single known point only supports limited corrections under a stronger prior. Reject degenerate layouts. Report near/far errors, non-planar regions and camera movement. Never use a scored trajectory as a calibration landmark.

**Physical point.** Compare bottom centre, segmented contact, wheels, keypoints and 3D shape. A box centre, ground contact and antenna are different points. Resolve offsets and clock uncertainty before attribution. With matched starts, change the current point while holding relative motion fixed, then reverse the intervention.

**Motion.** Compare last displacement, short and robust regression, a probabilistic filter, a causal temporal network, geometry plus a learned correction, and optional radar with independently checked timing. Measure position within 0.5, 1, 2 and 5 m, median and p95 error, signed bias, speed, heading above a declared speed floor, acceleration, curvature, jitter and response to an abrupt stop. A smoother track can be late. Apply smoothing with future data only in separate reference preparation.

## S4 · What is the vehicle communicating?

Compare aligned lamp intensities, vehicle pose plus lamp keypoints, temporal convolution, a video transformer and joint state prediction from native-detail features and multiple views. Include a repeated-frame control. Preserve left and right in the vehicle's frame. Brake can overlap either indicator. Distinguish a dark interval between pulses from cancellation, both sides, no signal, obscured, no link and no call. Verify the lamp, actor and side. Test headlights, red reflections, braking, shadow, glare, blockage and a camera handoff.

Measure first visible cue, first correct sustained report, wrong-first direction, brake onset and release, state F1, detection delay and false activations per verified quiet minute. Preserve both the count and quiet time. The system-wide false-alert rate uses a different denominator, ordinary intersection-hours. Report 1, 2, 3 and 5 seconds of advance notice as nested thresholds. A turn does not establish that a lamp was lit. Keep switch logs, visible emissions and later maneuvers separate.

## S5 · What governs this lane?

Compare surveyed lane rules and signal persistence with head recognition, lane-to-head association, transition models, learned topology and compatible controller logs. Test arrows, competing heads, closures, obscured signals, stale maps and violations. Report lane and governing-head assignment, phase accuracy, transition recall and delay, stale outputs and effect on departure forecasts. A legal turn can be unlikely. Retain a path for an unexpected maneuver.

## S6 · Which futures are plausible together?

Compare hold, fitted velocity, recent arc, recurrent and compact transformers. Assess HiVT, QCNet, Motion Transformer, FJMP, SMART and a small joint decoder where map, history and interaction requirements can be met. Use the same opportunities, compute accounting and candidate budget. Compare a short or absent history, one neighbour and a variable set of participants. Record every unsupported input.

Separate route choice, maneuver onset, distance along the route, speed and yield order. Predict joint paths at 1, 2, 3 and 5 seconds. Report average path error, endpoint error, misses within the declared tolerance, calibration and coverage by horizon. Compare the top choice with the best available path under the same candidate cap. The latter requires hindsight. A route chosen from one candidate and timing from another is a diagnostic construction.

## S7 · Should the system warn?

Compare time to collision, simultaneous footprint overlap, probabilistic occupancy, learned interaction risk and a hybrid. Check simultaneous occupancy along each joint future. Evaluate the screening rule against all pairs on a tractable subset. Audit a near miss, an ordinary crossing at different times, an evasive maneuver, an actual collision where verified and a late warning. Keep geometric proximity separate. Report distinct events, both participants, first delivered lead, event recall, precision, duplicate and wrong-pair alerts, ordinary exposure hours and false alerts per hour.

## Reassemble the system

1. Start with estimated motion from a fixed camera configuration. Add neighbours, road topology, phase, indicators, brakes, additional camera evidence, thermal, radar and explicit uncertainty in that order when supported. A missing source gets a documented gap. Also remove each component from the full model. Hold scene, actor eligibility and candidate budget constant. Measure the change in availability separately.
2. In a diagnostic branch restore detections, identities, position, relative motion, visible lamps, signal state and route choice separately. Recompute dependent features consistently. Test at least position × motion and intended path × crossing participant where observed. Never add overlapping recoveries.
3. Compare the reference execution with shared encoders, parallel actors and futures, bounded queues, past-only caches, reduced precision and distillation. Force cold starts, dropped and reordered exposures, drifting clocks, cache reuse, overload and device failure. Log capture → arrival → processing → issue → delivery, p50/p95/p99 time, queue age, memory, throughput, deadline misses and paired quality changes. Report platform, batch and observation age. Never use offline throughput as delivered warning latency.
