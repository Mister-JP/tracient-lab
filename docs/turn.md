# A causal motion check after an anonymous contact

[Code](../lab/turn.py) · [Invented examples](../tests/test_turn.py) · [Parent replay](replay.md)

Can the lag in a measured velocity explain errors during a turn or a stop? A chord from the final history point to the contact averages motion over the gap. With constant braking, the speed at contact is lower than that average by half the gap times the deceleration. The heading of a constant-speed circular arc leads its chord by half the swept angle. These approximations motivate a single primary comparison, **combined versus gap**. The other rules are secondary diagnostics. No fitting, per-source setting, model file or map is used.

Run `python -B -W error -m unittest tests.test_turn` from the checkout using the [project environment](../README.md). The test uses only the standard library and NumPy. A car with history x(t) = 6t − t² metres reaches x = 5 after a one-second gap. The brake rule predicts x = 8, 9, 9, 9. One six-row fixture has four known three-second outcomes, three geometrically near predictions and two identity-correct hits. Changing a single control coordinate must raise an error.

## Contract

One source at a time, preserve row order exactly. Arrays have N rows unless stated otherwise. All positions are float64 metres in one Cartesian plane per scene. Rates use seconds. Clocks use signed integer microseconds. Masks are boolean. Ranks, slots and identifiers are signed integers, zero based. Missing coordinates are NaN in **both** components. Extra archive keys are ignored on input. Keep references separate from observations.

| Block | Required fields |
|---|---|
| x | `scene, kind, start_us, frame_us, pool, moving` vectors. `history[N,11,2]` samples at −2, −1.8, …, 0 seconds relative to start. `velocity[N,2]` is the old incoming estimate in m/s. `moving` is its frozen ≥1 m/s flag. |
| x | `point[N,4,2], slot[N,4]` in original candidate rank order. First min(4,pool) entries are real. Slot indexes address the full scene/frame/class pool. Unused slots are −1. A missing frame is −1 with an empty pool. Otherwise delay is 800000 through 1150000 µs inclusive. |
| decisions | `choice_mixture_joint[N]` holds the selected **rank** from the frozen one-to-one assignment or −1 for abstention. The scorer also requires `pairs[P,2]` in the [original order](../lab/motion_decisions.py). |
| old predictions | Only `mixture_joint__incoming` and `mixture_joint__gap`, each [N,4,2] ordered by horizons 1, 2, 3 and 5 seconds from the contact. |
| y, score only | `actor, status, truth, truth_slot, hard, broken` vectors, `truth_xy[N,2]`, `known[N,4]`, `future[N,4,2]`. Status 0 through 4 denotes no frame, absent, invisible, class changed or returned. Only a return has a valid full-pool truth rank, slot and contact. Truth rank may exceed three. Known futures form a prefix. Hard means another candidate lies strictly closer to the incoming projection. Broken marks an intervening track discontinuity. |

Use the [upstream constructors](../lab/association.py) for field semantics. Only history, the selected point and the elapsed gap influence proposal motion. The incoming control uses the archived velocity. Assignment integrity checks use roster keys. No outcomes enter either call to predict.

```python
from lab import turn

# Inference phase, per source
pred = turn.predict(x, decisions)
# Persist the complete prediction dictionary as numeric arrays.
# Finish all sources and seal all prediction archives before any outcome access.

# Verification phase, per source, after reloading the sealed arrays
turn.check_controls(pred, prior_predictions)

# Scoring phase only, after every control check passes
tables, cases = turn.score(source, x, decisions, y, pred)
forecast_rows.extend(tables["forecast"])  # initialize once to [] across sources
pair_rows.extend(tables["pairs"])

# Once for the entire set
overall = turn.aggregate(forecast_rows)
```

The caller must validate the complete source inventory, authorization, input hashes, code revision and row alignment. Use fresh output paths, record the hashes of every output and verify sealed bytes before reload with `allow_pickle=False`. Recheck inputs and code at exit. Do not reuse an interrupted run. This array API cannot enforce file permissions or recover missing source files. It verifies that the supplied predictions reproduce exactly, both archived controls match elementwise including missingness, and the pair roster is complete. Absent required fields or failed checks invalidate the run. Upstream labels are trusted after mask and contact checks. Similar-looking rows can still conceal a bad join without the original archive seals.

`turn.inputs(x, decisions)` returns the three model inputs. Time `turn.model(*args)` independently for pure vector arithmetic after input checks. This covers the gap, four alternatives and diagnostics together. Measure validated prediction including the incoming control, file operations, verification and scoring separately. Scoring recomputes predictions to check the join. CPU batch arithmetic omits sensing, tracking and delivery.

## Frozen extrapolations

* **incoming** uses the last incoming velocity unchanged. **gap** uses v = (contact − last history position) / d, with d the actual elapsed gap. Both start at the same contact.
* **turn** changes heading only, **brake** changes speed only, **combined** applies both independently. All three and **robust** hold the contact for gap speed below 0.35 m/s, limiting drift from nearly stationary observations. Inspect the held subset separately. A history with any adjacent step strictly over 4 m falls back to gap after that hold check. Abstentions always stay missing.
* **robust** estimates a straight velocity from six contact secants to the last second of history. At ages 0, 0.2, …, 1 s use weights 2^(−age/0.4). Compute the weighted velocity centre, divide each weight by max(1, distance from centre in m/s), then average again. A two-sample half-life emphasizes the latest motion while downweighting discordant secants. This single reweighting cannot fix a displaced contact shared by all six.

The two one-second history chords and the gap chord yield speeds u, w, s. Use consecutive signed angles divided by the chord midpoint spacings 1 and (1+d)/2 to obtain yaw rates a and b in rad/s. Likewise compute decelerations c = u−w and e = (w−s)/((1+d)/2) in m/s². Require u and w ≥1 m/s and both yaw magnitudes ≤1 rad/s for either physical correction. Short displacements make headings unstable and large rotations may indicate a reversal or identity change.

1. Turn only if s ≥1, |b| ≥0.04, ab >0, |a| ≥0.25|b| and |a−b| ≤ max(0.12, 0.75|b|). Use (a+3b)/4 clipped to ±min(0.65, 4/s). This bounds angular velocity and implied initial lateral acceleration. Start half a gap ahead of the chord in heading. Hold the yaw rate for 1.5 s, fade linearly to zero over 1 s, then travel straight. Clamp total rotation from the gap chord to ±π/2 so extrapolation cannot circle back.
2. Brake only if e ≥0.5, c ≥0.2e and |c−e| ≤ max(0.8, 0.75e). Use B = min(4, (c+3e)/4). Begin at max(0, s−Bd/2) and decelerate until stopped. No reverse travel or restart. Inactive corrections have zero rate.
3. Accumulate displacement in 100 ms intervals using heading at the interval midpoint and exact distance under linear speed decay, including a fractional stopping interval. Save endpoints at steps 10, 20, 30 and 50. The heading is a numerical approximation. The controls and robust rule extrapolate directly.

Consecutive evidence guards against a single noisy contact while the latest estimate gets three times the earlier weight. Floors, tolerances, caps and persistence are design assumptions for this comparison. They can reject real sudden turns and braking, mistake noise for persistence or overpredict a stop. Independent longitudinal and lateral caps are not a joint friction bound. Acceleration, lane geometry and intent are unobserved.

## Reading the evidence

`pred` contains one [N,4,2] array per rule, `point, gap_v` [N,2], and `dt, jump, held, yaw, braking` vectors. Missing frames use a dummy dt of 1 s and no point. The row index joins all ledgers. `cases` carries scene, actor, clocks, assignment, support and masks. Each rule adds `error_*`, `hit_*`, `along_*`, `across_*` [N,4] and `pair_distance_*` [P]. Pair indices, reference distances, known, positive and correct-link masks accompany these. Keep all ledgers private.

For each source, slice and horizon, returns = known + unknown. Nonreturns stay in starts. Known = correct + wrong + unavailable. A hit requires a correct link and error ≤2 m. Near ignores identity. Rate divides hits by known, including wrong links and abstentions. Conditional and answered rates divide by correct and emitted respectively. Zero denominators yield null. Gains, losses, both and neither partition known observations versus gap. Active turn and brake subsets may overlap. A failure on one horizon does not exclude another.

The axis is always the gap direction, defined above 0.05 m/s. Signed errors are prediction minus reference along that unit vector and its 90° counterclockwise normal. Bias and mean absolute components use correct links with known outcomes and a defined axis. `axis_excluded` counts undefined directions among these correct links. Per-row projections retain wrong links for audit.

Aggregate rates use pooled known starts, equally weighted supported sources or equally weighted source/scene/actor keys. The worst rate and worst paired change can come from different sources. Leave-one-out extrema omit one supported source at a time and re-average the other source deltas. These describe sensitivity. Revisited actors, overlapping horizons and simultaneous pairs preclude treating rows as independent trials.

The pair roster uses unordered starts within 25 m inclusive in the same scene at identical start and frame times with a valid frame. Both futures must be known at +3 s. Distance ≤4 m defines near. Positive credit requires both identities correct and predicted near. A predicted near on a known negative is false even with wrong identities. Unknown near stays separate. The paired success table partitions positives. The paired false-near table partitions negatives, where false_gained means a new false near. This endpoint proxy cannot establish a collision, safe lead, or alert burden.
