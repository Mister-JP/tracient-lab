# Competing returns after an artificial gap

This private development diagnostic asks whether two histories that claim one observation can both make a better decision. The **primary rule is the hybrid with two candidates and joint assignment**. Its independent version isolates competition. The two-metre gate and both frozen seeds are controls. Motion, a mixture of three continuations and a wider list are challengers. Keep every comparison, including losses. The all-candidate inclusion ceiling uses hindsight.

## Running the diagnostic

From the repository root, the following tests use invented data and mock outputs only.

```sh
python -B -m unittest tests.test_association tests.test_return_pilot tests.test_transfer tests.test_traffic_data
```

Both real commands require a [private archive lock](replay.md#private-study-configuration), separate study approval, a locked environment from [requirements.txt](../requirements.txt), an externally verified input inventory, the pinned local fit archive and a supervised resource limit. The launcher must verify every input digest **before** this command and compare the parity receipt with the protected pilot record **before** interpreting results. The module checks the archive lock and uses the inherited verified loader. It does not authenticate the raw CSV files. Use a fresh private OUT directory name under an existing parent outside the checkout. Never reuse a partial run.

```sh
(umask 077 && PYTORCH_ENABLE_MPS_FALLBACK=0 python -B -m lab.association --data "${DATA:?}" --archive "${ARCHIVE:?}" --out "${OUT:?}" --device mps)
```

The four files use the [pilot layout and coordinate conventions](sample-transfer.md#inputs). WRN3 has one Lankershim cut, with front-centre points in assumed US survey feet converted to metres. FUT2 has two Frick blocks in file order D1_AM1_F2, D1_AM2_F1, with separate local metric frames. VIS2 has Measurement 4, using corrected horizontal box centres in assumed metres and positive point support. No downloading, fitting, threshold selection or CPU retry. Keep inputs, derivatives and local keys private.

## What is visible at the decision

1. Reconstruct the pilot roster with published track IDs. Split histories at any missed table frame, class change or excessive step. Take the first observation of a clock second if two continuous seconds already exist. Interpolate eleven 200 ms ticks through the start. Fit incoming velocity by least squares on the last six ticks. Frozen roster order is file, start time, then the pilot track order.
2. Hide intervening observations. Use the first table frame 0.80–1.15 s after the start, inclusive. No waiting for a better frame, carry-forward or appearance information. Rank visible same-class points by distance to the constant-velocity projection, then by x and y. A point's coordinate ordinal is local to that frame and class. It provides an exclusion constraint, never a model feature.
3. Restore the required full-data width-32 transformers, seeds 7 and 41. Use the unchanged six-channel `transfer.return_features`, in roster order then candidate order, with the original MPS batch partition for ranks 0–1. Score ranks 2–3 separately. Share scores across all budgets and allocation rules. Match only simultaneous starts' decisions in a common scene, return frame and class.
4. After prediction, join the original actor to its return and future. A published ID may bridge a gap, even across a visible segment break. Record those cases separately. From the return onward require uninterrupted support in that actor's same visible segment, interpolating only within it. New segments cannot fill a missing future.

The causal comparison is conditional on the published tables and fixed roster. VIS2's historical duplicate-time exclusion removes a whole ID before filtering by correction score. A future duplicate can therefore alter the roster, as a negative-control fixture demonstrates. Upstream tracks may have been smoothed offline. Within the roster, neither candidate IDs, hidden positions nor future samples enter scoring. Targets share a process with predictions in this diagnostic. This is unsuitable for a sealed exam or claims about live arrivals, physical departures, camera identity or warnings.

## Score and choice

Each edge has a utility. Higher is better. Negative edges cannot be taken. The following constants are fixed modelling choices, without calibration on this panel.

| Index | Scorer | Utility |
|---|---|---|
| 0 | gate | 2 minus the projected distance in metres |
| 1, 2 | seed7, seed41 | Natural log odds of each original sigmoid output, moving exactly 0 and 1 to the nearest interior float64 values |
| 3 | motion | 3.125 minus the directional residual cost below |
| 4 | hybrid | Half motion utility plus half the average of the two log odds, each clipped to [−6, 6] |
| 5 | mixture | 3.125 plus the log of a weighted sum of exponentiated negative directional costs |

Motion uses 70% of the final 0.6 s displacement velocity and 30% of the two-second displacement velocity. Orient residuals along and across that vector, using the x axis at speeds at or below 0.05 m/s. Estimate jitter in each axis as the median absolute deviation of the ten interval velocities. For delay `t` in seconds use spreads `hypot(0.3, t × ([0.95, 0.5] + jitter / 2))` capped at [2, 1.2] m. Below 1 m/s linearly blend from isotropic `hypot(0.3, 0.5 × t)` at rest to those spreads. Cost is half the sum of squared residuals divided by their respective squared spreads.

The mixture models a hold, a 1.2 s displacement velocity and constant acceleration. Estimate acceleration from the difference of adjacent 0.6 s velocities divided by 0.6 s, limiting its norm to 4 m/s². Add 0.3 times that acceleration to the latest interval velocity to approximate instantaneous velocity. Start with weights [0.2, 0.5, 0.3]. Predict the last history point from the first seven ticks, multiply each weight by the exponential of its negative residual cost and renormalize. Use the final seven ticks to project each mode to the return frame. Both projections use the same history-derived spreads. No mode sees the answer.

Independent choice takes the unique best eligible edge and abstains on an exact winning tie. Joint choice minimizes negative utility using SciPy's linear sum assignment. A private rejection column costs 1e−9 per row, so a zero-utility edge can pass at equality. Unclaimed observations are free. For distinct unique winners with no near ties, independent decisions already solve the joint objective. Otherwise forbid each chosen decision in turn, including rejections. If the alternative optimum is within 1e−12 of the best total cost, that row abstains. Never redistribute a tied decision greedily. Identical points across the two- or four-point boundary invalidate the run. If the first two points coincide, budget one abstains. Report this boundary ambiguity separately from the raw inclusion ceiling.

## Array dictionary

Each source produces one uncompressed `.npz` with numeric and boolean arrays. Load with `np.load(path, allow_pickle=False)`. Every array has the same leading axis of N starts, preserving even no-frame and empty-pool starts. Shapes below omit N. All indices are zero-based. Never index using a −1 sentinel.

| Observations | Shape | Meaning |
|---|---|---|
| `scene`, `kind` | scalar each | File index within source and scene-local class code |
| `start_us`, `frame_us` | scalar each | Last history time and decision table time, integer microseconds, −1 for unavailable decision |
| `history`, `velocity`, `moving` | [11,2], [2], scalar | Incoming positions in metres, fitted m/s and speed ≥1 m/s |
| `pool` | scalar | Total visible same-class candidate count |
| `slot`, `point`, `distance` | [4], [4,2], [4] | Coordinate ordinal, position and projected distance in rank order, padded with −1, NaN and +∞ |

| Decisions | Shape | Meaning |
|---|---|---|
| `probability` | [2,4] | Frozen probabilities by seed [7,41] and rank, NaN padding |
| `utility` | [6,4] | Score above by scorer and rank, −∞ padding |
| `choice` | [6,3,2] | Selected rank or −1. Axes follow the scorer table, budgets [1,2,4] and [independent,joint] |
| `tied` | [6,3,2] | Exact independent best-score tie, even below threshold, or ambiguous joint optimum. Also flags the budget-one coincident boundary |

| Joined after prediction | Shape | Meaning |
|---|---|---|
| `actor` | scalar | Anonymous scene-local published ID group, never a cross-file identity |
| `next_us` | scalar | First table time at least 0.8 s later even if too late, −1 when none exists |
| `status` | scalar | 0 no frame, 1 absent ID, 2 invisible ID, 3 changed class, 4 eligible return |
| `truth`, `truth_slot`, `truth_xy` | scalar, scalar, [2] | Original actor's full-pool rank, coordinate ordinal and position, including ranks ≥4. Missing values −1, −1 and NaN |
| `hard`, `broken` | scalar each | A strictly closer rival and a return across a segment break, respectively. Both false outside returns |
| `future`, `known` | [4,2], [4] | Original actor positions and supported endpoints at [1,2,3,5] seconds after the decision. Unknown positions are NaN |

Use `(source, scene, frame_us, kind, slot)` to identify repeated claims across starts. A choice is a **rank** within one row. Convert it to a slot before comparing claims. The inclusion ceiling at k counts returns with `0 <= truth < k`. The full-pool ceiling counts all eligible returns. No full-pool model is run. Use `status == 4` and a nonnegative choice before testing equality to truth. Retain wrong links, refusals and unknowns.

For downstream attribution use `choice[:,4,1,1]` for the primary and the corresponding vector for every control. `lab.association.forecast` returns the selected point plus incoming velocity times each horizon. It never follows the selected candidate's trajectory. For known original endpoints, count missing forecasts as misses. Show coordinate hits and hits also requiring correct identity separately. Keep censored and ineligible rows explicit at every horizon. Applying the same continuation at `truth_xy` is a hindsight diagnostic only.

The final `parity.json` includes `sources[source]` with NPZ `sha256`, pilot `input_sha256` and `target_sha256`, `gate` and the two selected `trials` with all and moving slices. The module reconciles its independent two-candidate link counts with the inherited metrics. Compare the full hashes and metrics against the frozen pilot independently. Missing files, digest mismatches, unexpected seeds or incomplete parity block interpretation.

## Audit and paired tables

Run `python -B -m unittest tests.test_association_report` on synthetic fixtures. For an authorized replay use the same runtime, an independently authenticated pilot JSON and a new private output directory outside the checkout.

```sh
(umask 077 && python -B -m lab.association_report --run "${RUN:?}" --previous "${PREVIOUS:?}" --out "${NEWDIR:?}")
```

`RUN` contains the three NPZ files and `parity.json`. The report checks the device, lock, manifest, files, scene start counts and archive digests. It rebuilds the first two slots' feature and label hashes and pilot metrics from the arrays. Both the current receipt and the previous gate and two selected trials must match on all fields, including moving cases. Only the candidate Brier score allows an absolute discrepancy of 1e−12. The check also recomputes utilities and independent ranks, verifies eligibility, ties and support, and rejects joint collisions or invalid links. It does not repeat the optimizer or verify raw inputs. Authenticate the original files and pilot JSON separately before launch.

A completed `report.json` records both input JSON hashes and the hashes of five CSV files. Preserve partial attempts and reject them. Keep **all** artifacts private. The report provides counts for a separately frozen decision, with no automatic promotion or choice of winner.

### Reading the tables

Rules use `scorer.budget.allocation`. Compare `hybrid.2.joint` against `gate.2.independent`, `seed7.2.independent` and `seed41.2.independent`. Column suffixes `gate`, `seed7` and `seed41` always mean these fixed controls. The suffix `indep` instead holds the current scorer and budget fixed to isolate allocation.

- **Pairing.** `n` is the eligible denominator in that row. `hit` counts successes. For each control, `gain` counts a success after a control miss, `loss` the reverse and `net` their difference. `actor_rate` and `actor_delta` weight each supported (scene, actor) equally within a source. `loo_min` and `loo_max` bound the remaining net count after deleting any one supported actor, defined with at least two actors. Blank rates and zero support mean unknown. These are descriptive counts from correlated starts.
- **Exposure.** In `report.json`, each source has a status census and histograms of pool size, truth rank and starts per actor. In a return panel `n` is also the all-visible inclusion ceiling. `ceiling` gives raw inclusion by budget. `hard` requires a strictly closer rival. `hard_drop_top` drops the most frequent contested actor before restricting to known endpoints. If tied, drop the first sorted (scene, actor) in `top_keys`. All deletions rescore fixed decisions without rematching the scene.
- **Identity.** In `links.csv`, correct links (`hit`), wrong links and abstentions partition each return panel. `retrieved` counts included truths. Its partition is `boundary` (coincident cut at one slot), `outranked`, `tied_best` and `unique_best`. Subtract `rejected_best` from `unique_best` for independent correct links. `true_pass` counts included truths at or above threshold regardless of rank. Joint changes can overturn that ordering. `lost_to_wrong` and `lost_to_abstain` split correct independent links displaced by allocation.
- **Shared claims.** In `claims.csv` the paired metric is refusal on absent IDs. Here `n = absent` and `hit = absent − absent_links`. Other columns cover all starts unless qualified. Count distinct multiply claimed slots, all claimants and claims beyond one per slot before assignment. Changes, added or dropped links and correct links gained or lost compare against the same independent rule. A displaced claimant can affect another row that originally had no shared claim. An absent ID does not establish physical departure.
- **Forecasts.** In `forecasts.csv`, `n` counts known original endpoints. A refusal misses. `endpoint` requires distance ≤2 m at the specified horizon. `identified` additionally requires the correct link. On endpoint rows `fixed_id` and `lost_id` count identity repairs and regressions relative to each control among known outcomes. Their gain and loss subsets count actual changes in endpoint success. `oracle` uses the true starting position with the same velocity as a diagnostic. `missing` completes the return denominator. `newly_missing` counts the first unsupported horizon. `low` and `high` bound the full-panel net count by allowing each unknown to change it against or for the method only when feasible. Equal forecasts always agree, a missing link cannot hit, and an incorrect identity cannot score an identified hit. These bounds impose no joint physical constraints across endpoints.
- **Source balance.** `sources.csv` lists equal-source means, weakest values and leave-one-source means for rates, equal-actor rates and changes in raw rates. Only sources with positive support enter a mean. Deletion requires a supported source and a supported remainder. The two Frick blocks stay in one source.
- **Inspection.** `cases.csv` includes all contested starts, broken histories, nonreturns and any miss or refusal by the primary, its independent version or the three controls. It adds the first remaining identity success in each speed band, preferring three-second support. Look up the zero-based `row` in the source NPZ. The case ranks use budget two, with `indep` for the independent hybrid. Blank three-second errors mean missing prediction or unavailable endpoint. Check `known_3` before counting a miss. A supplied track map cannot verify camera identity.
