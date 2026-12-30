# Skipping frames before tracking

The [admission replay](../lab/camera_admission.py) tests a single serial worker with invented projections and predetermined costs. [Offline timing](replay.md#two-cameras) keeps its original meaning. The original driver never calls this module.

```python
from lab.camera_admission import Arrival, Projection, replay

def job(tick, duration):
    def load():
        point = dict(kind="motor", xy=[tick, 0], score=0.9,
                     members=[f"6/{tick}/0"], disagreement_m=None)
        return Projection(tick, tick, [point])
    return Arrival(tick, duration, load)

jobs = [job(0, 201_000_000), job(1, 0), job(2, 0)]
late, dropped, done = replay(jobs, ticks=range(3), source="6")
assert done["result"]["tracks"][0]["forecasts"]["short"]["ticks"] == [0, 2]
assert not done["evidence"][1]["eligible"]["short"]
```

At 200 ms the worker is still busy. The middle loader is never called. Filtering outputs after tracking would leave three measurements and a spurious forecast at 400 ms.

## Clock and output

- Give each detector, clock, projection variant, source and window its own call. Each starts idle with a fresh [bank](../lab/camera_tracks.py). Declare consecutive nonnegative global ticks in a nonempty range. Consume the entire iterator. A bad record, missing or extra tick, or callback failure invalidates the window including any prefix already read.
- Every tick arrives at `tick × 200,000,000` ns. Integer service durations must be nonnegative even for drops. Completion at the next arrival meets the deadline and frees the worker before admission. No queue. Each accepted job runs to virtual completion, including the last job even beyond the window. The ledger follows input order. A row becomes available only at its finish time.
- A busy tick advances the bank with no observations. Its record says `dropped` and has no result or finish. A late job can seed subsequent state after completion. Both `late` and `completed` preserve raw bank results for inspection. The latter means processing met the deadline. Use only `evidence[id]["eligible"][arm]` for timely forecasts. This requires a current contact and endpoints by the deadline. Held extrapolations and missing outputs never qualify. Pair diagnostics always abstain.
- Supply integer `age_ns` from capture to arrival in [0, 200 ms), with capture at or after zero. The ledger gives that frame's `measured_ns`. Each track reports its last measurement instant and age at finish, including during empty frames. Fits and forecast horizons retain the original tick convention.

## Input limits

Load one [projected observation list](../lab/camera_geometry.py) for source `6`, `7` or `fused` only after admission. Supply increasing nonnegative frame indices, member ordinals 0–99 per view and at most 100 detections per view. Optional synthetic cues address a currently observed motor ID, use the current tick and supply at most two left-movement reports per channel. Earlier cues cannot be forwarded. Inputs, loaders and the optional predictor must be deterministic, side-effect free and isolated by stream. The caller owns provenance. Replay cannot detect relabelled frames, shared callback state or data read before admission.

The optional `predict(x, contacts)` must return a plain NumPy `ndarray` shaped `(len(contacts), 4, 2)` with absolute x and y positions in metres at 1, 2, 3 and 5 seconds. Use signed or unsigned integer or real floating dtypes. Replay checks the original batch before the bank converts it to float64. Masked arrays and other subclasses invalidate the window.

Projection coordinates (Python integers or floats) and predictor coordinates must be finite and exactly representable as float64. For example, `2**53 + 1` would round during association while retaining its original value in an integer subtraction during fitting. Replay rejects it. Arithmetic after conversion still uses ordinary floating-point precision.

Before assigning eligibility, replay checks each bank update, including gaps, late work and single tracks. Every supplied position, prior position and fitted velocity must be a finite pair. Each supplied forecast must have all four finite endpoint pairs. A nonfinite residual or three-second pair distance also invalidates the window. These checks cannot establish physical plausibility.

The bank holds 16 samples per track and expires a track after five consecutive misses. The extra clock table retains at most six timestamps. Results stream one tick at a time. Pair enumeration can be quadratic in active tracks.

Run `python -B -m unittest -v tests.test_camera_admission` for the [CPU fixtures](../tests/test_camera_admission.py). No decoding, time measurement, hardware validation, alerts or control. Public updates require two independent whole-tree code and plan reviews on the same revision. Experimental scoring needs a separately released study.
