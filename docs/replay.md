# Cycle III · From an observation to a forecast

[Lab](../README.md) · [Research plan](cycle-iii.md) · [Earlier pilots](sample-transfer.md) · [Return matching](association.md)

Two offline experiments ask where a forecast can go wrong. One hides part of an existing track and tests whether the model finds the same actor again. The other starts with two videos and estimates tracks from images. They share a motion model. Only the first tests the learned return classifier.

## Try it on CPU

Follow [Setup](../README.md#setup) for Python 3.12 and the [pinned dependencies](../requirements.txt). Use a temporary directory outside the checkout and OpenCV with MP4 read/write support. Run these commands offline from the repository root with the environment active.

```sh
python -B -m unittest tests.test_traffic_data tests.test_transfer \
  tests.test_return_pilot tests.test_sensor_pilot tests.test_vision_pilot
python -B -m unittest tests.test_association tests.test_association_report \
  tests.test_motion_sources tests.test_motion_train tests.test_motion_replay \
  tests.test_camera_stream tests.test_camera_tracks tests.test_camera_score \
  tests.test_camera_driver
```

The first command checks the earlier readers and pilots. The second covers association, motion and cameras. Expect `OK` after each. The [motion test](../tests/test_motion_replay.py) fits small models and replays invented tracks with fixture-specific input checks. The [camera test](../tests/test_camera_driver.py) encodes and decodes tiny movies, substitutes both model loaders, seals predictions, then creates the reference labels. Corrupted files and inconsistent delivery records should fail inside the tests. These checks cannot validate detector accuracy or accelerator speed.

To keep an example for inspection, run this in a POSIX shell. Each invocation creates a fresh directory and prints its path first.

```sh
(
  set -eu
  umask 077
  root=$(mktemp -d)
  echo "$root"
  python -B -m tests.motion_fixture "$root/example" --device cpu > "$root/log"
  seal=$(awk '/^Synthetic manifest / {print $3}' "$root/log")
  python -B run.py verify --folder "$root/example/out" --sha "$seal"
)
```

Expect `Integrity verified. Recorded status complete`. Under the printed directory, open `example/out/index.html` and choose a fit. The [fixture](../tests/motion_fixture.py) runs two tasks × two model widths × two seeds for two epochs each.

**A failure to look for.** At 2.8 seconds the original actor ranks fifth by projected distance. Only four candidates reach the classifier. Even a perfect classifier cannot choose that actor. The [training test](../tests/test_motion_train.py) checks that all four labels are negative.

## Private study configuration

The CPU checks above work as distributed. Some real-data commands deliberately stop because the repository omits private input digests, case selections and reference counts. A missing archive lock produces an expected SHA-256 error. For a new authorized study, configure only a separate private copy before review. Keep those changes out of public Git history. Use independently verified, frozen records and lowercase SHA-256 hex digests.

| Module | Required values in place of `None` |
|---|---|
| [benchmark](../lab/benchmark.py) | `LOCK` is the digest of the approved archive's `lock.json`. Return matching, association and its report share this lock. |
| [vision_pilot](../lab/vision_pilot.py) | `SAMPLE` is the digest of the sorted JSON manifest constructed in `inputs`. For the private inspection sheets, `EXAMPLES` maps `muvi`, `fish` and `missing` to sequences of (zero-based frame list index, label ID) pairs. Use `None` as the ID on unlabelled frames. The sheets do not choose which labels are scored. |
| [motion_replay](../lab/motion_replay.py) | `DATA` maps each source-relative path in [association.FILES](../lab/association.py), including its source directory, to a digest. `TRAINING` maps `fit` and `tune` to the approved input index digests. `EXPECTED` maps each source to the frozen `support` record with `starts`, `status`, `hard`, `broken`, `known` and `order`. |

Freeze the configuration before fitting. Editing any lab module changes the runtime fingerprint. Review the exact code, permissions, input inventory, compatible model releases and execution limits together. Never derive expected values from the run being checked. Sensor and camera tools have separate input requirements. No private configuration or data access is needed to read the code.

## Recorded tracks

1. [Source readers](../lab/motion_sources.py) validate inventories and clocks for OpenDD fitting and R-LiViT tuning. [Association](../lab/association.py) takes eleven positions over two seconds, hides the intervening motion and looks for a same-class contact 0.80–1.15 seconds later. A contact is a candidate position. The [earlier comparison](association.md) uses separate frozen models. Its [audit](../lab/association_report.py) checks agreement with the pilot.
2. [Sampling](../lab/motion_samples.py) keeps difficult choices and separates observations from supervision. [S2](../lab/motion_models.py) scores up to four candidates. S6 learns the correction to a constant-velocity forecast from a **correct** contact at training time. It predicts positions 1, 2, 3 and 5 seconds after contact. S6 tuning uses the three-second horizon.
3. [Training](../lab/motion_train.py) compares linear and transformer fits, choosing full-data widths by mean validation loss across seeds. [Learning windows](../lab/motion_window.py) retain membership, checkpoints, feature probes and validation predictions. The full schedule is larger than the fixture.
4. [Decisions](../lab/motion_decisions.py) compare independent choices with one-to-one assignment. A wrong link can move the entire forecast. [Replay](../lab/motion_replay.py) saves direct predictions for all sources before joining outcomes. [Scoring](../lab/motion_score.py) distinguishes endpoints within 2 m from hits that also recover the right identity. A missing prediction misses a known endpoint. Unknown futures stay separate. The correct-contact replay uses hindsight.

In the replay tables, start with `links.csv` for missing or wrong identities, then `forecasts.csv` for each horizon. Use `changes.csv` for paired gains and losses. Published IDs supply histories. Preprocessing can depend on later records, including a duplicate time that excludes an entire ID. These tracks cannot establish performance on incoming video.

## Two cameras

1. [Streaming](../lab/camera_stream.py) reads local frames in order at 5 Hz under two clock assumptions. Two frozen Faster R-CNN detectors run separately. [Geometry](../lab/camera_geometry.py) projects the box bottom or height-adjusted centre onto assumed planes. Fusion pairs compatible points within 2 m and keeps unmatched observations. An in-frame projection can still be occluded.
2. [Tracking](../lab/camera_tracks.py) assigns nearby observations by class and distance, keeps held estimates distinct from measurements and expires lost tracks. Short and long velocity fits supply baselines. Only the primary fused variant uses learned S6, with eleven observed samples ending one second before a current measurement. Lamp and road-rule inputs remain unknown.
3. [Prediction and scoring](../lab/camera_driver.py) run separately. Prediction accepts no reference argument. [The scorer](../lab/camera_score.py) matches measured tracks before held tracks to a common reference roster. It checks identity continuity separately and retains each forecast's original match. Compare hits over all known futures with hits over issued forecasts to see the cost of missing answers.
4. [Timing](../lab/camera_service.py) simulates arrivals every 200 ms and drops arrivals while busy. This calculation uses offline stage timings. It neither feeds drops back into tracking nor measures end-to-end delivery.

### What counts as a close pair?

| Experiment | Distance between reference points |
|---|---|
| [Earlier transfer](../lab/transfer.py) | A unique nearest peer starts over 4 m and at most 25 m away, then comes within 4 m at any of fifteen future ticks. |
| Recorded-track replay | Within 4 m at exactly three seconds for simultaneous starts initially within 25 m. Positive credit also requires both identities. |
| Camera replay | Within 2 m at exactly three seconds. Inspect missing answers and unmatched tracks separately. |

These definitions cannot be pooled. Two paths can cross between samples. Point separation alone cannot establish physical contact, collision probability or warning lead time. The camera decision always abstains and issues no action.

## Evidence and compatibility

- Keep the printed manifest digest independently of its folder. [Verification](../lab/records.py) compares that digest and the file inventory. Check `run.json` for completion and `events.jsonl` for failures. A verified failure is still a failure. Times and digests can differ across runs. Hashes cannot authenticate the producer.
- Motion replay requires matching input hashes, the expected cases in order, a complete training matrix and the **same runtime fingerprint** as training. That fingerprint covers `run.py`, requirements, the lab Python modules and the report template. Adding a module can invalidate an older fit. Preserve the matching source revision. Never edit a seal to force compatibility.
- [Camera evidence](../lab/camera_evidence.py) binds the current code, calibration, video, detector and motion release digests. The motion loader checks feature version, model and engine code, and checkpoint integrity. Camera prediction requires a non-synthetic release and native Apple MPS. Scoring checks the prediction seal, order and timing before opening the reference, then writes a separate seal.

A checkout supplies code and generated examples. Full replays require separately authorized recordings, calibration, tables, trusted input inventories and compatible weights. The [pilot source list](sample-transfer.md#inputs) describes the development formats. Keep inputs, outputs and fitted weights private. The [MIT license](../LICENSE) covers this repository's code and documentation. Check each dataset, detector weight and dependency for its own access, attribution and redistribution terms.
