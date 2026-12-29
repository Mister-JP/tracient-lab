# Replaying the development samples

Use this branch to ask whether previously fitted models behave differently on new recordings. The command block needs a [private study configuration](replay.md#private-study-configuration). For a public checkout, start with the [offline tests](replay.md#try-it-on-cpu). You need the separately authorized inputs, their inventory and, for sequence models, the exact frozen training archive. Nothing here obtains data, trains weights, opens a reserved site or qualifies a model. The small fixture tests run without the private inputs.

Install the pinned requirements from the repository root in a fresh Python 3.12 environment. The reference machine used Apple Silicon. Set DATA to a private sample directory, RECEIPT to its separately trusted input.sha256, ARCHIVE to the original local training archive, and OUT to a new private directory outside the checkout. Run these commands from the repository root in a shell that stops on error.

```sh
set -eu
umask 077
: "${DATA:?absolute path}" "${ARCHIVE:?absolute path}" "${RECEIPT:?absolute path}" "${OUT:?new absolute path}"
python -B -m unittest tests.test_traffic_data tests.test_transfer tests.test_return_pilot tests.test_sensor_pilot tests.test_vision_pilot
(cd "$DATA" && shasum -a 256 -c "$RECEIPT")
(cd "$DATA" && python - "$RECEIPT" <<'PY'
from pathlib import Path
import sys
names = [Path(line[66:]) for line in Path(sys.argv[1]).read_text().splitlines()]
paths = list(Path(".").rglob("*"))
if (len(names) != len(set(names)) or any(p.is_symlink() for p in paths)
        or set(names) != {p for p in paths if p.is_file()}):
    raise SystemExit("Inventory differs from the approved sample tree")
PY
)
mkdir "$OUT"
python -m lab.benchmark --archive "$ARCHIVE" --data "$DATA" --out "$OUT/motion.json" --device mps
python -m lab.vision_pilot --data "$DATA" --output "$OUT/vision"
python -m lab.sensor_pilot --data "$DATA" --output "$OUT/sensors.json"
python -m lab.return_pilot --archive "$ARCHIVE" --data "$DATA" --out "$OUT/return.json" --device mps
```

Use `--device cpu` for motion on a CPU host. To examine one motion source, append e.g. `--sources FUT3`. The vision command tries MPS when available and records a CPU retry for an unsupported MPS operation. The comparison includes image loading and host transfers. These timings do not describe a live queue.

## Inputs

Each key denotes a directory immediately under DATA. Use only the inventoried files, with no extra matching tables. Compare the entire inventory before replay. Treat any substituted file, expanded glob or changed sample as a new experiment. Validate archives and bound sizes before staging. These readers expect trusted local copies. The scripts do not give permission to redistribute inputs or results.

| Directory | Expected contents |
|---|---|
| VIS1, VIS12 | MuVi view 1 and view 2, left images from sequence 0001, six-digit PNGs at frames 10, 60, 110, 160 and 210. Place ground_truth.zip under VIS1. |
| VIS3, TV1 | FishEye8K train.json and camera 3 PNGs listed in `vision_pilot.FISH`. The two official Faster R-CNN checkpoints named in `vision_pilot.WEIGHTS` go under TV1. Hash checks precede deserialization. |
| FUT1 | Nashville prefix, 10,000,000 bytes in the file `prefix`. Keep only complete records. The actor list is partial. |
| FUT2 | EPFL D1_AM1_F2.csv and D1_AM2_F1.csv in separate coordinate frames. |
| FUT3 | Two DLR trajectories_*.csv blocks. Preserve each original clock. |
| FUT4 | One public varieD trajectory_sample_*.csv. Cite [Ahmed et al. (2026)](https://doi.org/10.3390/geomatics6050119) and [the data](https://doi.org/10.5281/zenodo.22894595) in results. |
| FUT5 | AV2 training tar, 30,000,000 bytes in `prefix`, first 25 complete scenarios. |
| WRN3 | Lankershim-only NGSIM CSV in `lank.csv`, first 24,000 rows by global time, vehicle ID and frame ID. |
| WRN5 | FLUID v1 derived_data.zip, one trajectory table named in `traffic_data._FLUID`. |
| VIS2, POS2, POS3 | LUMPI Measurement 4 Label.csv, Aveiro cam.csv and V2X-Radar-C training archive prefix (the 10,000,000-byte file named `prefix`), respectively. |
| SIG1, SIG3, WRN4 | Utah Department of Transportation SMART Grant Final Dataset.zip, Salzburg signals.zip and Győr safety.csv, respectively. |

For a new source implement a scene reader in `lab.traffic_data`. Test time units, point definition, gap policy, duplicate times, observation masks and identity scope before using it. Each scene carries tracks, an optional forecast time and permission to use peer context. A track represents an uninterrupted interval. Keep source and time boundaries intact. Validate past-only inputs by removing future rows. An offline tracker may itself look ahead.

## Interpreting a replay

Return matching uses the same EPFL and Lankershim coordinates as the forecast. For LUMPI, the [author SDK](https://github.com/St3ff3nBusch/LUMPI-SDK-Python#labels) describes corrected records, timing and point counts. Exclude every identifier with a duplicated timestamp and require positive visibility. After an artificial gap of at least 0.8 seconds, choose between the two nearest candidates of matching class or abstain. Check the number of mistaken links when the recorded ID is absent, as well as correct recoveries when present. These tasks do not use camera appearance or establish identity across cameras.

Sensor checks report ambiguous keys, speed availability, complete archive members, message ordering, same-state persistence and indicator counts. The Salzburg control repeats the current green versus other state after three seconds. Divide the sum of the two diagonal counts by the sum of all four counts. The separate start count includes instants with incomplete follow-up. A high score can coexist with zero correct changes. No camera-to-transmitter association is inferred.

Motion uses six past positions for the velocity fit, two seconds of history for the model, and separately fitted corrections at four horizons. An input can use the nearest unique peer within 25 m only when both have eligible histories at the same issue time. The zero-peer test removes all peer channels for the chosen models. The movement split uses fitted speed of at least 1 m/s. Each horizon has its own known-endpoint denominator. Count losses to follow-up. Count two-metre hits independently per seed before averaging. Keep source results separate. Training fractions select groups and need not match the fraction of rows.

The proximity target asks whether two initially separated reference points come within four metres on any of fifteen future ticks. Directed examples may repeat. Report true and false calls at the locked threshold together with squared probability error. A low error can hide missed positives. The supplied point can differ by release. Lankershim Global_X and Global_Y describe the front centre of the vehicle. This convention applies to motion, return and proximity. This proxy cannot establish collision or warning performance.

Detection counts same-class one-to-one matches at confidence and overlap of at least 0.50. Use the saved private inspection panels alongside the raw assignment record. Missing labels and the mixed Bike class make precision and identity claims unsafe. The original tile model needs consecutive images with a different target, so these are frozen detector baselines.

For an arithmetic cross-check of the motion control and endpoint availability, run the following with the same DATA and OUT.

```sh
python -c 'import sys; from pathlib import Path; from tests.test_transfer import recount; recount(*map(Path,sys.argv[1:]))' "$DATA" "$OUT/motion.json"
```

Keep the uncertainty and exposure record with any analysis. Submitting new training runs or designating an exam pool requires separate data and a separate decision.
