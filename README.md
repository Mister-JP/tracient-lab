# Tracient Lab

**Cycle III** · [Run the CPU fixtures and follow a forecast through the code](docs/replay.md). This guide covers return matching, learned motion, two-camera replay and the limits of the proximity checks.

[Training and transfer roadmap](docs/cycle-iii.md) · [The seven specialist challenges](docs/specialization.md). These are study designs. The research relay holds the current assignments and approvals separately.

[Replay the frozen models on private development samples](docs/sample-transfer.md) · Input contracts, commands and limits. Private pilots and motion replay require a [separately reviewed configuration](docs/replay.md#private-study-configuration). The original sequence demo below runs separately.

[Cycle II research plan](docs/cycle-ii.md) · [Seven specialist comparisons](docs/specialists.md) · [Learning experiments](docs/learning.md)

Cycle II records the preceding design. The commands below still run the original sequence lab. They cannot start the research programme or unlock an evaluation site.

A small PyTorch lab for asking what a model learned from a timed sequence. Every training attempt writes a **learning window**. You can see who was counted, what the model could see, how its internal features changed and whether a simpler model did as well on the same cases.

The built-in examples are generated. A run trains real models on small feature sequences. Its scores describe those examples only. The lab ships without street footage, field labels or trained weights. It neither controls traffic nor measures the performance of a complete road safety system.

## Setup

Use Python 3.12, a local filesystem with hard links and a fresh output path. The pinned environment was exercised on Apple Silicon. Use a trusted machine and keep study outputs outside source control.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --only-binary=:all: -r requirements.txt
```

For Cycle III, continue with the [CPU fixtures](docs/replay.md#try-it-on-cpu).

## Run the original sequence demo

```sh
python -B -m unittest tests.test_data tests.test_metrics
python run.py demo --out ../lab-example
```

Open **`../lab-example/index.html`** directly in a browser. The local page refreshes every five seconds during work. Click a stage, then a seed. Follow a missed decision and inspect the corresponding training trace. After selection, the transfer column measures performance on separate development sites. The exam column opens an independent set of generated cases. The S4 example intentionally lacks night observations at one site, so you should see an UNKNOWN check. Demos always exercise the exam code. A reviewed study cannot advance on an unresolved development check. The only terminal records you need to retain separately for verification are the folder names and SHA-256 values printed at closure.

The two named modules check input contracts and scoring. The separate browser check in `tests/test_browser.py` is optional. It runs when Playwright is installed and requires a local Chromium installation for that Playwright version. It verifies a partial checkpoint report after a simulated read error.

For one stage use `python run.py demo --stage S4 --out ../indicator-example`. The default checks CUDA, then Apple MPS, then CPU. It tries forward, backward, Adam and inference on disposable tensors for each model width. All members of a comparison use one backend. An explicit `--device cpu`, `--device cuda` or `--device mps` pins a demo. An unavailable pinned device or a failure during fitting stops the attempt. File checks, small diagnostic solves and reports use CPU. Tiny jobs can finish faster there.

## What the seven recipes exercise

Each [recipe](plans/) supplies one stage to the same script. Across the suite there are 84 fits. Each stage has a linear baseline and two transformer widths, two seeds and two training fractions. Each fit lasts three epochs. Settings are deliberately small to catch mistakes cheaply.

| Stage | Generated exercise | What still needs independent field evidence |
|---|---|---|
| [S1](plans/S1.json) · Detection | Decide presence from noisy region features | Exhaustive detection and localization from raw images |
| [S2](plans/S2.json) · Association | Match two views from a discrepancy history | Stable IDs, switches, handovers and occlusions |
| [S3](plans/S3.json) · Position | Estimate current XY within 1 m | Surveyed coordinates, clock accuracy and speed |
| [S4](plans/S4.json) · Lamps | Separate pulsing from steady brightness | Which lamp, direction, glare, braking and early notice |
| [S5](plans/S5.json) · Road rules | Combine a phase with a lane condition | Real lane permissions and signal assignments |
| [S6](plans/S6.json) · Forecast | Estimate a three-second endpoint within 3 m | Full paths, alternatives, calibrated probabilities and interactions |
| [S7](plans/S7.json) · Warning | Classify a simulated co-arrival | Useful warning time, missed conflicts and false alerts per hour |

The examples are independent exercises. No upstream model feeds the next stage. A system evaluation needs a reviewed replay adapter linking all stages with timestamps and the same actor identities.

## Read the evidence

- [Experiment interface](docs/contract.md) defines shapes, clocks and missing observations.
- [Requirements and tests](docs/coverage.md) connects the original research questions to executable checks and identifies what still needs specialist adapters.
- [Study procedure](docs/study.md) covers private inputs, independent reviews, compute limits and test custody.
- [Measurement guide](docs/measurements.md) explains selection, paired comparisons, internal checks and limitations.
- [Tests](tests/) include hand-counted scores, attempted leakage, corrupted artifacts, missing reviews, interrupted training and a separate exam.

Use `python run.py --help` for the commands. Each completed or handled failed phase gets a manifest. Verify it against the digest you kept separately.

```sh
python run.py verify --folder ../lab-example --sha "$SAVED_DIGEST"
```

A verified failed run is still a failed run. A completed run still needs evidence review. All files in a run, including its HTML and logs, are private by default. Use only trusted local inputs. File hashes check consistency and cannot authenticate who produced the data.

[MIT license](LICENSE) for this code and documentation. Dependencies and externally supplied data retain their own terms.
