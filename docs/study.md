# Running a reviewed study

The command line supports one trusted local operator and precomputed decision histories. No command downloads recordings, calls a remote service or grants access to a sealed site. Scripts validate files and keep receipts. A coordinator independently verifies identity, consent, reviewer independence, data rights, compute resources and previous use of holdouts. JSON fields are declarations. A person with write access can forge them or duplicate an output directory.

## 1 · Decide what a good result means

Write a private protocol in UTF-8. Give every attempt an ID, parent and signed owner. Describe the source, intended use, label definition, true physical site families and all derivatives. Freeze the adapter code, feature and time units, data manifest, control, selection rule, thresholds, confidence plan, stopping limits and precise future information excluded. Include study-specific checks for every specialist. Preserve the environment lock and Git revision with this protocol.

Before fitting, nominate a reviewer and define pass, fail and unknown for every required measure.

| Question | Required evidence beyond a successful run |
|---|---|
| Is the data usable? | Count independent sites, actors, events and hours before and after filtering. Audit randomly sampled clips separately from hard cases. Resolve missing labels, clocks, lineage, duplicates and disagreements with original evidence. |
| Is there enough of it? | Plan nested group counts, capacities, multiple seeds, effective exposures, target margins and uncertainty by independent unit. Explain gaps in support and compare compute fairly. |
| Is learning healthy? | Require a known-answer replay, bad-input trap, optimization and checkpoint traces, frozen readouts, nuisance controls, counterexamples and a reproducible inference profile. |
| Is validation useful? | Freeze denominators, slices, calibration checks, shot budget and downstream criteria. Report transfer to development sites unfamiliar during fitting. |
| Can an exam answer the claim? | Keep separate independent sites. Have a custodian establish support, timing, target validity and split integrity without revealing answers. Define a failed-exam disposition. |

Unknown evidence blocks promotion. An irrelevant check needs an explicit rationale agreed before launch. The learning window stays mandatory for controls and failed runs. Reserve separate unseen sites for specialist tests and the full pipeline. Retire an exposed site from future confirmatory claims.

## 2 · Freeze inputs without opening test examples

Create a private folder with `train.npz` and `val.npz` in the [contract](contract.md). A custodian keeps the test file elsewhere and supplies only its digest. Split whole sites before generating histories. Assign channel zero to the intended evidence and channel one to a comparable control feature. Define both probe labels in writing. Review raw sources for near-duplicates, time alignment, missing objects and physically impossible inputs. Automated checks can only compare the supplied IDs and identical available histories across splits.

Copy a recipe for the study. A null tolerance selects one binary target. A positive tolerance selects a Euclidean vector error in metres. Keep the stage, title, units and task consistent. For a different objective, change the adapter, scorer, examples and tests together and submit a new revision for review.

```sh
python run.py freeze --recipe plans/S4.json --protocol ../study.md \
  --inputs ../private/S4 --test-sha "$TEST_DIGEST"
```

This writes `plan.json` once and prints a digest of its canonical JSON. It binds the text, input digests, settings, runtime source and environment. It excludes documentation and tests, so archive the exact Git tree and reviewer evidence separately. The CLI uses one CPU tensor thread. The output budget counts total usable training examples across epochs and trials, including repeated exposures. It excludes preflight, validation, diagnostics and examination. Budget those separately and enforce wall time, disk and device limits externally. A split is limited to 512 MiB compressed and unpacked. See [dimension and matrix limits](../lab/plan.py). These ceilings do not guarantee a job fits RAM.

## 3 · Approve one revision

Three independent reviewers take turns on the same bytes. Each records their own initial hypothesis and disconfirming check before reading the others' decisions. The seats cover methods, failure analysis and reproduction in order. No author votes. A hold or revision breaks the streak. Preserve objections, repair defects and restart the affected gate. Keep previous attempts and review timestamps in a private ledger. After three consecutive approvals, an authorized operator supplies `approval.json` alongside the plan. Replace every placeholder with authentic values. Evidence fields contain distinct SHA-256 values of signed review files.

```json
{
  "plan": "PLAN_DIGEST",
  "author": "AUTHOR_ID",
  "rights": true,
  "authorized": true,
  "reviews": {
    "methods": {"reviewer":"A","vote":"APPROVE","plan":"PLAN_DIGEST","evidence":"DIGEST_A"},
    "failure": {"reviewer":"B","vote":"APPROVE","plan":"PLAN_DIGEST","evidence":"DIGEST_B"},
    "reproduction": {"reviewer":"C","vote":"APPROVE","plan":"PLAN_DIGEST","evidence":"DIGEST_C"}
  }
}
```

## 4 · Fit, compare and lock

Choose one command. A suite expects S1 to S7 subfolders with separate approved plans. It stops on the first failure.

```sh
python run.py train --inputs ../private/S4 --out ../study-one
python run.py suite --inputs ../private --out ../study-seven
```

In the second layout the equivalent of `../study-one` is `../study-seven/S4`. Read `fit/index.html`. Keep the **fit** manifest digest with the custodian. Each run retains membership, tensor weights, predictions, diagnostics and a private event log. The exam only evaluates the selected full-data configuration on its original seeds. No validation threshold or model changes are permitted after release.

## 5 · Open one local exam slot

Have the custodian provide the test file and a separate release document.

```json
{"fit":"FIT_MANIFEST_DIGEST","test":"TEST_DIGEST","custodian":"CUSTODIAN_ID","release":true}
```

```sh
python run.py examine --run ../study-one --inputs ../private/S4 \
  --test ../custody/test.npz --release ../custody/release.json
```

The exam creates a new `exam` directory before reading any test cases. That directory consumes the slot even if the file fails verification. It has a separate report and digest. A prepared suite's earlier manifest excludes each later exam directory. Preserve and verify exam digests separately. A demo's suite manifest includes its generated exams. Keep answers, case-level records and reports in custody. Never give them to a model developer for tuning.

## 6 · Close honestly

Three fresh reviewers check the final evidence against the original plan. A pass here can also endorse a negative finding. A failed or inconclusive result grants no deployment authority. This toolkit never promotes a model.

Use a new directory for every attempt. A handled failure keeps the error and last completed epochs. A hard kill or disk error can leave a stale live view and missing manifest. Treat it as interrupted. Record the cause and retain the directory. No automatic resume, silent backend change or test retry is permitted. Checkpoints are for inference and diagnostics only. Restart training from its seed after a reviewed repair. Never execute untrusted checkpoints, even with tensor-only loading.
