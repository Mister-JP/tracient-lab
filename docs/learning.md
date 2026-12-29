# Learning experiments · Can the model use what it knows?

[Programme](cycle-ii.md) · [Seven specialists](specialists.md) · [Measurement definitions](measurements.md) · [Implemented checks](coverage.md)

A forecast might be wrong because the input was noisy, the decision depended on information the model never received, or the model failed to use information it had. Start with a matched case that distinguishes two explanations. A visually organized embedding or a high probe score alone cannot decide between them.

## E05 · Trace the saved models

1. **Freeze the diagnostic population.** Use the same eligible cases at initialization, early, validation-selected and last checkpoints across seeds. Record layer, time step, masks, input units and model fingerprint. Retain examples from different sites and hard slices. Report unavailable checkpoints. Analyze models with different interfaces separately.
2. **Select concepts before inspecting plots.** Identify direct inputs, derived quantities and future outcomes separately. Reading speed from a model that receives speed is a control. Anticipating a later stop under matched approach speeds is a different question. A turn outcome never reveals a private intention.
3. **Measure what is encoded.** Check activation variance, singular values, effective rank, collapse, nearest neighbours from different events, and centred kernel alignment across aligned cases. Compare simple frozen-feature readers with raw inputs, shuffled labels and an untrained encoder. Fit probes on fit groups only. Score on held-out events and development sites. Probe nuisance features such as camera, background and recording style where targets are defined.
4. **Test what changes behavior.** Predict the direction of change first. Remove a real lamp patch and a similarly bright unrelated patch. Swap an activation between matched slowing and continuing examples and compare a same-state swap. Preserve dependencies between speed, position and derived inputs. Include no-op edits and independent natural examples. Unphysical interventions remain exploratory.
5. **Record what could disprove the explanation.** Repeat across seeds, lighting, actor classes and sites. Separate useful information from memorization, camera-specific clues and artifacts of the edit. Check unrelated abilities and the downstream decision.

## E06 · Separate volume, diversity, capacity and history

Proposed search space, subject to available groups and a reviewed compute budget. Plan a small screen first. Use the same actors, labels, eligible starts and issue times for paired comparisons. Record all arms, including a skipped arm and its reason.

| Question | Vary | Hold fixed |
|---|---|---|
| Does more evidence help? | 10%, 25%, 50%, 75%, 100% of whole training groups. Use multiple nested draws. | Architecture, validation, preprocessing and selection |
| Does diversity matter? | Distinct journeys and locations versus repeated examples from fewer groups | Total exposures, target balance where feasible, compute |
| Does capacity matter? | Linear control and widths 16, 32, 64, 128. Try depths 2, 4, 6 separately. | Group memberships, history, optimizer policy and comparable budget |
| Does the architecture matter? | Linear, recurrent, temporal convolution and transformer | Same causal evidence and reporting population |
| Does history matter? | 0.5, 1, 2, 3 and 5 seconds where available | End time, forecast horizon and clock. Report lost starts and common starts. |

For the proposed screen use three optimizer seeds. Confirm finalists with at least five, preserving the original three. A group draw is distinct from an optimizer seed. Report both sources of variation. Choose by the locked validation rule. Never pick a seed, site or checkpoint using transfer scores. Check learning versus examples and versus elapsed compute. A capacity comparison must include actual parameter counts, tokens, updates, memory, timing and batch shape.

**What the runner actually scores.** [The transfer loop](../lab/experiment.py) evaluates the selected full-data configuration and its seed-matched linear control. Partial-volume arms support validation curves. They have no automatic transfer measurements. To claim how transfer scales, predeclare which fixed arms to score in a separate reviewed evaluation, lock selection first and use only transfer-development sites. Never use the protected exam for this comparison.

**Concrete budget example.** The [recipe validator](../lab/plan.py) caps a recipe at 128 fits and 4,096 fit-epochs, with an additional training exposure limit. One linear control plus widths 16 and 32, three seeds, fractions 25%, 50%, 100% and two group draws is 3 × 3 × (2 × 2 + 1) = 45 nominal fits. The full fraction runs once per seed and architecture. Rounded group counts may coincide. Verify the realized grid before launch. All four widths plus a control, five fractions, two draws and three seeds would request 135 fits and exceed the cap. Narrow the comparison under review. Do not split a search to bypass a resource ceiling. The current runner requires separate approved implementations for recurrent and convolutional controls.

**Decide what to try next.** If additional independent groups beat repeats, test data efficiency. If fit improves but transfer deteriorates, investigate shortcuts and regularization. If nothing fits, test tiny verified cases and gradients. If a clean input restores performance, fix the measurement first. If the verified history still permits several futures, test calibrated alternatives and missing context. A two-point curve alone cannot establish a scaling law.

## E07 · Change one mechanism at a time

| Candidate | Contrast and failure check |
|---|---|
| Auxiliary supervision | Add one physical or behavioral target to the same backbone. Compare against the identical primary loss alone and check label availability. |
| Masked reconstruction | Reconstruct missing past observations. Test natural outages as well as artificial masks. |
| Future representation prediction | Use future information as a training target only. Recompute earlier outputs after changing future rows. |
| Contrastive learning | Associate verified same-participant views. Include similar nearby actors as hard negatives and test site leakage. |
| Geometry-aware learning | Change viewpoint consistently with calibration. Confirm predictions transform appropriately in world coordinates. |
| Curriculum and augmentation | Change order or one plausible augmentation at a time. Match examples, compute and final difficulty. |
| Distillation | Audit the teacher's permissions and exposure. Match a label-only student and remove the teacher at inference. |
| Activation editing | Try reversible direction edits with matched random directions and equal magnitude. Repeat off the discovery set. |
| Weight editing | Only after replicated behavioral evidence, use a disposable copy. Bound the update, compare with normal fine-tuning and verify restoration and unrelated tasks. |
| Combination | Test each supported change individually, together and removed from the combination. Record interactions and negative effects. |

For every trial keep a live and frozen record of data coverage, optimization, representations, behavior, validation and transfer, and runtime. Include successful, failed, interrupted and inconclusive attempts. Predeclare missing-evidence handling, exit criteria and downstream costs. A shift in representation only warrants adoption if held-out behavior improves under the agreed controls.
