# Separating motion estimates from the choice of future

This is development code. The reference-only experiment, the live motion rule and the learned forecast serve different purposes. No interface in this branch is a traffic controller.

- [Motion](../lab/motion_intervention.py) exposes a causal estimate of a change in speed and a separate diagnostic. Use `response` immediately after a measured tracking step. Pass the same track ID's internal motion history, raw bank row and stable prediction. The comparator preserves the base support and can lose accuracy if smooth position drift resembles acceleration.
- **Scoring process only.** `substitute` requires current observed support and a recorded past for the same actor at each measured tick. Its four outputs replay the measured path, a translation to the recorded origin, recorded motion from the measured origin and recorded positions. Verify those assignments independently. The function cannot check that the reference points belong to the same physical vehicle. A tracker with no match stays missing. Never send a diagnostic result, held-out coordinate or downstream reference flag into live inference.
- [Path choice](../lab/choice_net.py) ranks six possible futures with attention over actors. Provide real six-point histories at 5 Hz, XY in metres centered at the current focal location. Use [scene_inputs](../lab/scene_samples.py) to supply at most two neighbors. Reset at a gap. All path coordinates are displacements at 1, 2, 3 and 5 seconds. Add the measured origin once. If no direction can be estimated from movement, the bank cannot know which way a stopped car will depart.
- [Training](../lab/scene_train.py) retains the earlier residual-network behavior for its original names. For the standard choice arms, cross-entropy optimizes the index of the path closest at three seconds. Equal distances prefer the earlier path. The separate `choice_hit` objective rewards all unique three-second endpoints within two metres. Its normalized scores express relative support among paths. The per-horizon smooth L1 errors are diagnostic. An accurate nearest-index prediction still misses if the bank lacked a good path. A credible study needs both the full-roster first choice and the best available path as a hindsight bound.

Use a fresh, local output folder for every trial. The tests exercise these modules on invented data and require no external files or downloads.

    python -B -m unittest tests.test_motion_intervention tests.test_choice_net
    python -B -m unittest discover -s tests -t . -q

Input preparation, study-specific gates, lineages, weights, logs and private scoring are intentionally outside this code repository. A passing unit test verifies software behavior on those fixtures. It gives no evidence of real-world deployment readiness.
