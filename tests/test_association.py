"""Invented clocks and constant mock outputs. No model or real sample required."""

import hashlib
from itertools import product
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from lab import association as a
from lab import return_pilot as pilot

STEP = 100_000
FRAME = 2_800_000


def past(actors=(("A", 0),)):
    return [(i * STEP, name, 1, x, 0, True) for i in range(21) for name, x in actors]


def at(name="A", x=0, t=FRAME, kind=1, visible=True, y=0):
    return (t, name, kind, x, y, visible)


def inputs(records):
    df = pd.DataFrame(records, columns=["t", "id", "kind", "x", "y", "visible"])
    return (
        df,
        df.t.to_numpy(),
        df[["x", "y"]].to_numpy(),
        STEP,
        "id",
        "kind",
        df.visible.to_numpy(),
    )


def mock_predictions(x):
    yield (32, 1, 7, True), np.clip(1 - x[:, 0, 4] / 4, 0, 1).astype(np.float32)
    yield (32, 1, 41, True), np.full(len(x), 0.5, dtype=np.float32)


def run(records):
    return a.evaluate([a.prepare(*inputs(records))], mock_predictions)[0]


def enumerate_optima(scores):
    possible = []
    for picks in product(range(-1, scores.shape[1]), repeat=len(scores)):
        linked = [r for r in picks if r >= 0]
        if len(set(linked)) < len(linked):
            continue
        value = [scores[i, r] for i, r in enumerate(picks) if r >= 0]
        if all(v >= 0 for v in value):
            # Integer examples. Prefer more links only at equal utility.
            possible.append(((sum(value), len(linked)), picks))
    high = max(v for v, _ in possible)
    solutions = [p for v, p in possible if v == high]
    choices = [set(col) for col in zip(*solutions, strict=True)]
    return (
        [next(iter(c)) if len(c) == 1 else -1 for c in choices],
        [len(c) > 1 for c in choices],
    )


class AssignmentTest(unittest.TestCase):
    def test_joint_vs_exhaustive_including_equal_optima(self):
        for values in product((-1, 0, 1, 2), repeat=4):
            score = np.reshape(values, (2, 2))
            slots = np.array([[0, 1], [0, 1]])
            pick, tie = a.assign(slots, score)
            expected, ambiguous = enumerate_optima(score)
            np.testing.assert_array_equal(pick[:, 1], expected)
            np.testing.assert_array_equal(tie[:, 1], ambiguous)

    def test_competing_ties_for_unmatched_and_reordered_rows(self):
        slots = np.array([[3, 5], [5, 3], [1, 4]])
        costs = np.array([[2.0, -1.0], [-1.0, 2.0], [1.0, 0.0]])
        for order in ([0, 1, 2], [2, 1, 0]):
            pick, tie = a.assign(slots[order], costs[order])
            np.testing.assert_array_equal(pick[order, 1], [-1, -1, 0])
            np.testing.assert_array_equal(tie[order, 1], [True, True, False])
        near = a.assign(np.array([[0, 1]]), np.array([[2.0, 2.0 + 1e-13]]))
        np.testing.assert_array_equal(near[0], [[1, -1]])

    def test_invalid_edges(self):
        with self.assertRaisesRegex(ValueError, "duplicate"):
            a.assign(np.array([[2, 2]]), np.array([[1, 0]]))
        with self.assertRaisesRegex(ValueError, "finite"):
            a.assign(np.array([[2]]), np.array([[np.nan]]))

    def test_wrong_assignment_harms_original_actor_forecast(self):
        # A and B independently claim B. A has the only viable second choice.
        rows = past((("A", 0.0), ("B", 0.4)))
        rows += [at("A", -1.8, FRAME + i * STEP) for i in range(11)]
        rows += [at("B", 0.4 + 10 * i, FRAME + i * STEP) for i in range(11)]
        data = run(rows)
        independent, joint = data["choice"][:, 0, 1].T
        np.testing.assert_array_equal(independent, [0, 0])
        np.testing.assert_array_equal(joint, [1, 0])
        np.testing.assert_array_equal(data["truth"], joint)
        np.testing.assert_array_equal(data["hard"], [True, False])
        np.testing.assert_array_equal(data["broken"], [True, True])
        np.testing.assert_array_equal(data["known"], [[True, False, False, False]] * 2)
        self.assertAlmostEqual(a.forecast(data, independent)[0, 0, 0], 0.4)
        self.assertAlmostEqual(data["future"][0, 0, 0], -1.8)
        np.testing.assert_allclose(a.forecast(data, joint)[0, 0], data["future"][0, 0])
        self.assertTrue(np.isnan(a.forecast(data, np.array([-1, -1]))).all())
        with self.assertRaises(ValueError):
            a.forecast(data, np.array([3, 0]))

    def test_prediction_prefix_and_mutated_hidden_answer(self):
        records = past() + [at("A", 1), at("B", -2)]
        short = run(records)
        changed = run(
            past()
            + [at("B", 1), at("A", -2)]
            + [at("A", 1000, FRAME + i * STEP) for i in range(1, 11)]
        )
        full = run(records + [at("A", 300, FRAME + i * STEP) for i in range(1, 11)])
        for key in (
            "history",
            "velocity",
            "point",
            "distance",
            "slot",
            "choice",
            "utility",
            "probability",
            "tied",
        ):
            np.testing.assert_array_equal(short[key], changed[key])
            np.testing.assert_array_equal(short[key], full[key])
        self.assertNotEqual(changed["truth"][0], short["truth"][0])
        self.assertFalse(short["known"].any())
        self.assertTrue(full["known"][0, 0])
        self.assertNotEqual(changed["future"][0, 0, 0], full["future"][0, 0, 0])

    def test_missing_late_absent_hidden_and_boundary(self):
        for rows, status in [
            ([], 0),
            ([at(t=3_150_001)], 0),
            ([at("B", 2), at(t=FRAME + STEP)], 1),
            ([at("B", kind=2)], 1),
            ([at(visible=False)], 2),
            ([at(kind=2)], 3),
            ([at(t=FRAME - 1), at(x=2, t=3_150_000)], 4),
        ]:
            data = run(past() + rows)
            self.assertEqual(data["status"][0], status)
            self.assertFalse(data["known"].any())
            if status == 0 or not data["pool"][0]:
                self.assertTrue((data["choice"] == -1).all())
            else:
                # Exactly two metres and exactly 0.5 both pass.
                np.testing.assert_array_equal(data["choice"][0, :3], 0)
        self.assertEqual(run(past() + [at(t=3_150_001)])["next_us"][0], 3_150_001)
        self.assertEqual(len(run(past()[:10])["choice"]), 0)

    def test_future_support_stops_at_first_hidden_row(self):
        rows = past() + [at(t=i * STEP, visible=i != 49) for i in range(21, 79)]
        data = run(rows)
        np.testing.assert_array_equal(data["known"][0], [True, True, False, False])
        self.assertFalse(data["broken"][0])
        self.assertTrue(np.isnan(data["future"][0, 2:]).all())

    def test_rank_beyond_budget_and_identical_points(self):
        x = run(past() + [at(str(i), i) for i in range(4)] + [at(x=4)])
        self.assertEqual((x["pool"][0], x["truth"][0]), (5, 4))
        np.testing.assert_array_equal(x["truth_xy"][0], [4, 0])
        same = run(past() + [at(), at("B")])
        self.assertTrue(same["tied"].all())
        self.assertTrue((same["choice"] == -1).all())
        with self.assertRaisesRegex(ValueError, "boundary"):
            run(past() + [at(), at("B"), at("C")])
        with self.assertRaisesRegex(ValueError, "clock"):
            run(past() + [at(), at()])

    def test_motion_changes_relative_order_and_rotates(self):
        h = np.c_[np.arange(11), np.zeros(11)][None]
        p = np.array([[[14.0, 0.8], [15.0, 0.0]]])
        args = (h, p, np.array([0.8]))
        m, mixture = a.motion_scores(*args)
        self.assertGreater(m[0, 1], m[0, 0])
        self.assertGreater(mixture[0, 1], mixture[0, 0])
        axes = np.array([[0.0, 1.0], [-1.0, 0.0]])
        np.testing.assert_allclose(
            [m, mixture], a.motion_scores(h @ axes, p @ axes, args[2])
        )

    def test_pilot_feature_order_metrics_and_scene_separation(self):
        scenes, reference, original = [], [], []
        for scene, rows in enumerate(
            [
                past() + [at("A", 1.0), at("B", 0.1), at("C", 2.0), at("D", 4.0)],
                past() + [at("A", 0.1)],
                past(),
            ]
        ):
            args = inputs(rows)
            scenes.append(a.prepare(*args, scene=scene))
            r, f, _ = pilot.scene(*args)
            reference.extend(r)
            original.extend(f)
        generated = []

        def infer(x):
            generated.append(x)
            yield from mock_predictions(x)

        data, summary = a.evaluate(scenes, infer)
        np.testing.assert_array_equal(generated[0], original)
        self.assertEqual(len(generated[1]), 2)
        digest = hashlib.sha256(
            np.asarray([r[:4] for r in reference], dtype="U16").tobytes()
        ).hexdigest()
        self.assertEqual(summary["target_sha256"], digest)
        self.assertEqual(summary["gate"], pilot.metrics(reference))
        for (_, p), report in zip(
            mock_predictions(generated[0]), summary["trials"], strict=True
        ):
            self.assertEqual(report["all"], pilot.metrics(reference, p)["all"])
        np.testing.assert_array_equal(data["choice"][:, 0, 1, 1], [0, 0, -1])
        self.assertTrue(all(arr.dtype.kind in "bif" for arr in data.values()))

    def test_reject_nan_missing_model_and_bad_parity(self):
        x, ref = a.prepare(*inputs(past() + [at()]))
        with self.assertRaisesRegex(ValueError, "probability"):
            a.utilities(x, np.full((1, 2, 4), np.nan))
        with self.assertRaisesRegex(ValueError, "missing trial"):
            a.predict(x, lambda _: ())
        pred, digest = a.predict(x, mock_predictions)
        pred["choice"][0, 0, 1, 0] = -1
        with self.assertRaisesRegex(ValueError, "pilot choice drift"):
            a.parity(x, pred, a.targets(x, ref), digest)

    def test_never_reuse_output_directory(self):
        with tempfile.TemporaryDirectory() as folder:
            with (
                patch(
                    "sys.argv",
                    [
                        "association",
                        "--out",
                        folder,
                        "--archive",
                        folder,
                        "--data",
                        folder,
                    ],
                ),
                patch("sys.stderr"),
                self.assertRaises(SystemExit),
            ):
                a.main()
            self.assertEqual(list(Path(folder).iterdir()), [])

    def test_whole_id_filter_is_not_streaming(self):
        # Deliberate negative control. A late duplicate changes the raw roster.
        from io import StringIO

        header = "time,object id,score,class_id,visibility,3D box: center x,y\n"
        body = "".join(f"{i / 10},4,4,0,1,0,0\n" for i in range(29))
        early = header + body + "2.8,5,4,0,1,1,0\n"
        late = early + "4.2,4,4,0,1,2,0\n4.2,4,4,0,1,3,0\n"

        def count(text):
            x, _ = a.read_scene("VIS2", StringIO(text), 0)
            return len(x["pool"])

        self.assertEqual((count(early), count(late)), (1, 0))

    def test_saved_arrays_with_mock_inference(self):
        import os

        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            target = base / "out"
            lock = base / "lock.json"
            lock.write_text('{"completed":{"S2_return":"dummy"}}')

            def synthetic_scene(source, file, scene):
                return a.prepare(*inputs(past() + [at()]), scene=scene)

            with (
                patch(
                    "sys.argv",
                    [
                        "association",
                        "--out",
                        str(target),
                        "--data",
                        directory,
                        "--archive",
                        directory,
                        "--device",
                        "mps",
                    ],
                ),
                patch.dict(os.environ, {"PYTORCH_ENABLE_MPS_FALLBACK": "0"}),
                patch.object(a, "LOCK", a.records.digest(lock)),
                patch.object(a, "read_scene", side_effect=synthetic_scene),
                patch.object(
                    a.transfer,
                    "infer",
                    side_effect=lambda *args, **kw: mock_predictions(args[3]),
                ) as infer,
                patch.object(a.torch.backends.mps, "is_available", return_value=True),
                patch.object(a.torch, "set_num_threads"),
                patch("builtins.print"),
            ):
                a.main()
            report = a.records.read(target / "parity.json")
            self.assertTrue(
                all(c.kwargs["selected_only"] for c in infer.call_args_list)
            )
            for name, names in a.FILES.items():
                path = target / (name + ".npz")
                self.assertEqual(
                    a.records.digest(path), report["sources"][name]["sha256"]
                )
                with np.load(path, allow_pickle=False) as loaded:
                    self.assertEqual(loaded["choice"].shape, (len(names), 6, 3, 2))
                    self.assertTrue(all(v.dtype.kind in "bif" for v in loaded.values()))

    def test_moving_primary_and_all_forecast_horizons(self):
        rows = [at(x=0.2 * i, t=i * STEP) for i in range(79)]
        x, report = a.evaluate([a.prepare(*inputs(rows))], mock_predictions)
        self.assertGreater(report["gate"]["moving"]["correct"], 0)
        self.assertTrue(x["known"][0].all())
        np.testing.assert_allclose(x["velocity"][0], [2, 0])
        primary = x["choice"][:, 4, 1, 1]
        np.testing.assert_allclose(a.forecast(x, primary)[0], x["future"][0])
        # Motion is at its maximum. One model returns 1 and gets clipped to
        # +6 log odds, the other returns 0.5 and contributes 0.
        self.assertAlmostEqual(x["utility"][0, 4, 0], 0.5 * 3.125 + 0.25 * 6)

    def test_unstable_identical_embeddings_abort(self):
        x, _ = a.prepare(*inputs(past() + [at(), at("B")]))

        def unstable(features):
            for seed in (7, 41):
                yield (32, 1, seed, True), np.array([0.7, 0.8])

        with self.assertRaisesRegex(ValueError, "unstable coincident"):
            a.predict(x, unstable)

    def test_three_way_disputes_with_local_rank_permutations(self):
        rng = np.random.default_rng(7)
        for _ in range(40):
            physical = rng.integers(-1, 4, size=(3, 3))
            expected, ambiguous = enumerate_optima(physical)
            slots = np.stack([rng.permutation(3) for _ in range(3)])
            pick, tie = a.assign(slots, np.take_along_axis(physical, slots, axis=1))
            actual = np.where(pick[:, 1] >= 0, slots[np.arange(3), pick[:, 1]], -1)
            np.testing.assert_array_equal(actual, expected)
            np.testing.assert_array_equal(tie[:, 1], ambiguous)

    def test_mixed_clock_panel_matches_pilot_with_unique_joint_claims(self):
        rng = np.random.default_rng(102)
        parts, rows, features = [], [], []
        for scene in range(3):
            records = [
                at(
                    str(actor),
                    rng.normal() + 0.14 * step,
                    t=step * STEP,
                    y=0.4 * actor,
                    kind=int(actor > 5 or (step > 30 and actor == 4)),
                    visible=(step != 28 or actor != 3),
                )
                for step in range(68)
                for actor in range(8)
                if (actor, step) != (1, 43)
            ]
            args = inputs(records)
            parts.append(a.prepare(*args, scene=scene))
            r, f, _ = pilot.scene(*args)
            rows.extend(r)
            features.extend(f)
        x, report = a.evaluate(parts, mock_predictions)
        self.assertEqual(
            report["input_sha256"],
            hashlib.sha256(np.asarray(features).tobytes()).hexdigest(),
        )
        self.assertEqual(report["gate"], pilot.metrics(rows))
        for s in range(len(a.SCORERS)):
            for j, budget in enumerate(a.BUDGETS):
                keys = set()
                for i, r in enumerate(x["choice"][:, s, j, 1]):
                    if r < 0:
                        continue
                    self.assertLess(r, budget)
                    self.assertGreaterEqual(x["utility"][i, s, r], 0)
                    key = tuple(x[k][i] for k in ("scene", "frame_us", "kind")) + (
                        x["slot"][i, r],
                    )
                    self.assertNotIn(key, keys)
                    keys.add(key)
