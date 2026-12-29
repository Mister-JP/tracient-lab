"""Synthetic scene, allocation, parity and missing-outcome checks."""

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from lab import association as a
from lab import association_report as report
from lab import records
from tests.test_association import FRAME, STEP, at, inputs, mock_predictions, past


def scene(duration=10, scene=0):
    # Both histories choose B, but only A has a viable fallback of its own.
    rows = past((("A", 0.0), ("B", 0.4), ("C", 30.0)))
    rows += [at("A", -1.8, FRAME + i * STEP) for i in range(duration + 1)]
    rows += [at("B", 0.4, FRAME + i * STEP) for i in range(duration + 1)]
    rows += [at("D", 30.0)]
    return a.prepare(*inputs(rows), scene=scene)


def package(run):
    prior = dict(lock=a.LOCK, manifest="a" * 64, device="mps", sources={})
    current = deepcopy(prior)
    for source, names in a.FILES.items():
        scenes = [scene(scene=j) for j in range(len(names))]
        x, counts = a.evaluate(scenes, mock_predictions)
        path = run / f"{source}.npz"
        np.savez(path, allow_pickle=False, **x)
        current["sources"][source] = dict(**counts, sha256=records.digest(path))
        old = deepcopy(counts)
        old["scenes"] = [dict(file=name, starts=3) for name in names]
        old["trials"] += [dict(selected=False) for _ in range(10)]
        old["trials"].reverse()
        prior["sources"][source] = old
    (run / "parity.json").write_text(records.encode(current))
    (run / "previous.json").write_text(records.encode(prior))
    return current["sources"]["VIS2"], prior["sources"]["VIS2"]


class AssociationReportTest(unittest.TestCase):
    def test_unconfigured_lock_rejects_matching_null_receipts(self):
        with TemporaryDirectory() as folder, patch.object(a, "LOCK", None):
            root = Path(folder)
            package(root)
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                report.report(root, root / "previous.json", root / "tables")
            self.assertFalse((root / "tables").exists())

    @patch.object(a, "LOCK", "b" * 64)
    def test_end_to_end(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            out = root / "tables"
            package(root)
            report.report(root, root / "previous.json", out)
            summary = records.read(out / "report.json")
            self.assertEqual(len(summary["sha256"]), 5)
            panel = summary["sources"]["FUT2"]["panels"]
            self.assertEqual(panel["hard"]["top_keys"], [[0, 0], [1, 0]])
            self.assertEqual(panel["hard_drop_top"]["n"], 1)
            self.assertEqual(panel["returned"]["actors"], 4)
            links = pd.read_csv(out / "links.csv")
            self.assertEqual(links.rule.nunique(), 36)
            self.assertTrue((links.n == links.hit + links.wrong + links.abstain).all())
            rule = "gate.2.joint"
            hard = links[(links.rule == rule) & (links.panel == "hard")]
            self.assertEqual(hard.net_indep.sum(), 4)
            self.assertTrue((hard.outranked == hard.n).all())
            self.assertTrue((hard.actor_delta_seed7 == 1).all())
            claims = pd.read_csv(out / "claims.csv")
            item = claims[(claims.rule == rule) & (claims.source == "FUT2")].iloc[0]
            self.assertEqual((item.shared_slots_before, item.claimants_before), (2, 4))
            self.assertEqual((item.changed, item.absent_links), (2, 2))
            cases = pd.read_csv(out / "cases.csv")
            self.assertEqual(cases.status.eq("absent").sum(), 4)
            self.assertEqual(cases[cases.hard].row.tolist(), [0, 0, 3, 0])
            forecasts = pd.read_csv(out / "forecasts.csv")
            f = forecasts[(forecasts.rule == rule) & (forecasts.panel == "hard")]
            self.assertTrue((f[f.seconds == 1].hit == f[f.seconds == 1].n).all())
            self.assertTrue((f[f.seconds == 2].newly_missing > 0).all())
            self.assertTrue((f[f.seconds == 3].newly_missing == 0).all())
            self.assertTrue((f[f.seconds == 3].n == 0).all())
            changes = f[(f.seconds == 1) & (f.metric == "endpoint")]
            self.assertEqual(changes.fixed_id_gate.sum(), 4)
            self.assertEqual(changes.fixed_id_gain_gate.sum(), 4)
            self.assertEqual(changes.fixed_id_loss_gate.sum(), 0)
            m = f[(f.seconds == 3) & (f.metric == "endpoint")]
            self.assertEqual((m.low_gate.sum(), m.high_gate.sum()), (-4, 4))
            m = f[(f.seconds == 3) & (f.metric == "identified")]
            self.assertEqual((m.low_gate.sum(), m.high_gate.sum()), (0, 4))
            macro = pd.read_csv(out / "sources.csv")
            ar = macro[(macro.rule == rule) & (macro.panel == "hard") & (macro.stat == "rate")]
            self.assertEqual(ar[ar.seconds == 1].supported.sum(), 6)
            self.assertTrue(ar[ar.seconds == 2]["mean"].isna().all())
            with self.assertRaisesRegex(ValueError, "fresh output"):
                report.report(root, root / "previous.json", out)

    def test_no_truth_credit_for_wrong_or_missing_link(self):
        x, _ = a.evaluate([scene()], mock_predictions)
        x["future"][0, 0] = (0.2, 0)  # Either point is inside the inclusive radius.
        joint = report.outcomes(x, x["choice"][:, 0, 1, 1])
        self.assertTrue(joint["identified"][0, 0])
        wrong = report.outcomes(x, x["choice"][:, 0, 1, 0])
        self.assertTrue(wrong["endpoint"][0, 0])
        self.assertFalse(wrong["identified"][0, 0])
        miss = report.outcomes(x, np.full(3, -1))
        self.assertFalse(miss["endpoint"].any())
        self.assertFalse(miss["identity"].any())

    def test_parity_rejects_tampering(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            current, prior = package(root)
            path = root / "VIS2.npz"

            def check():
                report.verified_source(path, "VIS2", current, prior)

            prior["gate"]["all"]["candidate"]["brier"] += 1e-13
            check()
            for obj, key in (
                (current, "sha256"),
                (current, "input_sha256"),
                (prior, "target_sha256"),
                (prior["gate"]["all"], "starts"),
                (prior["trials"][-1]["moving"], "correct"),
                (current["trials"][1]["all"], "closer_wrong_in_two"),
                (prior["trials"][-2]["moving"]["candidate"], "known"),
                (prior["gate"]["all"]["candidate"], "brier"),
            ):
                old = obj[key]
                obj[key] = "0" * 64 if isinstance(old, str) else old + 1e-10
                with self.assertRaises(ValueError):
                    check()
                obj[key] = old
            current["trials"][1]["seed"] = 7
            with self.assertRaisesRegex(ValueError, "seeds"):
                check()

    def test_equal_actor_and_deletion(self):
        # An apparent overall improvement disappears without actor zero.
        actor = np.array([0, 0, 0, 1, 2])
        good = actor == 0
        p = report.paired(actor >= 0, actor, good, {"base": ~good})
        self.assertEqual(p["net_base"], 1)
        self.assertAlmostEqual(p["actor_delta_base"], -1 / 3)
        self.assertEqual((p["loo_min_base"], p["loo_max_base"]), (-2, 2))
        self.assertIsNone(report.paired(good, actor, good, {"base": ~good})["loo_min_base"])

    def test_ragged_and_no_contests(self):
        x, _ = a.evaluate([a.prepare(*inputs(past() + [at("A", 2.5)]))], mock_predictions)
        tables = dict(links=[], claims=[], forecasts=[])
        report.analyse("fake", x, tables)
        entry = next(r for r in tables["links"] if r["panel"] == "returned")
        self.assertEqual((entry["rejected_best"], entry["abstain"], entry["retrieved"]), (1, 1, 1))
        self.assertTrue(
            all(r["actor_rate"] is None for r in tables["links"] if r["panel"] == "hard")
        )

    def test_corruption_and_discontinuous_support(self):
        x, _ = a.evaluate([scene()], mock_predictions)
        x["known"][0, 3] = True
        x["future"][0, 3] = [0, 0]
        with self.assertRaisesRegex(ValueError, "discontinuity"):
            report.check_support(x)
        x, _ = a.evaluate([scene()], mock_predictions)
        x["choice"][:, 0, 1, 1] = x["choice"][:, 0, 1, 0]
        with self.assertRaisesRegex(ValueError, "joint collision"):
            report.analyse("fake", x, dict(links=[], claims=[], forecasts=[]))
        x["choice"][0, 0, 1, 0] = -1
        with self.assertRaisesRegex(ValueError, "independent choice"):
            report.analyse("fake", x, dict(links=[], claims=[], forecasts=[]))

    def test_missing_endpoint_with_unchanged_forecast_cannot_flip_counts(self):
        x, _ = a.evaluate([scene()], mock_predictions)
        first = report.outcomes(x, np.array([0, 0, -1]))
        second = report.outcomes(x, np.array([0, -1, 0]))
        bounds = report.possible_changes(first, {"ref": second})
        minus, plus = bounds["endpoint"]["ref"]
        np.testing.assert_array_equal(minus, [False, False, True])
        np.testing.assert_array_equal(plus, [False, True, False])
        self.assertFalse(bounds["identified"]["ref"][0].any())

    def test_coincident_point_is_retrieved_but_ambiguous(self):
        x, _ = a.evaluate([a.prepare(*inputs(past() + [at("A"), at("B")]))], mock_predictions)
        tables = dict(links=[], claims=[], forecasts=[])
        report.analyse("fake", x, tables)
        row = next(
            r
            for r in tables["links"]
            if r["rule"] == "gate.1.independent" and r["panel"] == "returned"
        )
        self.assertEqual((row["n"], row["retrieved"], row["boundary"], row["hit"]), (1, 1, 1, 0))
        row = next(
            r
            for r in tables["links"]
            if r["rule"] == "gate.2.independent" and r["panel"] == "returned"
        )
        self.assertEqual((row["tied_best"], row["abstain"], row["true_pass"]), (1, 1, 1))

    def test_omitted_truth_and_ineligible_starts(self):
        rows = past((("A", 0), ("X", 10), ("Y", 20), ("Z", 30)))
        rows += [at("A", 4), at("X", 10, visible=False), at("Y", 20, kind=2)]
        rows += [at(f"rival{i}", i) for i in range(4)]
        x, _ = a.evaluate([a.prepare(*inputs(rows))], mock_predictions)
        report.check_support(x)
        tables = dict(links=[], claims=[], forecasts=[])
        info = report.analyse("fake", x, tables)
        self.assertEqual(
            info["status"], dict(no_frame=0, absent=1, invisible=1, changed_class=1, returned=1)
        )
        self.assertEqual(info["panels"]["hard"]["rank"], {"4": 1})
        for result in tables["links"]:
            if result["panel"] == "hard":
                self.assertEqual((result["retrieved"], result["hit"], result["n"]), (0, 0, 1))
        self.assertTrue(
            all(row["missing"] == 1 for row in tables["forecasts"] if row["panel"] == "returned")
        )

    def test_fully_observed_moving_return_and_no_frame(self):
        rows = [at("A", i / 5, i * STEP) for i in range(21)]
        rows += [at("A", (28 + i) / 5, FRAME + i * STEP) for i in range(53)]
        x, _ = a.evaluate([a.prepare(*inputs(rows))], mock_predictions)
        report.check_support(x)
        tables = dict(links=[], claims=[], forecasts=[])
        info = report.analyse("fake", x, tables)
        self.assertGreater(info["no_later_frame"], 0)
        self.assertEqual(info["panels"]["moving"]["n"], info["status"]["returned"])
        for result in tables["forecasts"]:
            if result["panel"] == "returned" and result["rule"] == "gate.2.independent":
                self.assertEqual(result["n"], result["hit"])
                self.assertGreaterEqual(result["n"], 1)
                self.assertEqual(result["n"] + result["missing"], info["status"]["returned"])
