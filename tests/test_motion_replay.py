"""Invented raw tables only. No study files, weights, or prior scores."""

import argparse
from collections import defaultdict
from contextlib import redirect_stderr, redirect_stdout
import csv
import io
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from lab import association as a, motion_decisions as d, motion_models as m
from lab import motion_score as s, motion_replay as r, records
from tests import motion_fixture as fixture


def files(root):
    """Write each permitted schema with three synthetic actors."""
    pins = {}
    for source, members in a.FILES.items():
        (root / source).mkdir(parents=True)
        for name in members:
            step = 40 if source == "FUT2" else 100
            rows = []
            for t in range(0, 8401, step):
                for actor in range(3):
                    if actor == 2 and 2500 <= t <= 3000:
                        continue
                    x = t * 0.003 + 3 * actor
                    rows.append((t, actor, x, 0))
            df = pd.DataFrame(rows, columns=["t", "actor", "x", "y"])
            if source == "FUT2":
                table = dict(
                    track_id=df.actor,
                    time=pd.to_timedelta(df.t, unit="ms").astype(str),
                    lon=0.00001 * df.x,
                    lat=df.y,
                    type="Car",
                )
            elif source == "WRN3":
                table = dict(
                    location="lankershim",
                    global_time=df.t,
                    vehicle_id=df.actor,
                    v_class=2,
                    global_x=df.x,
                    global_y=df.y,
                )
            else:
                table = {
                    "object id": df.actor,
                    "time": df.t / 1000,
                    "score": 4,
                    "class_id": 1,
                    "visibility": 1,
                    "3D box: center x": df.x,
                    "y": df.y,
                }
            path = root / source / name
            pd.DataFrame(table).to_csv(path, index=False)
            pins[source + "/" + name] = records.digest(path)
    return pins


def joined(x, y, points, choices):
    tables = defaultdict(list)
    edges = dict(
        choice_gate_joint=choices,
        tie_gate_joint=np.zeros(len(choices), bool),
        pairs=d.pair_indices(x),
    )
    right = s.links(x, y, edges, {}, {}, tables)
    panels = {
        ("all", t): s.Panel(y["actor"], y["known"][:, k])
        for k, t in enumerate(m.HORIZONS)
    }
    panels["all", 0] = s.Panel(y["actor"], y["status"] == 4)
    s.forecast_scores(y, edges, {"gate_joint__incoming": points}, right, panels, tables)
    return tables["forecasts"][2]


class Scoring(TestCase):
    def test_full_shape_on_stub_models(self):
        x, y, *_ = fixture.tracks()
        loaded, progress = [], []

        def load(stage, width, seed):
            loaded.append((stage, width, seed))
            return m.Model(stage, stage, {})

        def predict(stage, split, cfg):
            shape = (len(split["x"]), 1 if stage == "S2" else 2)
            return np.full(shape, 0.5 if stage == "S2" else 0.0, np.float32)

        selected = dict(S2=16, S6=64)
        with patch.object(d.engine, "predict", side_effect=predict):
            edges, preds = d.predict(
                x, load, selected, m.WIDTHS, m.SEEDS, progress.append
            )
            self.assertEqual(len(set(loaded)), 40)
            self.assertEqual(len(set(progress)), 40)
            diag = r.diagnostic(x, y, load, selected)
        self.assertEqual(len([k for k in edges if k.startswith("choice_")]), 46)
        self.assertEqual(len(preds), 72)
        self.assertEqual(len(diag), 7)
        self.assertTrue(np.isfinite(diag["correct_input__s6w64s7"][0]).all())
        # Exactly p=.5 is eligible. All equal alternatives leave ties unresolved.
        one = x["pool"] == 1
        self.assertTrue(one.any())
        np.testing.assert_equal(edges["choice_s2w16s7_independent"][one], 0)
        self.assertTrue(
            (edges["choice_s2w16s7_independent"][x["pool"] > 1] == -1).all()
        )
        for seed in m.SEEDS:
            self.assertIn(f"s2w16s{seed}_joint__s6w64s{seed}", preds)
            for control in ("gate_joint", d.FIXED):
                for rule in ("gap", "incoming", f"s6w64s{seed}"):
                    self.assertIn(control + "__" + rule, preds)

    def test_known_future_rejected_swap_exact_boundary_and_unsupported(self):
        x, y, *_ = fixture.tracks()
        chosen = np.full(len(y["truth"]), -1, int)
        ok = np.flatnonzero(y["known"][:, 2] & (y["truth"] == 0))
        i, j = ok[0], ok[-1]
        self.assertNotEqual(x["frame_us"][i], x["frame_us"][j])
        self.assertTrue(y["known"][0, 2] and y["truth"][0] >= 4)
        chosen[0] = chosen[i] = chosen[j] = 0
        # Row 0 is the wrong actor at exactly the true endpoint (a location-only hit).
        points = np.full_like(y["future"], np.nan)
        points[[0, i, j]] = 0
        points[[0, i, j], 2] = y["future"][[0, i, j], 2]
        points[i, 2, 1] += 2
        points[j, 2, 1] += 2.00001
        result = joined(x, y, points, chosen)
        self.assertEqual((result["near"], result["hit"], result["wrong"]), (2, 1, 1))
        self.assertEqual(result["known"], y["known"][:, 2].sum())
        self.assertEqual(result["unavailable"], result["known"] - 3)
        self.assertGreater(result["unknown"], 0)
        points[i, 2] = np.nan
        with self.assertRaisesRegex(ValueError, "availability"):
            joined(x, y, points, chosen)

    def test_pair_conservation(self):
        points = np.array([[0, 0], [4, 0], [4.1, 0], [np.nan, np.nan]])
        future = np.repeat(points[:, None], 4, axis=1)
        y = dict(actor=np.arange(4), future=future, known=np.isfinite(future).all(2))
        pairs = np.array([[0, 1], [0, 2], [1, 2], [1, 3]])
        out = np.array([[0, 0], [4, 0], [1, 0], [1, 0]])
        hit = s.pair_score(pairs, y, out, np.array([1, 1, 0, 0], bool))
        self.assertEqual((hit["known"], hit["unknown"], hit["unknown_near"]), (3, 1, 1))
        self.assertEqual(
            (hit["true_near"], hit["false_near"], hit["missed"]), (1, 1, 1)
        )
        self.assertEqual(hit["wrong_id_near_positive"], 1)
        hit = s.pair_score(pairs, y, out * np.nan, np.zeros(4, bool))
        self.assertEqual((hit["unavailable"], hit["missed"]), (3, 2))

    def test_group_conflicts_and_known_bad_joint(self):
        slot = np.array([[1, 0, -1, -1], [0, 1, -1, -1]])
        utility = np.array([[2, 0, 0, 0], [1, 3, 0, 0]], float)
        (prior, _), (joint, _) = d.allocate(dict(slot=slot), [np.arange(2)], utility)
        np.testing.assert_equal(prior, [0, 1])
        np.testing.assert_equal(joint, [-1, -1])
        utility[0, 0] += 1
        (_, _), (joint, _) = d.allocate(dict(slot=slot), [np.arange(2)], utility)
        np.testing.assert_equal(joint, [0, 0])
        x = dict(
            scene=np.zeros(2, int),
            frame_us=np.ones(2, int),
            kind=np.zeros(2, int),
            slot=slot,
            pool=np.array([2, 2]),
        )
        with self.assertRaisesRegex(ValueError, "duplicated"):
            s.links(
                x,
                dict(status=np.array([4, 4]), truth=np.array([0, 0])),
                dict(choice_bad_joint=prior),
                {},
                {},
                {},
            )
        rng = np.random.default_rng(2)
        for n in (1, 2, 7, 12):
            slots = np.stack([rng.permutation(4) for _ in range(n)])
            for _ in range(25):
                u = rng.integers(-2, 4, size=slots.shape).astype(float)
                result = d.allocate(dict(slot=slots), [np.arange(n)], u)
                for k, truth in enumerate(a.assign(slots, u)):
                    np.testing.assert_equal(
                        np.column_stack([v[k] for v in result]), truth
                    )

    def test_empty_padding_order_and_censoring(self):
        x, y, *_ = fixture.tracks()
        r.validate(x)
        absent = x["frame_us"] < 0
        z = {k: v[absent] for k, v in x.items()}
        self.assertTrue(len(z["pool"]))
        self.assertTrue(np.isnan(d.classifier(z)(None)).all())
        self.assertTrue(np.isnan(d.regressor(z, z["point"][:, 0])(None)).all())
        self.assertEqual(len(d.pair_indices(z)), 0)
        initial = r.support(x, y)
        perm = np.arange(len(x["pool"]))[::-1]
        self.assertNotEqual(
            initial["order"],
            r.support(
                {k: v[perm] for k, v in x.items()}, {k: v[perm] for k, v in y.items()}
            )["order"],
        )
        x["slot"][0, 1] = x["slot"][0, 0]
        with self.assertRaisesRegex(ValueError, "duplicate slot"):
            r.validate(x)


class SyntheticReplay(TestCase):
    def test_unconfigured_replay_stops_before_io(self):
        for name in ("DATA", "TRAINING", "EXPECTED"):
            with self.subTest(name=name), patch.multiple(
                r, DATA={"raw": 1}, TRAINING={"fit": 1}, EXPECTED={"source": 1}
            ):
                with (
                    patch.object(r, name, None),
                    self.assertRaisesRegex(ValueError, "unconfigured"),
                ):
                    r.replay(None)

    def test_end_to_end_only_synthetic_cpu(self):
        with (
            TemporaryDirectory() as temp,
            redirect_stderr(io.StringIO()),
            redirect_stdout(io.StringIO()),
        ):
            base = Path(temp)
            before = torch.get_num_threads()
            self.addCleanup(torch.set_num_threads, before)
            torch.set_num_threads(1)
            train = fixture.generate(base)
            seal = fixture.tiny(train)
            args = argparse.Namespace(
                models=train.out,
                models_sha256=seal,
                data=base / "raw",
                out=base / "replay",
                device="cpu",
                budget_seconds=180,
            )
            training = dict(fit=train.fit_sha256, tune=train.tune_sha256)
            with patch.multiple(
                r,
                DATA=files(args.data),
                TRAINING=training,
                DEMO=True,
                WIDTHS=(0, 16),
                SEEDS=(7, 41),
            ):
                expected = {
                    src: r.support(*r.read(args.data, src, True)) for src in a.FILES
                }
                with patch.object(r, "EXPECTED", expected):
                    self.run_fixture(args)
                    with self.assertRaises(FileExistsError):
                        r.replay(args)
                    args.out = base / "failure"
                    (args.data / "WRN3" / "lank.csv").write_bytes(b"changed")
                    with self.assertRaisesRegex(ValueError, "raw digest"):
                        r.replay(args)
                    self.assertEqual(
                        records.read(args.out / "run.json")["status"], "failed"
                    )
                    args.out = base / "untrusted"
                    args.models_sha256 = "0" * 64
                    with self.assertRaisesRegex(ValueError, "verification"):
                        r.replay(args)

    def run_fixture(self, args):
        root = args.out
        original = a.targets

        def guarded(*call):
            for family in a.FILES:
                self.assertTrue((root / f"{family}-predictions.npz").is_file())
            return original(*call)

        with (
            patch.object(a, "targets", side_effect=guarded) as targets,
            patch.object(m, "Frozen", wraps=m.Frozen) as frozen,
            redirect_stdout(io.StringIO()) as stream,
        ):
            seal = r.replay(args)
            self.assertEqual(targets.call_count, 4)
            self.assertEqual(frozen.call_count, 1)
            self.assertEqual(
                stream.getvalue().splitlines(), [f"PROGRESS {i + 1}" for i in range(30)]
            )
        state = records.verify(root, seal)
        self.assertEqual(state["status"], "complete")
        self.assertEqual(state["total"], state["completed"])
        self.assertTrue(state["demo"])
        self.assertEqual(len(state["rows"]), 24)
        self.assertEqual({r["source"] for r in state["rows"]}, set(a.FILES))
        with (root / "variation.csv").open() as table:
            variation = [row for row in csv.DictReader(table) if row["slice"] == "all"]
        self.assertTrue(
            any(
                row["candidate"] == "s2w16s*_joint" and row["total"] == "2"
                for row in variation
            )
        )
        self.assertTrue(
            all(row["total"] == "3" for row in variation if row["axis"] == "family")
        )
        x, edges, pred, y, diag = (
            self.archive(root, k)
            for k in ("x", "decisions", "predictions", "y", "diagnostic")
        )
        self.assertFalse({"actor", "truth", "future", "status"} & x.keys())
        self.assertTrue(all(k.startswith("correct_input__") for k in diag))
        self.assertFalse(pred.keys() & diag.keys())
        self.assertEqual(len([k for k in edges if k.startswith("prob_")]), 4)
        self.assertEqual(len([k for k in pred if k.startswith("mixture_joint__s6")]), 4)
        width = state["selected"]
        key = d.arm("S2", width["S2"], 7) + "_joint"
        rule = d.arm("S6", width["S6"], 7)
        self.assertIn(f"{key}__{rule}", pred)
        self.assertEqual(len(np.unique(x["scene"])), 2)
        i, j = edges["pairs"].T
        self.assertGreater(len(i), 0)
        for column in ("scene", "frame_us", "start_us"):
            np.testing.assert_equal(x[column][i], x[column][j])
        # Recount without any metric helper.
        with (root / "forecasts.csv").open() as table:
            rows = [
                v
                for v in csv.DictReader(table)
                if v["source"] == "FUT2"
                and v["slice"] == "all"
                and v["seconds"] == "3"
                and v["link"] != "correct_input"
            ]
        self.assertEqual(len(rows), len(pred))
        for row in rows:
            p = pred[row["link"] + "__" + row["rule"]]
            choice = edges["choice_" + row["link"]]
            hits = sum(
                1
                for k, yes in enumerate(y["known"][:, 2])
                if yes
                and choice[k] == y["truth"][k]
                and np.hypot(*(p[k, 2] - y["future"][k, 2])) <= 2
            )
            self.assertEqual(hits, int(row["hit"]))
        self.assertTrue(any(int(row["hit"]) for row in rows))
        with (root / "changes.csv").open() as table:
            for row in csv.DictReader(table):
                self.assertEqual(
                    int(row["n"]),
                    sum(int(row[k]) for k in ("gained", "lost", "both", "neither")),
                )
        # Cached geometry matches the trainer's own inference path.
        frozen = m.Frozen(args.models, args.models_sha256)

        def load(stage, w, seed):
            return frozen.load(stage, arm=w, seed=seed)

        np.testing.assert_equal(
            d.classifier(x)(load("S2", 16, 7)), m.probabilities(load("S2", 16, 7), x)
        )
        p = d.contact(x, edges["choice_mixture_joint"])
        np.testing.assert_equal(
            d.regressor(x, p)(load("S6", 0, 7)), m.forecast(load("S6", 0, 7), x, p)
        )
        self.prefix(args, load, width)

    @staticmethod
    def archive(root, key):
        with np.load(root / f"FUT2-{key}.npz", allow_pickle=False) as file:
            return dict(file)

    def prefix(self, args, load, selected):
        # Change all positions after the first return and swap actor keys after the gap.
        path = args.data / "VIS2" / "Label.csv"
        x, first = a.read_scene("VIS2", path, 0)
        raw = pd.read_csv(path)
        raw.loc[(raw.time > 2) & (raw.time < 2.8), "3D box: center x"] += 90
        raw.loc[raw.time > 2.8, "y"] += 300
        raw.loc[raw.time >= 2.8, "object id"] = (
            2 - raw.loc[raw.time >= 2.8, "object id"]
        )
        changed = args.data / "altered.csv"
        raw.to_csv(changed, index=False)
        z, second = a.read_scene("VIS2", changed, 0)

        def decisions(obs):
            prefix = {k: v[obs["start_us"] == 2_000_000] for k, v in obs.items()}
            self.assertGreater(len(prefix["pool"]), 0)
            return d.predict(prefix, load, selected, r.WIDTHS, r.SEEDS, lambda _: None)

        for left, right in zip(decisions(x), decisions(z), strict=True):
            for name in left:
                np.testing.assert_equal(left[name], right[name])
        before, after = a.targets(x, first), a.targets(z, second)
        first_tick = x["start_us"] == 2_000_000
        self.assertTrue(
            np.any(
                before["truth"][first_tick]
                != after["truth"][z["start_us"] == 2_000_000]
            )
        )
