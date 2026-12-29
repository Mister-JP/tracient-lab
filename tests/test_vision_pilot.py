"""Tiny S1 fixtures. No external samples or trained tensors required."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from lab import vision_pilot as v


def pred(score=0.5, coco=1, rect=(0, 0, 4, 4)):
    return dict(score=score, coco=coco, box=rect)


class Vision(unittest.TestCase):
    def setUp(self):
        self.person = v.label(1, "Pedestrian", (0, 0, 4, 4))

    def test_existing_evidence_refused_before_reading_inputs(self):
        with TemporaryDirectory() as out, patch.object(v, "inputs") as read:
            evidence = Path(out) / "vision.json"
            evidence.write_text("saved")
            with patch("sys.argv", ["vision", "--data", ".", "--output", out]):
                with self.assertRaises(FileExistsError):
                    v.main()
            read.assert_not_called()
            self.assertEqual(evidence.read_text(), "saved")

    def test_unconfigured_study_refused_before_creating_output(self):
        with TemporaryDirectory() as folder, patch.object(v, "SAMPLE", None):
            out = Path(folder) / "new"
            with patch("sys.argv", ["vision", "--data", ".", "--output", str(out)]):
                with self.assertRaisesRegex(ValueError, "unconfigured"):
                    v.main()
            self.assertFalse(out.exists())

    def test_inclusive_thresholds(self):
        p = pred(rect=(0, 0, 2, 4))
        self.assertEqual(v.match([self.person], [p]), {0: dict(prediction=0, iou=0.5)})
        for miss in (pred(0.49999), pred(rect=(0, 0, 1.999, 4)), pred(coco=3)):
            self.assertEqual(v.match([self.person], [miss]), {})

    def test_crowd_tie_and_no_reuse(self):
        labels = [self.person, v.label(2, "Pedestrian", (2, 0, 4, 4))]
        tied = pred(0.9, rect=(1, 0, 5, 4))
        hits = v.match(labels, [pred(), tied, tied])
        self.assertEqual([h["prediction"] for h in hits.values()], [1, 2])
        self.assertEqual(list(v.match(labels, [tied])), [0])

    def test_category_export(self):
        self.assertEqual(v.COCO, {1: "Pedestrian", 3: "Car", 6: "Bus", 8: "Truck"})
        bike = v.label(1, "Bike", (0, 0, 4, 4))
        self.assertFalse(v.match([bike], [pred(coco=i) for i in (1, 2, 4)]))

    def test_bad_inputs(self):
        with self.assertRaises(ValueError):
            v.match([self.person], [pred(float("nan"))])
        for rect in ((0, 0, 0, 10), (0, 0, 10, float("inf"))):
            with self.assertRaises(ValueError):
                v.box(rect)
        for other in (v.label(2, "Car", (0, 0, 4, 4)), v.label(1, "Car", (2, 0, 4, 4))):
            with self.assertRaises(ValueError):
                v.check_labels([self.person, other])

    def test_muvi_layout_and_missing_frame(self):
        rows = ["60 7 12 20 5 31 1 0.25 0"]
        self.assertEqual(
            v.muvi(rows, 60),
            [
                dict(
                    id=7,
                    box=[12, 20, 17, 51],
                    category="Pedestrian",
                    raw_tail=[1, 0.25, 0],
                )
            ],
        )
        self.assertEqual(v.muvi(rows, 110), [])
        with self.assertRaises(ValueError):
            v.muvi(["60 12 20 5 31 7 25 1"], 60)

    def test_empty_unlabelled_and_bike(self):
        frames = [
            dict(group="A", labels=x)
            for x in ([self.person, v.label(2, "Bike", (3, 1, 4, 4))], [])
        ]
        runs = {"tiny": dict(predictions=[[], [pred()]])}
        result = v.summarize(frames, runs)["A"]
        self.assertEqual(
            (result["images"], result["scored"], result["excluded_bike"]), (2, 1, 1)
        )
        self.assertEqual(result["counts"]["all"], dict(labels=1, tiny=0))
        with self.assertRaises(ValueError):
            v.summarize(frames, {"partial": dict(predictions=[[]])})

    def test_corrupt_weights_stop_before_deserialization(self):
        # This suite also runs in the main runtime without torchvision installed.
        with (
            patch.object(Path, "read_bytes", return_value=b"changed"),
            patch("torch.load") as loader,
        ):
            with self.assertRaisesRegex(ValueError, "checkpoint digest"):
                v.model_for(Path("fixture"), next(iter(v.WEIGHTS)))
            loader.assert_not_called()
