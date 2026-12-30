"""Small invented histories only. No study calls, fit or parameter update."""

from io import BytesIO
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from lab.choice_net import ARMS, ChoiceNet, load_choice, nearest, top_path
from lab.scene_net import SceneNet
from lab.scene_train import (
    _batch,
    _check,
    _checkpoint,
    _choice_objective,
    _moving,
    _step,
    _validate,
)


def fixture():
    # Five metres/second to the east. Two neighbors on intersecting paths.
    x = torch.zeros(6, 3, 6, 2)
    t = torch.arange(-5, 1, dtype=torch.float32)
    x[:, 0, :, 0] = t
    x[:, 1, :, 0] = 8 + 0.6 * t
    x[:, 2, :, 0] = 7
    x[:, 2, :, 1] = t + 2
    k = torch.tensor([[0, 1, 2]]).repeat(6, 1)
    return x, k


def seeded(arm="choice_scene", seed=41):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        return ChoiceNet(arm)


def packet(model):
    # Exercise the real serializer's metadata and state without touching disk.
    with patch("torch.save") as save, patch.object(Path, "replace"):
        _checkpoint(Path("."), model, "best", 160, 1, 41)
    return save.call_args.args[0]


def archive(obj):
    buf = BytesIO()
    torch.save(obj, buf)
    buf.seek(0)
    return buf


class ChoiceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(4)

    def test_metres_seconds_path_order_and_immutable_control(self):
        x, k = fixture()
        model = seeded()
        paths, p = model.choices(x, k)
        self.assertEqual(paths.shape, (6, 6, 4, 2))
        torch.testing.assert_close(p.sum(1), torch.ones(6))
        self.assertTrue((p >= 0).all())
        expected = torch.tensor(
            [
                [5, 10, 15, 25],
                [3, 3.125, 3.125, 3.125],
                [4.6, 8.4, 11.4, 15],
                [5.4, 11.6, 18.6, 35],
            ]
        )
        torch.testing.assert_close(paths[0, :4, :, 0], expected)
        self.assertFalse(paths[:, :4, :, 1].any())
        self.assertTrue((paths[:, 4, :, 1] > 0).all())
        torch.testing.assert_close(paths[:, 4, :, 1], -paths[:, 5, :, 1])
        torch.testing.assert_close(paths[:, 4, :, 0], paths[:, 5, :, 0])
        self.assertTrue(torch.equal(model(x, k), top_path(paths, p)))
        self.assertTrue(torch.equal(top_path(paths, torch.ones_like(p)), paths[:, 0]))
        # LS must include every point. A finite outlier at one interval
        # cannot silently change path zero into a final-difference estimate.
        x[0, 0, 1, 1] = 7
        x[1, 0] *= 20
        paths, _ = model.choices(x, k)
        self.assertEqual(paths[0, 0, 2].tolist(), [15, -9])
        self.assertEqual(paths[1, 0, 2, 0], 300)
        self.assertTrue(
            (
                paths[:, 1:].norm(dim=-1) <= torch.tensor([50, 100, 150, 250]) + 1e-4
            ).all()
        )

    def test_launch_guard_missing_stale_and_empty(self):
        x, k = fixture()
        model = seeded()
        x[0, 0].zero_()
        x[1, 0] /= 10
        x[2, 0, :, 0] = torch.tensor([-0.4, 0.2, -0.5, 0.7, -0.8, 0])
        x[3, 0] /= 100
        paths, p = model.choices(x, k)
        self.assertFalse(paths[0].any())
        self.assertEqual(p[0].tolist(), [1, 0, 0, 0, 0, 0])
        self.assertGreater(paths[1, 3, 2, 0], paths[1, 0, 2, 0] + 3)
        self.assertLess(paths[1, 1, 2, 0], 0.05)
        self.assertFalse(paths[2:4, 1:].any())
        self.assertFalse(p[2:4, 2:].any())
        self.assertEqual(model(x[:0], k[:0]).shape, (0, 4, 2))
        self.assertEqual(model.choices(x[:0], k[:0])[1].shape, (0, 6))
        with self.assertRaisesRegex(ValueError, "histories"):
            model(x[:, :, :-1], k)
        with self.assertRaisesRegex(ValueError, "absent focal"):
            model(x, torch.full_like(k, 3))
        with self.assertRaisesRegex(ValueError, "kind"):
            model(x, k.float())
        x[0, 0, -1] = 1
        with self.assertRaisesRegex(ValueError, "centered"):
            model(x, k)
        x[0, 0, -1] = float("nan")
        with self.assertRaisesRegex(ValueError, "finite"):
            model(x, k)

    def test_brake_at_rest_and_acceleration_lag(self):
        x, k = fixture()
        # An uninterrupted measured halt after approach. Copying a held
        # observation would be indistinguishable here and is forbidden upstream.
        x[0, 0, :, 0] = torch.tensor([-6, -3, -1, 0, 0, 0])
        t = torch.arange(-5, 1, dtype=torch.float32) / 5
        x[1, 0, :, 0] = 5 * t + 0.5 * t.square()
        x[2, 0] *= 0.01
        x[3, 0, :, 1] = t.square()
        net = seeded()
        paths, p = net.choices(x, k)
        self.assertFalse(paths[0, 1].any())
        self.assertGreater(paths[0, 0, 2, 0], 10)
        self.assertAlmostEqual(paths[1, 0, 2, 0].item(), 13.5, places=4)
        self.assertAlmostEqual(paths[1, 3, 2, 0].item(), 19.5, places=4)
        # The steeper left branch must turn farther away from the LS line.
        self.assertGreater(
            (paths[3, 4, 2] - paths[3, 0, 2]).norm(),
            (paths[3, 5, 2] - paths[3, 0, 2]).norm(),
        )
        rot = torch.tensor([[0.0, 1.0], [-1.0, 0.0]])
        torch.testing.assert_close(net.choices(x @ rot, k)[1], p)
        torch.testing.assert_close(
            net(x @ rot, k, return_latent=True)[1], net(x, k, return_latent=True)[1]
        )

    def test_order_masks_and_local_frame(self):
        x, k = fixture()
        scene, focal = seeded(), seeded("choice_focal")
        for a, b in zip(scene.parameters(), focal.parameters(), strict=True):
            self.assertTrue(torch.equal(a, b))
        paths, p = scene.choices(x, k)
        permuted = scene.choices(x[:, [0, 2, 1]], k[:, [0, 2, 1]])[1]
        torch.testing.assert_close(p, permuted)
        rot = torch.tensor([[0.0, 1.0], [-1.0, 0.0]])
        rotated, prob = scene.choices(x @ rot, k)
        torch.testing.assert_close(rotated, paths @ rot)
        torch.testing.assert_close(prob, p)
        # Delay the final measurement, then make the whole stale slot absent.
        stale = x.clone()
        stale[:, 1:, -1] = stale[:, 1:, -2]
        self.assertFalse(torch.equal(p, scene.choices(stale, k)[1]))
        self.assertTrue(torch.equal(paths, scene.choices(stale, k)[0]))
        hidden = k.clone()
        hidden[:, 1:] = 3
        stale[:, 1:] = float("nan")
        self.assertTrue(
            torch.equal(scene.choices(stale, hidden)[1], focal.choices(x, k)[1])
        )
        self.assertTrue(torch.equal(focal.choices(stale, k)[1], focal.choices(x, k)[1]))
        with self.assertRaisesRegex(ValueError, "finite"):
            scene(stale, k)
        # No site/identity channel is accepted.
        with self.assertRaises(TypeError):
            scene(x, k, site=torch.zeros(6))

    def test_target_disagreement_tie_and_gradient_direction(self):
        x, k = fixture()
        model = seeded()
        paths, p = model.choices(x[:1], k[:1])
        y = paths[:, 1].clone()  # stopping fits the three other endpoints exactly
        y[:, 2] = paths[:, 3, 2]
        _, _, loss, target, _, _ = _choice_objective(model, x[:1], k[:1], y)
        self.assertEqual(target.item(), 3)
        torch.testing.assert_close(loss, -p[0, 3].log())
        loss.backward()
        expected = p[0].detach().clone()
        expected[3] -= 1
        torch.testing.assert_close(model.head.bias.grad, expected)
        # Two different paths equidistant from truth, first wins.
        tied = torch.zeros_like(paths)
        tied[:, :, 2, 0] = torch.tensor([9, 6, 2, 4, 8, 7])
        y[:, 2] = torch.tensor([3, 0])
        self.assertEqual(nearest(tied, y).item(), 2)
        # A wrong rank versus an absent solution. Same deterministic bank.
        y[:, 2] = paths[:, 3, 2]
        self.assertGreater((paths[:, 0, 2] - y[:, 2]).norm(), 2)
        self.assertEqual((paths[:, 3, 2] - y[:, 2]).norm(), 0)
        self.assertGreater(
            (paths[:, :, 2] - torch.tensor([30, 0])).norm(dim=-1).min(), 2
        )

    def test_nearest_probability_is_not_hit_probability(self):
        # Ten possible futures for one identical history. Even an exact
        # nearest-class distribution can choose a worse two-metre decision.
        x, k = fixture()
        paths = seeded().choices(x[:1], k[:1])[0].expand(10, -1, -1, -1)
        y = torch.zeros(10, 4, 2)
        y[:, 2, 0] = torch.tensor([16.9] * 3 + [15] * 3 + [13] * 3 + [18.6])
        counts = torch.bincount(nearest(paths, y), minlength=6)
        self.assertEqual(counts.tolist(), [3, 0, 3, 4, 0, 0])
        decision = top_path(paths, (counts / 10).expand(10, -1))

        def hits(p):
            return torch.linalg.vector_norm(p[:, 2] - y[:, 2], dim=-1) <= 2

        self.assertEqual(hits(decision).sum(), 4)
        self.assertEqual(hits(paths[:, 0]).sum(), 9)
        self.assertEqual((hits(decision) & ~hits(paths[:, 0])).sum(), 1)
        self.assertEqual((~hits(decision) & hits(paths[:, 0])).sum(), 6)

        # The matched hit arm instead counts every hit, including exactly
        # two metres. The row denominator is ten, not sixteen.
        model = seeded("choice_hit")
        x = x[:1].expand(10, -1, -1, -1)
        k = k[:1].expand(10, -1)
        _, _, loss, _, probs, nearest_ce = _choice_objective(model, x, k, y)
        torch.testing.assert_close(probs, seeded().choices(x, k)[1], atol=0, rtol=0)
        hit_count = torch.tensor([9, 0, 3, 4, 0, 0])
        torch.testing.assert_close(loss, -(hit_count * probs[0].log()).sum() / 10)
        torch.testing.assert_close(nearest_ce, -(counts * probs[0].log()).sum() / 10)
        loss.backward()
        expected = (16 * probs[0] - hit_count) / 10
        torch.testing.assert_close(model.head.bias.grad, expected)
        self.assertLess(expected[0], 0)

    def test_hit_only_distinct_paths_and_zero_for_all_misses(self):
        x, k = fixture()
        model = seeded("choice_hit")
        x[0, 0] *= 0.01  # two distinct endpoints, four duplicates
        x[1, 0] = 0  # all endpoints coincide
        y = torch.zeros(6, 4, 2)
        y[2:] = 1000
        _, _, loss, _, prob, ce = _choice_objective(model, x, k, y)
        self.assertTrue(torch.isfinite(ce))
        self.assertFalse(prob[0, 2:].any())
        torch.testing.assert_close(loss, -prob[0, :2].log().sum() / 6)
        loss.backward()
        expected = 2 * prob[0]
        expected[:2] -= 1
        torch.testing.assert_close(model.head.bias.grad, expected / 6)
        for p in model.parameters():
            self.assertTrue(torch.isfinite(p.grad).all())
        model.zero_grad(set_to_none=True)
        y[:] = 1000
        _, _, loss, _, _, ce = _choice_objective(model, x, k, y)
        self.assertEqual(loss.item(), 0)
        self.assertGreater(ce.item(), 0)
        loss.backward()
        for p in model.parameters():
            self.assertFalse(p.grad.any())

    def test_shared_paths_and_all_gradients(self):
        x, k = fixture()
        x[0, 0].zero_()
        x[1, 0, 3, 1] = 0.1
        x[2, 0, 4, 0] = -1.4
        x[3, 0] *= 2
        k[4, 1:] = 3
        first = seeded().choices(x, k)[0]
        y = first[torch.arange(6), torch.arange(6)]
        for arm in ARMS:
            model = seeded(arm, 109)
            self.assertTrue(torch.equal(first, model.choices(x, k)[0]))
            pred, z, loss, target, _, _ = _choice_objective(model, x, k, y)
            self.assertEqual(target.tolist(), list(range(6)))
            torch.testing.assert_close((pred, z), model(x, k, return_latent=True))
            self.assertEqual(z.shape, (6, 96 if arm == "choice_wide" else 48))
            loss.backward()
            for name, weight in model.named_parameters():
                self.assertIsNotNone(weight.grad, name)
                self.assertTrue(torch.isfinite(weight.grad).all(), name)
            self.assertGreater(model.encoder[0].weight.grad.abs().sum(), 0)
            if arm != "choice_focal":
                self.assertGreater(model.query.weight.grad.abs().sum(), 0)

    def test_in_memory_checkpoint_and_seed_recovery(self):
        x, k = fixture()
        for arm in ARMS:
            model = seeded(arm)
            state = packet(model)
            rng = torch.random.get_rng_state()
            restored = load_choice(archive(state), torch.device("cpu"))
            self.assertFalse(restored.training)
            self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))
            torch.testing.assert_close(
                restored.choices(x, k), seeded(arm).choices(x, k), rtol=0, atol=0
            )
            for bad in (
                dict(state, arm="scene"),
                dict(state, version=1),
                dict(state, step=-1),
                dict(state, state={}),
                dict(
                    state,
                    state={
                        **state["state"],
                        "head.bias": torch.full((6,), float("nan")),
                    },
                ),
            ):
                with self.assertRaises(ValueError):
                    load_choice(archive(bad))
        with self.assertRaises(ValueError):
            load_choice(archive(packet(SceneNet("clean"))))

    @unittest.skipUnless(torch.backends.mps.is_available(), "native MPS unavailable")
    def test_in_memory_device_transfer(self):
        x, k = fixture()
        model = seeded()
        restored = load_choice(archive(packet(model)), "mps")
        paths, p = restored.choices(x.to("mps"), k.to("mps"))
        torch.testing.assert_close(
            (paths.cpu(), p.cpu()), model.choices(x, k), atol=1e-4, rtol=1e-4
        )

    def test_step_telemetry_without_an_update(self):
        x, k = fixture()
        for model, ceiling in (
            (seeded(), 5.0),
            (seeded("choice_hit"), 5.0),
            (SceneNet("clean"), 1.0),
        ):
            # No optimizer is constructed. This test exercises the gradient
            # report, with inert stand-ins for the optimizer and its moments.
            dummy = Mock(
                param_groups=[{}],
                state={"zero": dict(exp_avg=torch.zeros(1), exp_avg_sq=torch.zeros(1))},
            )
            y = seeded().choices(x, k)[0][:, 3]
            batch = x, k, y, torch.ones(6, 4, dtype=torch.bool)
            before = [v.detach().clone() for v in model.parameters()]
            health = _step(model, dummy, batch, 1, 2)
            self.assertTrue(
                all(
                    torch.equal(a, b)
                    for a, b in zip(before, model.parameters(), strict=True)
                )
            )
            self.assertEqual(health["clipped"], health["grad_norm"] > ceiling)
            self.assertEqual(health["missing_gradients"], [])
            self.assertEqual(len(health["loss_sums"]), 4)
            norm = (
                sum(layer["gradient"] ** 2 for layer in health["layers"].values())
                ** 0.5
            )
            self.assertAlmostEqual(norm, health["grad_norm"], places=4)
            if isinstance(model, ChoiceNet):
                self.assertEqual(health["nearest_counts"], {"3": 6})
                self.assertEqual(health["selected_counts"], {"0": 6})
                self.assertAlmostEqual(health["nearest_ce"], health["loss"])
                self.assertGreater(health["brier"], 0.0)
            else:
                self.assertNotIn("nearest_counts", health)

    def test_masked_diagnostics_and_unequal_last_batch(self):
        x, k = fixture()
        model = seeded()
        paths, p = model.choices(x, k)
        y = paths[torch.arange(6), torch.arange(6)].numpy()
        y[:, 3] = np.nan
        data = dict(
            x=x.numpy(),
            kind=k.numpy(),
            y=y,
            known=np.isfinite(y[:, :, 0]),
            site=np.arange(6) % 2,
            scene=np.arange(6),
        )
        self.assertEqual(_check(data), 6)
        self.assertTrue(torch.isfinite(_batch(data, slice(None), "cpu")[2]).all())
        result = _validate(model, data, _moving(data["x"]), 4, "cpu")
        self.assertIsNone(result["by_horizon"][3])
        self.assertEqual(
            np.sum(result["nearest_by_selected"], axis=1).tolist(), [1] * 6
        )
        self.assertAlmostEqual(
            result["loss"], -float(p.detach().diag().log().mean()), places=5
        )
        self.assertAlmostEqual(
            result["brier"],
            float((p.detach() - torch.eye(6)).square().sum(1).mean()),
            places=5,
        )
        data["y"][:, 2] = [16.9, 0.0]
        hit = _validate(seeded("choice_hit"), data, _moving(data["x"]), 4, "cpu")
        self.assertAlmostEqual(
            hit["nearest_ce"], -float(p[0, 3].detach().log()), places=5
        )
        self.assertAlmostEqual(
            hit["loss"], -float(p[0, [0, 3]].detach().log().sum()), places=5
        )
        data["known"][0, 2] = False
        with self.assertRaisesRegex(ValueError, "known 3 s"):
            _check(data)
