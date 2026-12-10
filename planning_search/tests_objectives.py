"""CPU-only synthetic checks; no checkpoint, simulator, dataset, GPU or CEM.

Run: python -B -m unittest discover -s planning_search -p tests_objectives.py -v
"""
import importlib.util
import math
from pathlib import Path
import unittest

import numpy as np
import torch

try:
    from .objectives import (compute, estimate_training_scales, physical_cost,
                             rgb_mask_weights, visualize_rgb_weights, _area_pool)
except ImportError:
    from objectives import (compute, estimate_training_scales, physical_cost,
                            rgb_mask_weights, visualize_rgb_weights, _area_pool)


class ObjectivesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        source = Path(__file__).with_name("original_objective_source.py")
        spec = importlib.util.spec_from_file_location("planning_search_original_objective", source)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        cls.original = staticmethod(module.create_objective_fn)

    def tensors(self, batch=2, singleton_goal=False, grad=False):
        generator = torch.Generator(device="cpu").manual_seed(71)
        pred = {"visual": torch.randn(batch, 6, 196, 384, generator=generator,
                                      device="cpu", requires_grad=grad),
                "proprio": torch.randn(batch, 6, 4, generator=generator,
                                       device="cpu", requires_grad=grad)}
        g = 1 if singleton_goal else batch
        goal = {"visual": torch.randn(g, 1, 196, 384, generator=generator, device="cpu"),
                "proprio": torch.randn(g, 1, 4, generator=generator, device="cpu")}
        actions = torch.randn(batch, 25, 2, generator=generator, device="cpu", requires_grad=grad)
        return pred, goal, actions

    def scalar_path(self, values):
        pred = {"visual": torch.tensor(values, dtype=torch.float32, device="cpu")
                .sqrt()[None, :, None, None].expand(1, 6, 196, 384),
                "proprio": torch.zeros(1, 6, 2, device="cpu")}
        goal = {name: torch.zeros_like(value[:, :1]) for name, value in pred.items()}
        return pred, goal, torch.zeros(1, 25, 2, device="cpu")

    def test_terminal_exact_original_default_and_alpha(self):
        for singleton in (False, True):
            pred, goal, actions = self.tensors(singleton_goal=singleton)
            for alpha in (0, 1, 2.5):
                actual, components = compute(pred, goal, actions, {"proprio_weight": alpha})
                # Broadcast goals explicitly to avoid nn.MSELoss's harmless warning.
                expanded_goal = {key: value.expand(pred[key].shape[0], *value.shape[1:])
                                 for key, value in goal.items()}
                expected = self.original(alpha=alpha, base=1, mode="last")(pred, expanded_goal)
                self.assertTrue(torch.equal(actual, expected), (actual, expected))
                self.assertTrue(all(value.shape == (2,) for value in components.values()))

    def test_initial_excluded_from_terminal_discounted_mean(self):
        for temporal in ("terminal", "discounted", "mean"):
            total, _ = compute(*self.scalar_path([1e6, 0, 0, 0, 0, 0]), {"temporal": temporal})
            torch.testing.assert_close(total, torch.zeros(1))

    def test_discounted_intermediate_normalized_once(self):
        total, components = compute(*self.scalar_path([99, 1, 4, 9, 16, 25]),
                                    {"temporal": "discounted"})
        weights = .8 ** torch.arange(4)
        middle = (torch.tensor([1., 4., 9., 16.]) * weights).sum() / weights.sum()
        torch.testing.assert_close(total, (25 + .25 * middle).reshape(1))
        torch.testing.assert_close(components["intermediate"], middle.reshape(1))

    def test_mean_future_five(self):
        total, _ = compute(*self.scalar_path([99, 1, 4, 9, 16, 25]), {"temporal": "mean"})
        torch.testing.assert_close(total, torch.tensor([11.]))

    def test_progress_penalizes_only_increases_including_initial_transition(self):
        total, c = compute(*self.scalar_path([0, 4, 1, 9, 4, 16]), {"temporal": "progress"})
        torch.testing.assert_close(c["intermediate"], torch.tensor([(4 + 8 + 12) / 5]))
        torch.testing.assert_close(total, torch.tensor([16 + .25 * (4 + 8 + 12) / 5]))
        decreasing, _ = compute(*self.scalar_path([25, 16, 9, 4, 1, 0]), {"temporal": "progress"})
        torch.testing.assert_close(decreasing, torch.zeros(1))

    def test_progress_combines_modalities_before_relu(self):
        pred, goal, actions = self.scalar_path([0, 4, 0, 4, 0, 4])
        pred["proprio"] = torch.tensor([4., 0., 4., 0., 4., 0.]).sqrt()[None, :, None]
        goal["proprio"] = torch.zeros(1, 1, 1)
        total, c = compute(pred, goal, actions, {"temporal": "progress"})
        torch.testing.assert_close(c["intermediate"], torch.zeros(1))
        torch.testing.assert_close(total, torch.tensor([4.]))

    def test_normalization_and_weighting(self):
        pred, goal, actions = self.scalar_path([1, 1, 1, 1, 1, 4])
        pred["proprio"] = torch.full((1, 6, 2), 3.)
        total, _ = compute(pred, goal, actions,
                           {"normalize": True, "visual_weight": 2, "proprio_weight": 3},
                           {"visual_scale": 2., "proprio_scale": 9.})
        torch.testing.assert_close(total, torch.tensor([7.]))
        with self.assertRaises(ValueError):
            compute(pred, goal, actions, {"normalize": True})
        with self.assertRaises(ValueError):
            compute(pred, goal, actions, {"normalize": True},
                    {"visual_scale": 0, "proprio_scale": 1})

    def test_patch_weighted_mse_mean_one(self):
        pred, goal, actions = self.tensors()
        weights = torch.arange(1, 197, dtype=torch.float32)
        total, _ = compute(pred, goal, actions, {"patch": "object"},
                           {"patch_weights": {"object": weights}})
        expected = ((pred["visual"][:, -1:] - goal["visual"]).square()
                    * (weights / weights.mean())[None, None, :, None]).mean((1, 2, 3))
        expected += (pred["proprio"][:, -1:] - goal["proprio"]).square().mean((1, 2))
        torch.testing.assert_close(total, expected)
        with self.assertRaises(ValueError):
            compute(pred, goal, actions, {"patch": "object"})

    def test_smooth_standardized_action_mean_square(self):
        pred, goal, actions = self.scalar_path([0] * 6)
        actions = torch.arange(25, dtype=torch.float32)[None, :, None].expand(1, 25, 2)
        total, c = compute(pred, goal, actions, {"smooth_weight": 2})
        torch.testing.assert_close(c["smooth"], torch.ones(1))
        torch.testing.assert_close(total, torch.tensor([2.]))

    def test_physical_periodic_angle_and_position(self):
        target = torch.tensor([0., 0., 100., 100., .01], dtype=torch.float64)
        state = torch.tensor([[999., -999., 120., 100., 2 * math.pi - .01]],
                             dtype=torch.float64, requires_grad=True)
        cost = physical_cost(state, target)
        torch.testing.assert_close(cost, torch.tensor([1 + (.02 / (math.pi / 9))**2],
                                                       dtype=torch.float64))
        cost.sum().backward()
        self.assertTrue(torch.isfinite(state.grad).all())
        self.assertGreater(state.grad[0, 2].abs().item(), 0)
        self.assertGreater(state.grad[0, 4].abs().item(), 0)

    def test_physical_modes_and_callback_gradients(self):
        pred, goal, actions = self.tensors(grad=True)
        def decode(p):
            return torch.cat((p["proprio"], p["visual"][:, :, 0, :1]), dim=-1)
        context = {"physical_decode": decode, "physical_goal": torch.zeros(5)}
        total, c = compute(pred, goal, actions, {"physical_weight": .5, "smooth_weight": .2}, context)
        torch.testing.assert_close(total, c["latent_total"] + .5*c["physical"] + .2*c["smooth"])
        total.sum().backward()
        for tensor in (*pred.values(), actions):
            self.assertTrue(torch.isfinite(tensor.grad).all())
            self.assertGreater(tensor.grad.abs().sum().item(), 0)
        only, c = compute(pred, goal, actions,
                          {"physical_only": True, "smooth_weight": 999}, context)
        torch.testing.assert_close(only, c["physical"])
        self.assertTrue(torch.equal(c["smooth_weighted"], torch.zeros(2)))
        with self.assertRaises(ValueError):
            compute(pred, goal, actions, {"physical_only": True})

    def test_all_temporal_modes_differentiable(self):
        for mode in ("terminal", "discounted", "mean", "progress"):
            pred, goal, actions = self.tensors(grad=True)
            total, c = compute(pred, goal, actions, {"temporal": mode, "smooth_weight": .1})
            total.sum().backward()
            for value in (*pred.values(), actions):
                self.assertTrue(torch.isfinite(value.grad).all())
            torch.testing.assert_close(c["visual"] + c["proprio"], c["latent_total"])

    def test_scale_estimator_train_samples_only_interface(self):
        scales = estimate_training_scales({"visual": [1., 3.], "proprio": [0., 0.]})
        self.assertEqual(scales["visual_scale"], 2.)
        self.assertEqual(scales["visual_count"], 2)
        self.assertTrue(scales["proprio_floored"])
        for bad in ([], [-1], [float("nan")]):
            with self.assertRaises(ValueError):
                estimate_training_scales({"visual": bad, "proprio": [1]})


class RGBWeightsTests(unittest.TestCase):
    def image(self, h=227, w=311):
        image = np.full((h, w, 3), 255, dtype=np.uint8)
        image[:3, :] = (211, 211, 211)  # LightGray walls, not Block
        image[30:90, 20:80] = (119, 136, 153)  # edge
        image[34:86, 24:76] = (143, 163, 184)  # light_color fill
        image[120:175, 160:220] = (144, 238, 144)  # target green
        image[180:200, 60:80] = (65, 105, 225)  # blue Agent
        image[184:196, 64:76] = (78, 126, 255)  # Agent light_color
        return image

    def test_reliable_gray_block_mask_excludes_green_agent_walls(self):
        image = self.image()
        weights, mask, stats = rgb_mask_weights(image, return_stats=True)
        self.assertEqual(stats["block_pixels"], 60*60)
        self.assertEqual(stats["agent_pixels"], 20*20)
        self.assertEqual(stats["block_green_overlap"], 0)
        self.assertFalse(mask[120:175, 160:220].any())
        self.assertFalse(mask[:3].any())
        self.assertFalse(mask[180:200, 60:80].any())
        for value in weights.values():
            self.assertEqual(tuple(value.shape), (196,))
            self.assertTrue(torch.isfinite(value).all())
            self.assertGreater(value.min().item(), 0)
            torch.testing.assert_close(value.mean(), torch.tensor(1.))
        self.assertGreater(stats["object_nonempty_patches"], 0)
        self.assertLess(stats["object_nonempty_patches"], 196)
        obj = weights["object"].reshape(14, 14)
        fore = weights["foreground"].reshape(14, 14)
        self.assertGreater(fore[11, 3].item(), obj[11, 3].item())
        peak = int(weights["spatial"].argmax())
        py, px = divmod(peak, 14)
        cx, cy = stats["block_center_xy_normalized"]
        self.assertLess(abs((px+.5)/14 - cx), 1/14)
        self.assertLess(abs((py+.5)/14 - cy), 1/14)

    def test_area_pool_exact_nondivisible_size(self):
        mask = np.zeros((227, 311), dtype=bool)
        mask[31:89, 23:79] = True
        pooled = _area_pool(mask)
        self.assertAlmostEqual(float(pooled.mean()), float(mask.mean()), places=12)
        self.assertGreaterEqual(pooled.min(), 0)
        self.assertLessEqual(pooled.max(), 1 + 1e-12)

    def test_float_chw_and_visualization(self):
        image = self.image()
        weights, mask = rgb_mask_weights(image)
        other, other_mask = rgb_mask_weights(torch.tensor(image.transpose(2, 0, 1)).float() / 255)
        np.testing.assert_array_equal(mask, other_mask)
        for mode in weights:
            torch.testing.assert_close(weights[mode], other[mode])
        overlays = visualize_rgb_weights(image, weights, mask)
        self.assertEqual(len(overlays), 5)
        for overlay in overlays.values():
            self.assertEqual(overlay.shape, image.shape)
            self.assertEqual(overlay.dtype, np.uint8)

    def test_empty_block_and_invalid_image_fail_closed(self):
        green_only = np.full((224, 224, 3), (144, 238, 144), dtype=np.uint8)
        with self.assertRaises(ValueError):
            rgb_mask_weights(green_only)
        with self.assertRaises(ValueError):
            rgb_mask_weights(np.full((224, 224, 3), -1.))


if __name__ == "__main__":
    unittest.main(verbosity=2)
