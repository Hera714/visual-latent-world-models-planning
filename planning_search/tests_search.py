"""CPU correctness checks; these are not model or scientific validation.

Run: python -m unittest discover -s planning_search -p tests_search.py -v
"""
import unittest

import torch

try:
    from .search import optimize, representation_matrix, robust_rerank, sample_ar1
except ImportError:
    from search import optimize, representation_matrix, robust_rerank, sample_ar1


class SearchTests(unittest.TestCase):
    def setUp(self):
        self.target = torch.full((25, 2), 0.75)

    def cost(self, actions):
        return (actions - self.target).square().mean(dim=(1, 2))

    def test_representations_shapes_finite_and_gradients(self):
        for representation in ("full", "hold", "linear", "cubic"):
            with self.subTest(representation=representation):
                matrix = representation_matrix(representation)
                controls = 25 if representation == "full" else 5
                params = torch.ones(2, controls, 2, requires_grad=True)
                actions = matrix @ params
                self.assertEqual(tuple(actions.shape), (2, 25, 2))
                self.assertTrue(torch.isfinite(actions).all())
                torch.testing.assert_close(actions, torch.ones_like(actions))
                actions.square().sum().backward()
                self.assertTrue(torch.isfinite(params.grad).all())
                if representation in ("linear", "cubic"):
                    torch.testing.assert_close(matrix[[0, 6, 12, 18, 24]], torch.eye(5))
                if representation == "hold":
                    torch.testing.assert_close(matrix, torch.eye(5).repeat_interleave(5, dim=0))

    def test_cubic_natural_boundary(self):
        # CubicSpline's linear matrix must reproduce any affine trajectory.
        matrix = representation_matrix("cubic", dtype=torch.float64)
        values = torch.linspace(-2, 3, 5, dtype=torch.float64)
        torch.testing.assert_close(matrix @ values, torch.linspace(-2, 3, 25, dtype=torch.float64))

    def test_ar1_statistics_and_reference_noise_order(self):
        generator = torch.Generator().manual_seed(73)
        noise = sample_ar1((12000, 5, 10), generator, 0.8, full=True).reshape(-1, 25, 2)
        std = noise.std(dim=0)
        self.assertLess(float((std - 1).abs().max()), 0.035)
        x, y = noise[:, :-1].flatten(), noise[:, 1:].flatten()
        correlation = ((x - x.mean()) * (y - y.mean())).mean() / (x.std(unbiased=False) * y.std(unbiased=False))
        self.assertAlmostEqual(float(correlation), 0.8, delta=0.015)
        actual = sample_ar1((7, 5, 10), torch.Generator().manual_seed(9), full=True)
        expected = torch.randn(7, 5, 10, generator=torch.Generator().manual_seed(9))
        self.assertTrue(torch.equal(actual, expected))
        controls = sample_ar1((10000, 5, 2), torch.Generator().manual_seed(4), -0.5)
        self.assertLess(float((controls.std(dim=0) - 1).abs().max()), 0.035)
        self.assertAlmostEqual(float((controls[:, 1:] * controls[:, :-1]).mean()), -0.5, delta=0.025)

    def test_exact_reference_cem(self):
        cfg = {"samples": 60, "elites": 12, "iterations": 7, "var_scale": 0.9}
        generator = torch.Generator().manual_seed(82)
        mu, sigma = torch.zeros(5, 10), torch.full((5, 10), 0.9)
        for _ in range(cfg["iterations"]):
            actions = torch.randn(60, 5, 10, generator=generator) * sigma + mu
            actions[0] = mu
            costs = self.cost(actions.reshape(-1, 25, 2))
            elite = actions[torch.argsort(costs)[:12]]
            mu = elite.mean(dim=0)
            sigma = elite.std(dim=0)
        result, metadata = optimize(self.cost, cfg, "cpu", 82)
        self.assertTrue(torch.equal(result, mu.reshape(1, 25, 2)))
        self.assertTrue(torch.equal(metadata["final_sigma"], sigma))
        self.assertTrue(metadata["exact_reference_cem_path"])
        self.assertEqual(metadata["forward_candidates"], 420)
        self.assertEqual(metadata["forward_batches"], 7)
        self.assertEqual(metadata["backward_batches"], 0)
        self.assertEqual(tuple(metadata["candidates"].shape), (9, 25, 2))
        self.assertFalse(metadata["final_mean_rescored"])

    def test_cem_all_representations_and_independent_modifications(self):
        for representation in ("full", "hold", "linear", "cubic"):
            with self.subTest(representation=representation):
                result, metadata = optimize(self.cost, {"representation": representation, "samples": 80, "elites": 12, "iterations": 8}, seed=6)
                self.assertEqual(tuple(result.shape), (1, 25, 2))
                self.assertTrue(torch.isfinite(result).all())
                self.assertLess(float(self.cost(result)), float(self.cost(torch.zeros_like(result))))
        for modification in ({"rho": 0.8}, {"mean_smoothing": 0.3}, {"momentum": 0.4}, {"variance_floor": 0.09}, {"entropy_reset": True, "entropy_reset_threshold": 2}):
            with self.subTest(modification=modification):
                result, metadata = optimize(self.cost, {"samples": 40, "elites": 8, "iterations": 4, **modification}, seed=2)
                self.assertTrue(torch.isfinite(result).all())
                self.assertFalse(metadata["exact_reference_cem_path"])
                if "variance_floor" in modification:
                    self.assertGreaterEqual(float(metadata["final_sigma"].min()), 0.3 - 1e-6)
                if "entropy_reset" in modification:
                    self.assertEqual(metadata["entropy_reset_iterations"], [1, 2, 3, 4])

    def test_mppi_reduces_quadratic_and_records_ess(self):
        for temperature in (0.2, 1.0):
            with self.subTest(temperature=temperature):
                cfg = {"planner": "mppi", "representation": "hold", "samples": 160, "iterations": 18, "temperature": temperature}
                result, metadata = optimize(self.cost, cfg, seed=45)
                self.assertLess(float(self.cost(result)), 0.2)
                self.assertEqual(len(metadata["ess"]), 18)
                self.assertTrue(all(1 <= ess <= 160.0001 for ess in metadata["ess"]))
                self.assertTrue(metadata["fixed_isotropic_noise"])
                self.assertEqual(metadata["forward_candidates"], 160 * 18)

    def test_mppi_constant_cost_is_stable(self):
        result, metadata = optimize(lambda actions: torch.full((len(actions),), 1e20), {"planner": "mppi", "samples": 40, "iterations": 2}, seed=9)
        self.assertTrue(torch.isfinite(result).all())
        self.assertAlmostEqual(metadata["ess"][0], 40, places=3)

    def test_gradient_reduces_quadratic_and_counts_exactly(self):
        for representation in ("full", "hold", "linear", "cubic"):
            with self.subTest(representation=representation):
                cfg = {"planner": "gradient", "representation": representation, "restarts": 8, "steps": 60, "lr": 0.1, "gradient_batch_size": 3}
                result, metadata = optimize(self.cost, cfg, seed=3)
                self.assertLess(float(self.cost(result)), 0.003)
                self.assertEqual(metadata["forward_candidates"], 8 * 60 + 8)
                self.assertEqual(metadata["backward_candidates"], 8 * 60)
                self.assertEqual(metadata["backward_batches"], 3 * 60)
                self.assertEqual(metadata["forward_batches"], 3 * 60 + 3)
                self.assertEqual(metadata["final_rescore_candidates"], 8)
                self.assertAlmostEqual(metadata["final_cost"], float(self.cost(result)), places=6)

    def test_gradient_disconnected_evaluator_fails(self):
        with self.assertRaisesRegex(RuntimeError, "differentiable"):
            optimize(lambda actions: self.cost(actions).detach(), {"planner": "gradient", "steps": 1})
        unrelated = torch.tensor(1.0, requires_grad=True)
        with self.assertRaisesRegex(RuntimeError, "disconnected"):
            optimize(lambda actions: unrelated.expand(len(actions)), {"planner": "gradient", "steps": 1})

    def test_no_implicit_action_clipping_and_explicit_bounds(self):
        target = torch.full((25, 2), 2.5)
        cost = lambda actions: (actions - target).square().mean(dim=(1, 2))
        cfg = {"planner": "gradient", "representation": "hold", "steps": 80, "lr": 0.1, "restarts": 2}
        actions, _ = optimize(cost, cfg, seed=10)
        self.assertGreater(float(actions.min()), 1.0)
        bounded, _ = optimize(cost, {**cfg, "bounds": [-0.4, 0.4]}, seed=10)
        self.assertLessEqual(float(bounded.abs().max()), 0.400001)
        trusted, metadata = optimize(cost, {**cfg, "trust_bound": 0.2}, seed=10)
        self.assertLessEqual(float(trusted.abs().max()), 0.200001)
        self.assertEqual(metadata["trust_bound"], 0.2)

    def test_robust_rerank_exact_extra_evaluation_count(self):
        _, search_metadata = optimize(self.cost, {"samples": 40, "elites": 8, "iterations": 2}, seed=2)
        actual_sizes = []
        def counted(actions):
            actual_sizes.append(len(actions))
            return self.cost(actions)
        result = robust_rerank(counted, search_metadata, {"robust_batch_size": 7}, seed=5)
        metadata = result["metadata"]
        for key in ("original", "mean", "mean_std"):
            self.assertEqual(tuple(result[key].shape), (1, 25, 2))
            self.assertTrue(torch.isfinite(result[key]).all())
        self.assertEqual(metadata["additional_evaluation_candidates"], 54)
        self.assertEqual(metadata["forward_candidates"], sum(actual_sizes))
        self.assertEqual(sum(actual_sizes), 54)
        self.assertEqual(metadata["backward_batches"], 0)
        self.assertEqual(tuple(metadata["perturbed_costs"].shape), (9, 5))
        torch.testing.assert_close(metadata["mean_std_scores"], metadata["perturbed_mean"] + metadata["perturbed_std"])
        again = robust_rerank(self.cost, search_metadata, {"robust_batch_size": 7}, seed=5)
        torch.testing.assert_close(metadata["perturbed_costs"], again["metadata"]["perturbed_costs"])

    def test_robust_common_noise_and_nominal_separation(self):
        candidates = torch.stack([torch.zeros(25, 2), torch.ones(25, 2)])
        outputs = []
        def record(actions):
            outputs.append(actions.clone())
            return self.cost(actions)
        result = robust_rerank(record, candidates, {"robust_batch_size": 32}, seed=4)
        self.assertEqual([len(batch) for batch in outputs], [2, 10])
        noise = outputs[1].reshape(2, 5, 25, 2) - candidates[:, None]
        torch.testing.assert_close(noise[0], noise[1])
        metadata = result["metadata"]
        torch.testing.assert_close(metadata["nominal_costs"], self.cost(candidates))
        self.assertFalse(metadata["nominal_in_perturbation_statistics"])

    def test_rng_isolation_and_reproducibility(self):
        torch.manual_seed(99)
        before = torch.random.get_rng_state().clone()
        cfg = {"samples": 40, "elites": 8, "iterations": 3}
        first, _ = optimize(self.cost, cfg, seed=7)
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
        second, _ = optimize(self.cost, cfg, seed=7)
        self.assertTrue(torch.equal(first, second))

    def test_invalid_configuration_and_cost_shape(self):
        with self.assertRaises(ValueError):
            optimize(self.cost, {"elites": 1})
        with self.assertRaises(ValueError):
            optimize(self.cost, {"planner": "unknown"})
        with self.assertRaisesRegex(ValueError, "shape"):
            optimize(lambda actions: actions.sum(), {"samples": 4, "elites": 2, "iterations": 1})
        with self.assertRaisesRegex(ValueError, "non-finite"):
            optimize(lambda actions: torch.full((len(actions),), float("nan")), {"samples": 4, "elites": 2, "iterations": 1})


if __name__ == "__main__":
    unittest.main()
