"""Stage C search methods over normalized 25-step, two-dimensional actions.

Only the supplied evaluator knows the world model or physical action transform.
No action bounds are imposed unless explicitly configured. All random draws use
an isolated CPU Generator, including when evaluation takes place on CUDA.
"""
from collections.abc import Mapping
import math

import torch


HORIZON = 25
ACTION_DIM = 2


def _get(cfg, key, default=None):
    return cfg.get(key, default) if isinstance(cfg, Mapping) else getattr(cfg, key, default)


def representation_matrix(representation="full", knots=5, device="cpu", dtype=torch.float32):
    """Return the differentiable linear control-point-to-action map [25,K]."""
    if representation == "full":
        return torch.eye(HORIZON, device=device, dtype=dtype)
    if knots < 2 or knots > HORIZON:
        raise ValueError("knots must be between 2 and 25")
    x = torch.linspace(0, HORIZON - 1, knots, dtype=torch.float64)
    t = torch.arange(HORIZON, dtype=torch.float64)
    if representation == "hold":
        if HORIZON % knots:
            raise ValueError("hold requires knots to divide 25")
        matrix = torch.eye(knots).repeat_interleave(HORIZON // knots, dim=0)
    elif representation == "linear":
        right = torch.searchsorted(x, t, right=True).clamp(1, knots - 1)
        left = right - 1
        fraction = (t - x[left]) / (x[right] - x[left])
        matrix = torch.zeros(HORIZON, knots, dtype=torch.float64)
        matrix[torch.arange(HORIZON), left] = 1 - fraction
        matrix[torch.arange(HORIZON), right] = fraction
    elif representation == "cubic":
        from scipy.interpolate import CubicSpline
        matrix = torch.from_numpy(CubicSpline(x.numpy(), torch.eye(knots, dtype=torch.float64).numpy(), axis=0, bc_type="natural")(t.numpy()))
    else:
        raise ValueError(f"Unknown representation: {representation}")
    return matrix.to(device=device, dtype=dtype)


def sample_ar1(shape, generator, rho=0.0, device="cpu", dtype=torch.float32, full=False):
    """Unit marginal-std AR(1), over time independently in each action channel.

    full=True draws [B,5,10] before viewing as [B,25,2], preserving the
    reference CEM's random-number order exactly when rho=0.
    """
    if not -1 < rho < 1:
        raise ValueError("rho must be strictly between -1 and 1")
    noise = torch.randn(tuple(shape), generator=generator, device="cpu", dtype=dtype)
    if rho:
        temporal = noise.reshape(shape[0], HORIZON, ACTION_DIM) if full else noise
        scale = math.sqrt(1 - rho * rho)
        for t in range(1, temporal.shape[1]):
            temporal[:, t] = rho * temporal[:, t - 1] + scale * temporal[:, t]
    return noise.to(device)


def _bound(actions, bounds):
    if bounds is None:
        return actions
    if isinstance(bounds, Mapping):
        lo, hi = bounds["low"], bounds["high"]
    else:
        if len(bounds) != 2:
            raise ValueError("bounds must contain lower and upper limits")
        lo, hi = bounds
    lo = torch.as_tensor(lo, dtype=actions.dtype, device=actions.device)
    hi = torch.as_tensor(hi, dtype=actions.dtype, device=actions.device)
    if torch.any(lo > hi):
        raise ValueError("bounds lower limit exceeds upper limit")
    return torch.maximum(torch.minimum(actions, hi), lo)


def _check_costs(costs, count):
    if not isinstance(costs, torch.Tensor) or costs.shape != (count,):
        raise ValueError(f"evaluate must return a Tensor of shape [{count}]")
    if not torch.isfinite(costs).all():
        raise ValueError("evaluate returned non-finite costs")
    return costs


class _Evaluation:
    def __init__(self, evaluate, device):
        self.evaluate = evaluate
        self.device = torch.device(device)
        self.forward_batches = 0
        self.forward_candidates = 0
        self.backward_batches = 0
        self.backward_candidates = 0
        self.records = []
        self.cuda = self.device.type == "cuda"
        if self.cuda:
            torch.cuda.reset_peak_memory_stats(self.device)

    def __call__(self, actions, phase):
        self.forward_batches += 1
        self.forward_candidates += actions.shape[0]
        self.records.append({"phase": phase, "candidates": actions.shape[0]})
        return _check_costs(self.evaluate(actions), actions.shape[0])

    def metadata(self):
        return {
            "forward_batches": self.forward_batches,
            "forward_candidates": self.forward_candidates,
            "backward_batches": self.backward_batches,
            "backward_candidates": self.backward_candidates,
            "evaluation_batches": self.records,
            "peak_memory_allocated_bytes": torch.cuda.max_memory_allocated(self.device) if self.cuda else 0,
            "peak_memory_reserved_bytes": torch.cuda.max_memory_reserved(self.device) if self.cuda else 0,
            "accounting_note": "Forward candidates and backward batches are reported separately; no forward/backward equivalence is assumed.",
        }


def _setup(cfg, device, seed):
    representation = _get(cfg, "representation", "full")
    knots = int(_get(cfg, "knots", 5))
    matrix = representation_matrix(representation, knots, device)
    shape = (5, 10) if representation == "full" else (knots, ACTION_DIM)
    mu = torch.zeros(shape, device=device)
    initial = _get(cfg, "initial_mean", None)
    if initial is not None:
        initial = torch.as_tensor(initial, dtype=mu.dtype, device=device)
        if initial.numel() == mu.numel():
            mu = initial.reshape(shape).clone()
        elif initial.numel() == HORIZON * ACTION_DIM:
            mu = (torch.linalg.pinv(matrix) @ initial.reshape(HORIZON, ACTION_DIM)).reshape(shape)
        else:
            raise ValueError("initial_mean must be control points or [25,2] actions")
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    bounds = _get(cfg, "bounds", None)

    def decode(params):
        if representation == "full":
            actions = params.reshape(-1, HORIZON, ACTION_DIM)
        else:
            actions = torch.matmul(matrix, params.reshape(-1, knots, ACTION_DIM))
        return _bound(actions, bounds)

    return representation, shape, mu, generator, decode


def _update_mean(old, new, velocity, smoothing, momentum):
    # Avoid extra floating-point operations in the exact reference path.
    if smoothing:
        new = (1 - smoothing) * new + smoothing * old
    if momentum:
        velocity = momentum * velocity + (new - old)
        new = old + velocity
    return new, velocity


def optimize(evaluate, cfg, device="cpu", seed=0):
    """Return (actions[1,25,2], metadata) for cem/mppi/gradient.

    Defaults reproduce the reference CEM's sampling/update path. variance_floor
    is a variance (the standard deviation is floored at its square root).
    Bounds are in normalized action coordinates and default to None.
    """
    planner = _get(cfg, "planner", "cem").lower()
    if planner not in {"cem", "mppi", "gradient"}:
        raise ValueError(f"Unknown planner: {planner}")
    representation, shape, mu, generator, decode = _setup(cfg, device, seed)
    accounting = _Evaluation(evaluate, device)
    if planner == "gradient":
        result, metadata = _gradient(accounting, cfg, device, mu, shape, generator, decode, representation)
    else:
        result, metadata = _sampling(accounting, cfg, device, mu, shape, generator, decode, representation, planner)
    metadata.update(accounting.metadata())
    metadata.update({"planner": planner, "representation": representation, "seed": int(seed), "bounds": _get(cfg, "bounds", None)})
    return result.detach(), metadata


def _sampling(evaluate, cfg, device, mu, shape, generator, decode, representation, planner):
    samples = int(_get(cfg, "samples", 300))
    elites = int(_get(cfg, "elites", 30))
    iterations = int(_get(cfg, "iterations", 30))
    scale = float(_get(cfg, "var_scale", 1.0))
    rho = float(_get(cfg, "rho", 0.0))
    smoothing = float(_get(cfg, "mean_smoothing", 0.0))
    momentum = float(_get(cfg, "momentum", 0.0))
    variance_floor = float(_get(cfg, "variance_floor", 0.0))
    entropy_reset = bool(_get(cfg, "entropy_reset", False))
    if samples < 1 or iterations < 1 or (planner == "cem" and not 2 <= elites <= samples):
        raise ValueError("Require positive samples/iterations and 2 <= CEM elites <= samples")
    if scale <= 0 or variance_floor < 0 or not 0 <= smoothing <= 1 or not 0 <= momentum < 1:
        raise ValueError("Invalid scale, variance floor, smoothing, or momentum")
    sigma = torch.full_like(mu, scale)
    velocity = torch.zeros_like(mu)
    history, sigma_history, ess_history, resets = [], [], [], []
    temperature = float(_get(cfg, "temperature", 1.0))
    if planner == "mppi" and temperature <= 0:
        raise ValueError("temperature must be positive")
    exact = planner == "cem" and representation == "full" and rho == 0 and smoothing == 0 and momentum == 0 and variance_floor == 0 and not entropy_reset and _get(cfg, "bounds", None) is None
    with torch.no_grad():
        for iteration in range(iterations):
            noise = sample_ar1((samples,) + shape, generator, rho, device, full=representation == "full")
            params = noise * (sigma if planner == "cem" else scale) + mu
            params[0] = mu
            actions = decode(params)
            costs = evaluate(actions, "search")
            order = torch.argsort(costs)
            old = mu
            if planner == "cem":
                selected = params[order[:elites]]
                new_mu = selected.mean(dim=0)
                sigma = selected.std(dim=0, unbiased=True)
                if variance_floor:
                    sigma = sigma.clamp_min(math.sqrt(variance_floor))
                if entropy_reset and sigma.mean().item() < scale * float(_get(cfg, "entropy_reset_threshold", 0.05)):
                    sigma = torch.full_like(sigma, scale)
                    resets.append(iteration + 1)
            else:
                # Dimensionless temperature after stable within-batch cost scaling.
                cost_scale = costs.std(unbiased=False).clamp_min(torch.finfo(costs.dtype).eps)
                weights = torch.softmax(-((costs - costs.min()) / cost_scale) / temperature, dim=0)
                new_mu = torch.sum(params * weights.reshape((-1,) + (1,) * len(shape)), dim=0)
                ess_history.append(float(1 / weights.square().sum()))
            mu, velocity = _update_mean(old, new_mu, velocity, smoothing, momentum)
            history.append({"iteration": iteration + 1, "best_cost": float(costs[order[0]]), "nominal_cost": float(costs[0]), "mean_cost": float(costs.mean())})
            sigma_history.append({"mean": float(sigma.mean()), "min": float(sigma.min()), "max": float(sigma.max())})
        top_count = min(int(_get(cfg, "top_candidates", 8)), samples)
        if top_count < 1:
            raise ValueError("top_candidates must be positive")
        top_actions = actions[order[:top_count]].detach().clone()
        result = decode(mu.unsqueeze(0))
    metadata = {
        "exact_reference_cem_path": exact,
        "iterations": history,
        "convergence_curve": [row["best_cost"] for row in history],
        "sigma_history": sigma_history,
        "final_sigma": sigma.detach(),
        "top_actions": top_actions,
        "top_costs": costs[order[:top_count]].detach(),
        "candidates": torch.cat([top_actions, result], dim=0).detach(),
        "candidate_order": "final sampled candidates ordered by nominal cost, then final mean",
        "final_mean": result.detach(),
        "final_mean_rescored": False,
        "entropy_reset_iterations": resets,
        "variance_floor_units": "variance",
    }
    if planner == "mppi":
        metadata.update({"ess": ess_history, "temperature": temperature, "noise_std": scale, "method_note": "sampling-based MPPI with no unverified optimal-control guarantee", "temperature_normalization": "within-batch population cost standard deviation", "fixed_isotropic_noise": rho == 0})
    return result, metadata


def _gradient(evaluate, cfg, device, mu, shape, generator, decode, representation):
    restarts = int(_get(cfg, "restarts", 8))
    steps = int(_get(cfg, "gradient_steps", _get(cfg, "steps", 60)))
    batch_size = int(_get(cfg, "gradient_batch_size", min(2, restarts)))
    lr = float(_get(cfg, "lr", 0.03))
    scale = float(_get(cfg, "var_scale", 1.0))
    rho = float(_get(cfg, "rho", 0.0))
    trust_bound = _get(cfg, "trust_bound", None)
    if min(restarts, steps, batch_size) < 1 or lr <= 0 or scale <= 0:
        raise ValueError("Gradient restarts/steps/batch size, lr, var_scale must be positive")
    initial = sample_ar1((restarts,) + shape, generator, rho, device, full=representation == "full") * scale + mu
    initial[0] = mu
    final_actions, histories = [], []
    trust_center = mu.detach().clone()
    bound = None
    if trust_bound is not None:
        bound = torch.as_tensor(trust_bound, device=device, dtype=mu.dtype)
        if torch.any(bound <= 0):
            raise ValueError("trust_bound must be positive (symmetric control-parameter radius)")
    for start in range(0, restarts, batch_size):
        params = initial[start:start + batch_size].clone()
        if bound is not None:
            params = torch.maximum(torch.minimum(params, trust_center + bound), trust_center - bound)
        params.requires_grad_(True)
        optimizer = torch.optim.Adam([params], lr=lr)
        curve = []
        for step in range(steps):
            optimizer.zero_grad(set_to_none=True)
            with torch.enable_grad():
                costs = evaluate(decode(params), "gradient_search")
                if not costs.requires_grad:
                    raise RuntimeError("Gradient optimization requires differentiable evaluate; rollout may be wrapped in no_grad. Remove that wrapper upstream.")
                gradient = torch.autograd.grad(costs.sum(), params, allow_unused=True)[0]
            if gradient is None:
                raise RuntimeError("evaluate costs are disconnected from action parameters")
            if not torch.isfinite(gradient).all():
                raise RuntimeError("Non-finite action gradients")
            evaluate.backward_batches += 1
            evaluate.backward_candidates += params.shape[0]
            params.grad = gradient
            optimizer.step()
            with torch.no_grad():
                if bound is not None:
                    params.copy_(torch.maximum(torch.minimum(params, trust_center + bound), trust_center - bound))
            curve.append(float(costs.detach().min()))
        with torch.no_grad():
            final_actions.append(decode(params).detach())
        histories.append({"restart_start": start, "batch_size": params.shape[0], "best_cost_per_step": curve})
    actions = torch.cat(final_actions, dim=0)
    # Rescore every post-update restart, using the configured small batch size.
    with torch.no_grad():
        costs = torch.cat([evaluate(actions[i:i + batch_size], "final_rescore") for i in range(0, restarts, batch_size)])
        order = torch.argsort(costs)
    top_count = min(int(_get(cfg, "top_candidates", 8)), restarts)
    if top_count < 1:
        raise ValueError("top_candidates must be positive")
    result = actions[order[:1]]
    return result, {
        "gradient_histories": histories,
        "convergence_curve": [min(h["best_cost_per_step"][i] for h in histories) for i in range(steps)],
        "gradient_feasible": True,
        "gradient_batch_size": batch_size,
        "restarts": restarts,
        "steps": steps,
        "lr": lr,
        "trust_bound": trust_bound,
        "trust_bound_domain": "control parameters, symmetric around initial mean",
        "final_rescore_candidates": restarts,
        "final_cost": float(costs[order[0]]),
        "top_actions": actions[order[:top_count]].detach(),
        "top_costs": costs[order[:top_count]].detach(),
        "candidates": actions[order[:top_count]].detach(),
        "final_mean": result,
        "final_mean_rescored": True,
    }


def robust_rerank(evaluate, candidates, cfg, device="cpu", seed=0):
    """Nominal / perturbation-mean / mean+beta*std rankings of shared actions.

    candidates may be optimize() metadata (top eight + final mean), or [N,25,2].
    Five default Gaussian action perturbations are shared across candidates for
    fair comparison. Noise sigma is in standardized/normalized action units;
    nominal evaluations are separate and not included in perturbation moments.
    """
    if isinstance(candidates, Mapping):
        if "candidates" in candidates:
            candidates = candidates["candidates"]
        else:
            candidates = torch.cat([candidates["top_actions"][:8], candidates["final_mean"]], dim=0)
    actions = torch.as_tensor(candidates, device=device, dtype=torch.float32).detach()
    if actions.ndim != 3 or tuple(actions.shape[1:]) != (HORIZON, ACTION_DIM) or actions.shape[0] < 1:
        raise ValueError("candidates must be a nonempty [N,25,2] tensor")
    repeats = int(_get(cfg, "robust_samples", 5))
    sigma = float(_get(cfg, "robust_sigma", 0.05))
    beta = float(_get(cfg, "robust_beta", _get(cfg, "beta", 1.0)))
    batch_size = int(_get(cfg, "robust_batch_size", 32))
    if repeats < 2 or sigma < 0 or beta < 0 or batch_size < 1:
        raise ValueError("Invalid robust samples, sigma, beta, or batch size")
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    noise = torch.randn(repeats, HORIZON, ACTION_DIM, generator=generator).to(device) * sigma
    bounds = _get(cfg, "bounds", None)
    actions = _bound(actions, bounds)
    perturbed = _bound(actions[:, None] + noise[None], bounds).reshape(-1, HORIZON, ACTION_DIM)
    accounting = _Evaluation(evaluate, device)

    def score_batched(batch, phase):
        return torch.cat([accounting(batch[i:i + batch_size], phase) for i in range(0, batch.shape[0], batch_size)])

    with torch.no_grad():
        nominal = score_batched(actions, "robust_nominal")
        perturbed_costs = score_batched(perturbed, "robust_perturbations").reshape(actions.shape[0], repeats)
        means = perturbed_costs.mean(dim=1)
        stds = perturbed_costs.std(dim=1, unbiased=True)
        scores = means + beta * stds
        indices = {"original": int(nominal.argmin()), "mean": int(means.argmin()), "mean_std": int(scores.argmin())}
    metadata = {
        "indices": indices,
        "nominal_costs": nominal.detach(),
        "perturbed_costs": perturbed_costs.detach(),
        "perturbed_mean": means.detach(),
        "perturbed_std": stds.detach(),
        "mean_std_scores": scores.detach(),
        "robust_sigma": sigma,
        "robust_samples": repeats,
        "robust_beta": beta,
        "noise_units": "standardized normalized action coordinates",
        "common_random_numbers": True,
        "nominal_in_perturbation_statistics": False,
        "perturbation_std_unbiased": True,
        "candidate_count": actions.shape[0],
        "additional_evaluation_candidates": actions.shape[0] * (repeats + 1),
        "seed": int(seed),
    }
    metadata.update(accounting.metadata())
    return {**{key: actions[index:index + 1].clone() for key, index in indices.items()}, "metadata": metadata}
