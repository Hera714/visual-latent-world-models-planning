"""Stage C objectives and RGB-only PushT patch weights (no learned probe).

All planning tensors stay on their input device; no model, simulator or file is
loaded here. ``compute`` expects six latent frames, including the initial frame.
Scales are positive *MSE* scales, not standard deviations. Default configuration
is exactly the original last-frame visual MSE + proprio MSE.
"""
from __future__ import annotations

import math
from collections.abc import Mapping

import numpy as np
import torch
import torch.nn.functional as F


def _positive_scalar(value, like, name):
    result = torch.as_tensor(value, dtype=like.dtype, device=like.device)
    if result.numel() != 1 or not torch.isfinite(result).all() or result.item() <= 0:
        raise ValueError(f"{name} must be a finite positive scalar MSE scale")
    return result.detach()


def _coefficient(cfg, name, default):
    value = float(cfg.get(name, default))
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and nonnegative")
    return value


def _validate_latents(pred, goal):
    visual, proprio = pred["visual"], pred["proprio"]
    if visual.ndim != 4 or tuple(visual.shape[1:]) != (6, 196, 384):
        raise ValueError("pred.visual must have shape [B,6,196,384]")
    if proprio.ndim != 3 or proprio.shape[:2] != visual.shape[:2] or proprio.shape[2] < 1:
        raise ValueError("pred.proprio must have shape [B,6,D], D >= 1")
    for name, value in (("visual", visual), ("proprio", proprio)):
        target = goal[name]
        if not value.is_floating_point() or not target.is_floating_point():
            raise ValueError("latent tensors must be floating point")
        if value.device != visual.device or value.dtype != visual.dtype:
            raise ValueError("prediction modalities must share device and dtype")
        expected = (1, *value.shape[2:])
        if target.ndim != value.ndim or tuple(target.shape[1:]) != expected:
            raise ValueError(f"goal.{name} must have shape [B or 1,1,...]")
        if target.shape[0] not in (1, visual.shape[0]):
            raise ValueError("goal batch must be 1 or match prediction batch")
        if target.device != value.device or target.dtype != value.dtype:
            raise ValueError("goals and predictions must share device and dtype")
    return visual, proprio


def periodic_angle_difference(angle, target):
    """Signed shortest angular difference in radians, with period 2*pi."""
    delta = angle - target
    return torch.atan2(torch.sin(delta), torch.cos(delta))


def physical_cost(state, goal):
    """Cost for [...,5] states [agent_x,agent_y,block_x,block_y,angle].

    Agent position is intentionally excluded. Coordinates must use native 512px
    environment units; normalized image coordinates must be converted by caller.
    """
    if state.shape[-1] != 5 or goal.shape[-1] != 5:
        raise ValueError("physical states must end in five coordinates")
    position = (state[..., 2:4] - goal[..., 2:4]).square().sum(dim=-1) / 20.0**2
    angle = periodic_angle_difference(state[..., 4], goal[..., 4])
    return position + (angle / (math.pi / 9.0)).square()


def compute(pred, goal, actions, cfg=None, context=None):
    """Return ``(total[B], components: dict[str, Tensor[B]])``.

    cfg: visual_weight=1, proprio_weight=1, normalize=False,
    temporal='terminal', patch='global', smooth_weight=0, physical_weight=0,
    physical_only=False. ``actions`` are already standardized [B,25,2].

    context: visual_scale/proprio_scale are frozen training-derived scalar MSEs;
    patch_weights[mode] is a fixed nonnegative [196] tensor (renormalized mean 1).
    physical_decode(pred) must return differentiable [B,6,5] or terminal [B,5];
    physical_goal is [5], [1,5] or [B,5]. Physical cost always uses terminal state.
    physical_only=True returns the unweighted physical cost, excluding latent and
    smooth terms even when physical_weight defaults to zero.

    Intermediate discounted term excludes both initial and terminal frames:
    sum(gamma**t * cost[t+1], t=0..3) / sum(gamma**t), gamma=.8.
    Mean uses future frames 1..5. Progress uses all five transitions, including
    initial->first future, and penalizes increases of the *combined* latent cost.
    Component 'intermediate' is the unmultiplied discounted/progress penalty;
    'terminal' and 'latent_total' include modality weights and optional scales.
    Modality intermediate components in progress are signed contributions on
    increasing combined-cost transitions, so they still sum to the total penalty.
    """
    cfg, context = cfg or {}, context or {}
    visual, proprio = _validate_latents(pred, goal)
    batch = visual.shape[0]
    if not isinstance(actions, torch.Tensor) or actions.shape != (batch, 25, 2):
        raise ValueError("actions must be standardized [B,25,2] tensors")
    if actions.device != visual.device or actions.dtype != visual.dtype:
        raise ValueError("actions and latent tensors must share device and dtype")
    mode, patch = cfg.get("temporal", "terminal"), cfg.get("patch", "global")
    if mode not in ("terminal", "discounted", "mean", "progress"):
        raise ValueError(f"unknown temporal mode: {mode}")
    if patch not in ("global", "spatial", "foreground", "object"):
        raise ValueError(f"unknown patch mode: {patch}")
    vw = _coefficient(cfg, "visual_weight", 1)
    pw = _coefficient(cfg, "proprio_weight", 1)
    sw = _coefficient(cfg, "smooth_weight", 0)
    phw = _coefficient(cfg, "physical_weight", 0)
    visual_error = (visual - goal["visual"]).square()
    if patch != "global":
        if patch not in context.get("patch_weights", {}):
            raise ValueError(f"context.patch_weights[{patch!r}] is required")
        weights = torch.as_tensor(context["patch_weights"][patch], dtype=visual.dtype,
                                  device=visual.device).detach()
        if weights.shape != (196,) or not torch.isfinite(weights).all():
            raise ValueError("patch weights must be finite [196]")
        if (weights < 0).any() or weights.sum().item() <= 0:
            raise ValueError("patch weights must be nonnegative with positive mass")
        visual_error = visual_error * (weights / weights.mean())[None, None, :, None]
    # Reducing flattened non-batch/time dimensions preserves original MSE order.
    visual_steps_raw = visual_error.flatten(2).mean(dim=-1)
    proprio_steps_raw = (proprio - goal["proprio"]).square().flatten(2).mean(dim=-1)
    vs = ps = 1.0
    if cfg.get("normalize", False):
        for key in ("visual_scale", "proprio_scale"):
            if key not in context:
                raise ValueError(f"context.{key} is required when normalize=True")
        vs = _positive_scalar(context["visual_scale"], visual, "visual_scale")
        ps = _positive_scalar(context["proprio_scale"], visual, "proprio_scale")
    v, p = visual_steps_raw / vs, proprio_steps_raw / ps
    steps = vw * v + pw * p
    terminal = steps[:, -1]
    zero = terminal.new_zeros(batch)
    vi = pi = intermediate = zero
    if mode == "discounted":
        coeff = .8 ** torch.arange(4, device=visual.device, dtype=visual.dtype)
        coeff = coeff / coeff.sum()
        vi, pi = (v[:, 1:-1] * coeff).sum(-1), (p[:, 1:-1] * coeff).sum(-1)
        intermediate = vw * vi + pw * pi
        va, pa = v[:, -1] + .25 * vi, p[:, -1] + .25 * pi
    elif mode == "mean":
        vi, pi = v[:, 1:].mean(-1), p[:, 1:].mean(-1)
        intermediate = vw * vi + pw * pi
        va, pa = vi, pi
    elif mode == "progress":
        increases = (steps[:, 1:] - steps[:, :-1]) > 0
        vi = ((v[:, 1:] - v[:, :-1]) * increases).mean(-1)
        pi = ((p[:, 1:] - p[:, :-1]) * increases).mean(-1)
        intermediate = (steps[:, 1:] - steps[:, :-1]).relu().mean(-1)
        va, pa = v[:, -1] + .25 * vi, p[:, -1] + .25 * pi
    else:
        va, pa = v[:, -1], p[:, -1]
    if mode == "mean":
        latent_total = intermediate
    elif mode in ("discounted", "progress"):
        latent_total = terminal + .25 * intermediate
    else:
        latent_total = terminal
    smooth = (actions[:, 1:] - actions[:, :-1]).square().sum(dim=(1, 2)) / (24 * 2)
    physical = zero
    physical_only = bool(cfg.get("physical_only", False))
    if phw > 0 or physical_only:
        decoder = context.get("physical_decode")
        if not callable(decoder) or "physical_goal" not in context:
            raise ValueError("physical mode requires physical_decode and physical_goal")
        state = decoder(pred)
        if not isinstance(state, torch.Tensor) or state.shape not in ((batch, 6, 5), (batch, 5)):
            raise ValueError("physical_decode(pred) must return [B,6,5] or [B,5]")
        if state.device != visual.device or state.dtype != visual.dtype:
            raise ValueError("decoded state must share prediction device and dtype")
        if state.ndim == 3:
            state = state[:, -1]
        target = torch.as_tensor(context["physical_goal"], device=state.device,
                                 dtype=state.dtype).detach()
        if target.shape not in ((5,), (1, 5), (batch, 5)):
            raise ValueError("physical_goal must have shape [5], [1,5] or [B,5]")
        physical = physical_cost(state, target)
    physical_weighted = physical if physical_only else phw * physical
    smooth_weighted = zero if physical_only else sw * smooth
    total = physical if physical_only else latent_total + smooth_weighted + physical_weighted
    components = {
        "visual": va, "proprio": pa,
        "visual_terminal": v[:, -1], "proprio_terminal": p[:, -1],
        "raw_visual_terminal": visual_steps_raw[:, -1],
        "raw_proprio_terminal": proprio_steps_raw[:, -1],
        "visual_intermediate": vi, "proprio_intermediate": pi,
        "terminal": terminal, "intermediate": intermediate,
        "latent_total": latent_total, "smooth": smooth,
        "smooth_weighted": smooth_weighted, "physical": physical,
        "physical_weighted": physical_weighted, "total": total,
    }
    return total, components


def estimate_training_scales(training_mse: Mapping, minimum=1e-8):
    """Suggest context scales from TRAIN-only per-frame global MSE samples.

    Caller supplies nonempty visual/proprio arrays of MSEs from frozen-model
    matched prediction/target pairs on training episodes. Returns arithmetic mean
    MSE (floor ``minimum``), counts and flooring flags, without accessing data.
    Never use validation/test/task errors or per-candidate estimates as scales.
    """
    if not math.isfinite(minimum) or minimum <= 0:
        raise ValueError("minimum must be positive and finite")
    result = {}
    for name in ("visual", "proprio"):
        values = torch.as_tensor(training_mse[name], dtype=torch.float64).detach()
        if values.numel() == 0 or not torch.isfinite(values).all() or (values < 0).any():
            raise ValueError(f"training {name} MSEs must be nonempty, finite and nonnegative")
        mean = values.mean().item()
        result[f"{name}_scale"] = max(mean, minimum)
        result[f"{name}_count"] = values.numel()
        result[f"{name}_floored"] = mean < minimum
    return result


def _rgb_array(image):
    """Accept raw RGB HWC or CHW uint8/[0,1] float, never normalized latents."""
    if isinstance(image, torch.Tensor):
        image = image.detach().cpu().numpy()
    image = np.asarray(image)
    if image.ndim != 3:
        raise ValueError("image must be RGB HWC or CHW")
    if image.shape[-1] != 3 and image.shape[0] == 3:
        image = np.moveaxis(image, 0, -1)
    if image.shape[-1] != 3 or min(image.shape[:2]) < 14:
        raise ValueError("RGB image height and width must both be >= 14")
    if not np.isfinite(image).all() or image.min() < 0 or image.max() > 255:
        raise ValueError("image must contain finite raw RGB values in [0,255]")
    is_float = np.issubdtype(image.dtype, np.floating)
    image = image.astype(np.float32)
    if is_float and image.max() <= 1:
        image = image * 255
    return image


def _area_pool(mask, grid=14):
    """Exact area average into tokens, including non-divisible/non-square RGB."""
    h, w = mask.shape
    def overlaps(size):
        edges = np.linspace(0, size, grid + 1)
        starts = np.arange(size)
        matrix = np.maximum(0, np.minimum(edges[1:, None], starts + 1)
                            - np.maximum(edges[:-1, None], starts))
        return matrix / (size / grid)
    return overlaps(h) @ mask.astype(np.float64) @ overlaps(w).T


def rgb_mask_weights(image, *, spatial_sigma=.20, return_stats=False):
    """Return ``(weights, block_mask)`` or ``(weights, block_mask, stats)``.

    weights is dict global/spatial/foreground/object -> float32 torch [196],
    row-major 14x14 with mean=1. block_mask is bool HxW; stats includes source
    colors, counts, green overlap, normalized center and patch occupancy.
    Pass the fixed *goal RGB image* to center spatial Gaussian on target Block.
    Background raw weight .1 is retained before mean-one normalization.

    Renderer: LightSlateGray=(119,136,153), fill=1.2x; LightGreen=(144,238,144),
    RoyalBlue=(65,105,225), fill=1.2x; white background and LightGray walls.
    Gray/slate palette matching excludes green target, blue agent and walls.
    No probe or physical-state labels are used. Empty masks raise ValueError;
    heavily occluded/nonstandard-colored objects require separate validation.
    """
    rgb = _rgb_array(image)
    if not math.isfinite(spatial_sigma) or spatial_sigma <= 0:
        raise ValueError("spatial_sigma must be finite and positive")
    def palette_mask(base, tolerance):
        palette = np.stack([base, np.minimum(1.2 * base, 255)])
        distance = np.max(np.abs(rgb[..., None, :] - palette), axis=-1)
        return distance.min(axis=-1) <= tolerance
    r, g, b = np.moveaxis(rgb, -1, 0)
    green = (g - r > 35) & (g - b > 35)
    block = palette_mask(np.array([119, 136, 153]), 22)
    block &= (~green) & (b - r >= 12) & (b - r <= 65)
    agent = palette_mask(np.array([65, 105, 225]), 28) & (b - r > 80) & ~green
    if not block.any():
        raise ValueError("No reliable LightSlateGray Block pixels; inspect raw RGB/render colors")
    foreground = block | agent
    yy, xx = np.nonzero(block)
    h, w = block.shape
    center = np.array([(xx.mean() + .5) / w, (yy.mean() + .5) / h])
    # Gaussian is fixed once from goal image, never re-centered on each candidate.
    gy, gx = np.meshgrid((np.arange(14) + .5) / 14,
                         (np.arange(14) + .5) / 14, indexing="ij")
    gaussian = np.exp(-((gx - center[0])**2 + (gy - center[1])**2)
                      / (2 * spatial_sigma**2))
    occupancy = {"object": _area_pool(block), "foreground": _area_pool(foreground)}
    raw = {"global": np.ones((14, 14)), "spatial": .1 + .9 * gaussian,
           **{key: .1 + .9 * value for key, value in occupancy.items()}}
    weights = {key: torch.from_numpy((value / value.mean()).astype(np.float32).ravel())
               for key, value in raw.items()}
    stats = {
        "renderer_rgb": {"block": [119, 136, 153], "goal": [144, 238, 144],
                         "agent": [65, 105, 225], "fill_multiplier": 1.2},
        "height": h, "width": w, "block_pixels": int(block.sum()),
        "agent_pixels": int(agent.sum()), "green_pixels": int(green.sum()),
        "block_fraction": float(block.mean()),
        "block_green_overlap": int((block & green).sum()),
        "block_center_xy_normalized": center.tolist(),
        "object_nonempty_patches": int((occupancy["object"] > 0).sum()),
        "object_max_patch_occupancy": float(occupancy["object"].max()),
        "background_raw_weight": .1, "spatial_sigma_normalized": spatial_sigma,
        "warnings": (["block occupies <0.1% of RGB; check occlusion or color"]
                     if block.mean() < .001 else []),
        "weight_stats": {key: {"mean": float(value.mean()), "min": float(value.min()),
                               "max": float(value.max())} for key, value in weights.items()},
    }
    return (weights, block, stats) if return_stats else (weights, block)


def visualize_rgb_weights(image, weights, block_mask=None, *, alpha=.45):
    """Return dict of RGB uint8 overlays, no plotting dependency or file writes.

    Weight maps use nearest-neighbor expansion of row-major tokens. Optional
    block_mask overlay highlights only actually segmented pixels in magenta.
    """
    rgb = _rgb_array(image)
    if not 0 <= alpha <= 1:
        raise ValueError("alpha must lie in [0,1]")
    h, w = rgb.shape[:2]
    result = {}
    for mode, values in weights.items():
        values = torch.as_tensor(values).detach().cpu().float()
        if values.shape != (196,) or not torch.isfinite(values).all():
            raise ValueError("visualization weights must be finite [196]")
        heat = F.interpolate(values.reshape(1, 1, 14, 14), size=(h, w), mode="nearest")[0, 0].numpy()
        heat = (heat - heat.min()) / max(float(heat.max() - heat.min()), 1e-8)
        color = np.stack([255 * heat, 80 * heat, 255 * (1 - heat)], axis=-1)
        result[mode] = np.rint((1 - alpha) * rgb + alpha * color).clip(0, 255).astype(np.uint8)
    if block_mask is not None:
        mask = np.asarray(block_mask, dtype=bool)
        if mask.shape != (h, w):
            raise ValueError("block_mask must match RGB height and width")
        overlay = rgb.copy()
        overlay[mask] = (1 - alpha) * overlay[mask] + alpha * np.array([255, 0, 255])
        result["block_mask"] = np.rint(overlay).astype(np.uint8)
    return result
