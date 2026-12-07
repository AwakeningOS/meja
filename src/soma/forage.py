"""Train a Hugging Face host with split-experience propose/verify and layer-trusted rank-K waves."""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

from filter import KnobFilter, rms
from metabolism import batch_for, compute_batch_situation, forward, hidden_forward, judge, paired_forward, score_hidden
from mukade_fusion import UNIFIED_VARIANT, VARIANTS, LayerInputCapture, MukadeControllerBridge
from runtime import atomic, device_context, emit, evaluate, load_model, tokenizer_at
from stream import Stream, digest
from wave import Weights

ROOT = Path(__file__).resolve().parent
MILESTONE = 10_000_000
CHECKPOINT_SCHEMA = 11
HYBRID_CHECKPOINT_SCHEMA = 12


def preserve_context(coefficients, differences):
    """Remove predicted context damage in proportion to the precision of its slope."""
    slope = differences.mean(dim=1)
    slope_variance = differences.var(dim=1, correction=1).sum() / differences.shape[1]
    damage = (coefficients @ slope).clamp_max(0.0)
    energy = slope.square().sum() + slope_variance
    return coefficients - damage * slope / energy.clamp_min(torch.finfo(slope.dtype).tiny)


def _corr_from_gram(gram_mats: torch.Tensor, damping: float = 0.05) -> torch.Tensor:
    """Convert (..., W, W) PSD Fisher Gram matrix/matrices into strictly SPD damped correlation matrices."""
    f_sym = 0.5 * (gram_mats.double() + gram_mats.double().transpose(-1, -2))
    f_diag = f_sym.diagonal(dim1=-2, dim2=-1)
    inv_std = torch.where(f_diag > 1e-16, f_diag.clamp_min(1e-16).rsqrt(), torch.zeros_like(f_diag))
    corr = (f_sym * inv_std.unsqueeze(-1) * inv_std.unsqueeze(-2)).clamp(-1.0, 1.0)
    corr_reg = (1.0 - damping) * corr
    corr_reg.diagonal(dim1=-2, dim2=-1).fill_(1.0)
    return corr_reg


def _solve_coupled_nnqp(
    u_diag: torch.Tensor, d_curv: torch.Tensor, corr_reg: torch.Tensor, limit: float
) -> torch.Tensor:
    """Exact active-set KKT solver for oriented non-negative Gauss-Newton trust allocation.

    Each wave is oriented along its standalone SNR-shrunk target u_diag (with inactive u_diag == 0
    locked to zero), preventing collinear noise-difference lever-arm blowups while preserving exact
    identity with diagonal SOMA when corr_reg == I_W and splitting shared credit on correlated waves.
    """
    w_dim, k_dim = u_diag.shape
    u_t = u_diag.double().T.contiguous()
    sd = d_curv.double().T.clamp_min(1e-12).sqrt()
    sign = torch.where(u_t < 0.0, -torch.ones_like(u_t), torch.ones_like(u_t))
    b_vec = u_t.abs() * sd
    r_hat = corr_reg.double() * sign.unsqueeze(-1) * sign.unsqueeze(-2)
    r_hat.diagonal(dim1=-2, dim2=-1).fill_(1.0)

    best_a = torch.zeros_like(b_vec)
    best_obj = torch.zeros(k_dim, device=u_diag.device, dtype=torch.float64)
    for mask in range(1, 1 << w_dim):
        idx = [p for p in range(w_dim) if (mask >> p) & 1]
        b_sub = b_vec[:, idx]
        active_ok = (b_sub > 0.0).all(dim=-1)
        if not active_ok.any():
            continue
        r_sub = r_hat[:, idx][:, :, idx]
        a_sub = torch.linalg.solve(r_sub, b_sub)
        feasible = active_ok & (a_sub >= -1e-12).all(dim=-1)
        if not feasible.any():
            continue
        a_sub = a_sub.clamp_min(0.0)
        ra_sub = torch.bmm(r_sub, a_sub.unsqueeze(-1)).squeeze(-1)
        obj = 0.5 * (a_sub * ra_sub).sum(dim=-1) - (b_sub * a_sub).sum(dim=-1)
        improve = feasible & (obj < best_obj)
        if improve.any():
            cand_a = torch.zeros_like(b_vec)
            cand_a[:, idx] = a_sub
            best_a = torch.where(improve.unsqueeze(-1), cand_a, best_a)
            best_obj = torch.where(improve, obj, best_obj)

    c_coupled = (sign * (best_a / sd)).T.clamp(-limit, limit)
    return c_coupled.to(u_diag.dtype)


def merge(
    metrics, weight, limit, *, nonneg_last_wave: bool = False, fisher_gram: torch.Tensor | None = None,
    wave3_majority_floor: float = 0.0,
):
    gains = metrics[:, :, 0]
    delta = (gains[:, 0] - gains[:, 1]) / 2
    g = delta.mean(1)
    _W, B = delta.shape
    curv = (-gains.sum(1)).clamp_min(0.0)
    kl_ex = metrics[:, :, 3].mean(1)
    var_floor = delta.std(1, correction=1, keepdim=True)
    pos_curv = torch.maximum(torch.maximum(curv, 2 * weight * kl_ex), var_floor).clamp_min(1e-8)

    if fisher_gram is not None:
        f_all = fisher_gram.double()
        corr_full = _corr_from_gram(f_all.mean(dim=0))
        f_loo = (f_all.sum(dim=0, keepdim=True) - f_all) / (B - 1)
        corr_loo = _corr_from_gram(f_loo)
    else:
        corr_full = None
        corr_loo = None

    sum_d = delta.sum(1, keepdim=True)
    sum_d2 = delta.square().sum(1, keepdim=True)
    loo_g = (sum_d - delta) / (B - 1)
    loo_s2 = (sum_d2 - delta.square() - (B - 1) * loo_g.square()).clamp_min(0.0) / ((B - 1) * (B - 2))
    loo_std = ((B - 1) * loo_s2).sqrt()
    base_curv = torch.maximum(curv, 2 * weight * kl_ex)
    loo_base_curv = (base_curv.sum(1, keepdim=True) - base_curv) / (B - 1)
    loo_res = torch.maximum(loo_base_curv, loo_std).clamp_min(1e-8)
    if nonneg_last_wave:
        loo_g = loo_g.clone()
        loo_g[-1] = loo_g[-1].clamp_min(0.0)
    loo_rel = loo_g.square() / (loo_g.square() + loo_s2).clamp_min(torch.finfo(g.dtype).tiny)
    u_loo_diag = loo_rel * limit * torch.tanh(loo_g / (limit * loo_res))
    if corr_loo is None:
        c_loo = u_loo_diag
    else:
        c_loo = _solve_coupled_nnqp(u_loo_diag, loo_res, corr_loo, limit)
        if nonneg_last_wave:
            c_loo = c_loo.clone()
            c_loo[-1] = c_loo[-1].clamp_min(0.0)

    lin_b = (c_loo * delta).sum(0)
    if corr_full is None:
        quad_b = (c_loo.square() * pos_curv).sum(0)
    else:
        sc_b = c_loo.double() * pos_curv.double().sqrt()
        quad_b = (sc_b * (corr_full @ sc_b)).sum(dim=0).clamp_min(0.0).to(g.dtype)
    mu_lin = lin_b.mean()
    se2_lin = lin_b.var(correction=1) / B
    wiener_eta = (1.0 - se2_lin / mu_lin.square().clamp_min(torch.finfo(g.dtype).tiny)).clamp_min(0.0)
    eta_opt = (
        torch.where(mu_lin > 0, wiener_eta * (mu_lin / quad_b.mean().clamp_min(1e-12)), torch.zeros_like(mu_lin))
        .clamp(0.0, 1.0)
    )

    se2 = delta.var(1, correction=1) / B
    if nonneg_last_wave:
        g_eff = g.clone()
        g_eff[-1] = g_eff[-1].clamp_min(0.0)
    else:
        g_eff = g
    rel = g_eff.square() / (g_eff.square() + se2).clamp_min(torch.finfo(g.dtype).tiny)
    u_full_diag = rel * limit * torch.tanh(g_eff / (limit * pos_curv.mean(1)))
    if corr_full is None:
        raw_c = u_full_diag
    else:
        raw_c = _solve_coupled_nnqp(
            u_full_diag.unsqueeze(1), pos_curv.mean(1, keepdim=True), corr_full.unsqueeze(0), limit
        ).squeeze(1)
    if nonneg_last_wave:
        raw_c = raw_c.clone()
        raw_c[-1] = raw_c[-1].clamp_min(0.0)
    context = metrics[:, :, 2]
    if nonneg_last_wave and wave3_majority_floor > 0.0:
        w3_pos_count = (delta[-1] > 0.0).sum()
        w3_majority = (g_eff[-1] > 0.0) & (w3_pos_count * 2 > B)
        w3_step_ratio = (g_eff[-1] / (limit * pos_curv[-1].mean()).clamp_min(1e-12)).clamp(0.0, 1.0)
        eta_w3_floor = torch.where(
            w3_majority & (loo_g[-1].mean() > 0.0),
            (wave3_majority_floor * rel[-1] * w3_step_ratio.clamp_min(0.25)).clamp(0.0, 1.0),
            torch.zeros_like(eta_opt),
        )
        eta_w3 = torch.maximum(eta_opt, eta_w3_floor)
        scaled_c = torch.cat((eta_opt * raw_c[:-1], eta_w3 * raw_c[-1:]), dim=0)
    else:
        scaled_c = eta_opt * raw_c
    final_c = preserve_context(scaled_c, (context[:, 0] - context[:, 1]) / 2)
    if nonneg_last_wave:
        final_c = final_c.clone()
        final_c[-1] = final_c[-1].clamp_min(0.0)
    # Radius feedback uses SNR-weighted batch-mean signal bounded below by the host dtype quantization floor.
    odd = (g_eff.square() * rel).mean().sqrt()
    even = (-gains.sum(1).mean(1)).clamp_min(0.0).mean()
    scale = odd + even
    balance = (odd - even) / scale.clamp_min(torch.finfo(g.dtype).tiny)
    curv_fit = torch.where(scale > 0, balance, 1.0)
    return final_c / (final_c.abs().sum() / limit).clamp_min(1.0), eta_opt, wiener_eta, curv_fit


def adapt_probe_base(current, eta_opt, snr, curv_fit, floor):
    """Follow the stencil balance down to the host dtype's hardware quantization resolution floor."""
    confidence = (1.0 + snr + eta_opt) / 3.0
    return (current * torch.exp(confidence * curv_fit / 8.0)).clamp_min(floor)


def resolve_cooldown(cfg):
    start, fraction = cfg.get("cooldown_start_step"), cfg.get("cooldown_start_frac")
    if start is None and fraction is None:
        return None
    if start is not None and fraction is not None:
        raise ValueError("Use one cooldown start setting")
    target = cfg.get("target_steps")
    if type(target) is not int or target < 1:
        raise ValueError("Cooldown requires a positive integer target_steps")
    if fraction is not None:
        if not 0 <= fraction < 1:
            raise ValueError("cooldown_start_frac must be in [0, 1)")
        start = math.floor(target * fraction)
    ratio = cfg.get("cooldown_min_ratio", 0.25)
    if type(start) is not int or not 0 <= start < target or not 0 < ratio <= 1:
        raise ValueError("Cooldown requires 0 <= start < target and 0 < min_ratio <= 1")
    return dict(start=start, target=target, min_ratio=ratio)


class Soma:
    def __init__(self, model, cfg, pad, *, master_mmap_dir=None):
        self.model = model.eval().requires_grad_(False)
        self.cfg = cfg
        self.pad = pad
        self.device = next(model.parameters()).device
        self.variant = cfg.get("variant", "baseline_fjpt")
        self.coev_arch = cfg.get("coev_arch", "v2")
        self.step_situation_hook = None
        if self.variant not in VARIANTS:
            raise ValueError(f"Unknown Centipede-SOMA variant: {self.variant}")
        if cfg["waves"] != 4:
            raise ValueError("SOMA-v5 uses four wave slots per step")
        if min(cfg["waves"], cfg["wave_batch"], cfg["lm_chunk"], cfg["filter_dim"], cfg["fb_dim"]) < 1:
            raise ValueError("Waves, chunk sizes, and feedback dimensions must be positive")
        if cfg["batch"] < 3:
            raise ValueError("Leave-one-out wave fitting requires at least three verification examples")
        self.cooldown = resolve_cooldown(cfg)
        if not math.isfinite(cfg["max_step_multiple"]) or cfg["max_step_multiple"] <= 0:
            raise ValueError("max_step_multiple must be finite and positive")
        rng = torch.Generator(device=self.device).manual_seed(cfg["seed"])
        self.weights = Weights(
            model, fb_dim=cfg["fb_dim"], seed=cfg["seed"],
            master_mmap_dir=master_mmap_dir, variant=self.variant,
            coev_arch=self.coev_arch if self.variant == UNIFIED_VARIANT else "v2",
        )
        self.knob_filter = KnobFilter(self.weights.lines, cfg["filter_dim"], self.device, rng)
        self.layer_cap = (
            LayerInputCapture(unified=(self.variant == UNIFIED_VARIANT))
            if self.variant != "baseline_fjpt"
            else None
        )
        self.mukade: MukadeControllerBridge | None = None
        if self.variant in ("proto_b_mukade_gate", "proto_c_day_night"):
            theta_file = Path(cfg.get("mukade_theta_path") or (ROOT.parents[1] / "assets" / "dwc_v2_1_theta757.pt"))
            assert self.weights.topology is not None
            self.mukade = MukadeControllerBridge(theta_file, self.weights.matrices, self.weights.topology, self.device)
        host_dtype = next(p.dtype for p in model.parameters() if p.is_floating_point())
        self.probe_floor = torch.finfo(host_dtype).eps / 8.0
        self.probe_base = max(cfg["amplitude"], self.probe_floor)
        self.action_scale = 1.0
        self.step = self.words = self.tokens = 0

    def set_action_scale(self, scale: float):
        if not math.isfinite(scale) or scale <= 0.0:
            raise ValueError("action_scale must be finite and positive")
        self.action_scale = float(scale)

    def set_ganglion_control(self, gear: torch.Tensor, skip_mix: torch.Tensor):
        if self.variant != UNIFIED_VARIANT:
            raise ValueError("set_ganglion_control requires variant='proto_d_coev_unified'")
        self.weights.gear.copy_(gear)
        self.weights.skip_mix.copy_(skip_mix)

    def set_dual_ganglion_control(self, gear_exp: torch.Tensor, gear_desc: torch.Tensor, skip_mix: torch.Tensor):
        self.set_ganglion_control(gear_exp, skip_mix)
        self.weights.gear_desc.copy_(gear_desc)

    def set_tri_ganglion_control(self, gear_exp, gear_cot, gear_snap, skip_mix):
        self.set_ganglion_control(gear_exp, skip_mix)
        self.weights.gear_cot.copy_(gear_cot)
        self.weights.gear_snap.copy_(gear_snap)

    def step_limit(self, step):
        limit = self.cfg["max_step_multiple"]
        if self.cooldown is None or step <= self.cooldown["start"]:
            return limit
        start, target, minimum = (self.cooldown[key] for key in ("start", "target", "min_ratio"))
        progress = (min(step, target) - start) / (target - start)
        return limit * (minimum + 0.5 * (1.0 - minimum) * (1.0 + math.cos(math.pi * progress)))

    def _run_day_tournament(self, propose_examples, prop_nll, alpha):
        n_hard = min(4, len(propose_examples))
        hard_order = prop_nll.argsort(descending=True, stable=True)[:n_hard].tolist()
        hard_examples = [propose_examples[idx] for idx in hard_order]
        day_batch = batch_for(hard_examples, self.pad, self.device, self.cfg["lm_chunk"])

        def evaluate_poses(pose_lists):
            n_groups = 1 + len(pose_lists)
            with self.weights.day_trial(pose_lists, alpha, day_batch.ids.numel()):
                hidden = hidden_forward(
                    self.model, day_batch.ids.repeat(n_groups, 1), day_batch.valid.repeat(n_groups, 1)
                )
            hidden = hidden.unflatten(0, (n_groups, day_batch.size))
            day_clean = score_hidden(self.model, day_batch, hidden[0], keep_reference=True)
            fits = []
            for p_idx in range(len(pose_lists)):
                cand_score = score_hidden(self.model, day_batch, hidden[p_idx + 1], reference=day_clean.reference)
                fit = judge(day_clean, cand_score, self.cfg["context"], self.cfg["action"])[0].mean()
                fits.append(fit)
            fits_t = torch.stack(fits)
            if not torch.isfinite(fits_t).all():
                return 0, 0.0
            best_p = 0
            best_val = fits_t[0]
            baseline_floor = max(0.0, float(fits_t[0].item()))
            for p_idx in range(1, len(pose_lists)):
                # Only switch to an exploratory pose if it beats BOTH clean (0.0) and deterministic Pose 0
                if float(fits_t[p_idx].item()) > baseline_floor and bool((fits_t[p_idx] > best_val).item()):
                    best_p = p_idx
                    best_val = fits_t[p_idx]
            day_gain = max(0.0, float(best_val.item()) - baseline_floor) if best_p > 0 else 0.0
            return best_p, day_gain

        return evaluate_poses

    @torch.inference_mode()
    def update(self, propose_examples, verify_examples):
        cfg = self.cfg
        w = self.weights
        kf = self.knob_filter
        if len(propose_examples) < 2 or len(verify_examples) < 3:
            raise ValueError("Propose/verify split requires >=2 propose and >=3 verify examples")
        rng = torch.Generator(device=self.device).manual_seed(cfg["seed"] + self.step + 1)
        noises = torch.randn((cfg["waves"], w.lines), device=self.device, generator=rng)

        # Phase 1: Propose waves strictly from propose_examples.
        prop_batch = batch_for(propose_examples, self.pad, self.device, cfg["lm_chunk"])
        if self.variant == "baseline_fjpt":
            prop_orig = forward(self.model, prop_batch, weights=w, keep_reference=False, capture_error=True)
        else:
            assert self.layer_cap is not None and w.topology is not None
            with self.layer_cap.record(self.model, w.topology, prop_batch):
                prop_orig = forward(self.model, prop_batch, weights=w, keep_reference=False, capture_error=True)
            if self.coev_arch in ("v32", "v33"):
                situation = compute_batch_situation(prop_batch, prop_orig)
                if self.step_situation_hook is not None:
                    self.step_situation_hook(situation)
            self.layer_cap.logit_entropy = prop_orig.logit_entropy
            self.layer_cap.logit_gap = prop_orig.logit_gap

        nll_scale = prop_orig.nll[:, 1].clamp_min(0.5)[prop_batch.response_row, None]
        rel_errors = prop_orig.token_top_error / nll_scale
        z_rel = rel_errors @ w.q_top

        plan, z_hat, batch_stats = kf.plan(w.samples, w.difficulty, cfg["waves"], rng)
        alpha = self.probe_base
        if self.variant == "baseline_fjpt":
            fb_blend = w.blend.mean()
            waves = w.factors(plan, noises, z_rel, prop_batch, rng)
        elif self.variant == UNIFIED_VARIANT:
            assert w.topology is not None and self.layer_cap is not None
            anc_idx = list(w.topology.anchor_indices)
            fb_blend = w.blend[anc_idx].mean()
            try:
                waves = w.unified_factors(
                    plan, noises, rel_errors, prop_batch, rng, self.layer_cap, step=self.step + 1
                )
            finally:
                self.layer_cap.clear()
        else:
            assert w.topology is not None
            anc_idx = list(w.topology.anchor_indices)
            fb_blend = w.blend[anc_idx].mean()
            day_runner = (
                self._run_day_tournament(propose_examples, prop_orig.nll[:, 1], alpha)
                if (self.variant == "proto_c_day_night" and w.fb_steps > 0)
                else None
            )
            try:
                waves = w.hybrid_factors(
                    plan, noises, z_rel, prop_batch, rng, self.layer_cap,
                    step=self.step + 1, mukade=self.mukade, day_runner=day_runner,
                )
            finally:
                if self.layer_cap is not None:
                    self.layer_cap.clear()

        shared_inputs = len(w.token_inputs)
        input_bytes = sum(x.numel() * x.element_size() for x in w.token_inputs)
        prop_captures = sum(map(len, w.input_refs))
        w.token_inputs.clear()

        # Phase 2: Judge and calibrate strictly on disjoint verify_examples.
        ver_batch = batch_for(verify_examples, self.pad, self.device, cfg["lm_chunk"])
        ver_orig = forward(self.model, ver_batch, weights=w, keep_reference=True, capture_error=True)
        ver_projections = w.probe_projections(waves)
        ver_unit_err = F.normalize(ver_orig.token_top_error, dim=1)
        w.token_inputs.clear()

        if self.variant == UNIFIED_VARIANT and bool(cfg.get("use_fisher_gram", False)):
            candidates, observed, fisher_gram = paired_forward(
                self.model, ver_batch, w, waves, alpha, ver_orig.reference, cfg["wave_batch"],
                return_fisher_gram=True,
            )
        else:
            candidates, observed = paired_forward(
                self.model, ver_batch, w, waves, alpha, ver_orig.reference, cfg["wave_batch"]
            )
            fisher_gram = None
        eff_action = cfg["action"] * self.action_scale
        metrics = torch.stack([judge(ver_orig, c, cfg["context"], eff_action)
                               for c in candidates]).view(waves.count, 2, 4, ver_batch.size)
        step_limit = self.step_limit(self.step + 1)
        co, eta_opt, snr, curv_fit = merge(
            metrics, eff_action, step_limit,
            nonneg_last_wave=(self.variant == UNIFIED_VARIANT),
            fisher_gram=fisher_gram,
            wave3_majority_floor=float(cfg.get("wave3_majority_floor", 0.35 if self.coev_arch in ("v31", "v32", "v33") else 0.0)),
        )
        amplitudes = alpha * co
        move = amplitudes.abs().sum()
        radius = adapt_probe_base(alpha, eta_opt, snr, curv_fit, self.probe_floor)
        valid = (torch.isfinite(metrics).all() & torch.isfinite(observed).all()
                 & torch.isfinite(ver_projections).all() & torch.isfinite(ver_unit_err).all()
                 & torch.isfinite(co).all() & torch.isfinite(radius))
        if fisher_gram is not None:
            valid = valid & torch.isfinite(fisher_gram).all()
        decision = torch.cat((torch.stack((valid.to(co.dtype), radius)), co)).tolist()
        if not decision[0]:
            raise ValueError("Non-finite SOMA trial, coefficient, or radius")
        vec_align = w.calibrate_feedback(waves, ver_projections, observed, ver_unit_err, move)
        self.probe_base = decision[1]
        coefficients = decision[2:]
        kl = metrics[:, :, 3].mean((1, 2))
        kf.observe(plan, waves, co, kl, alpha, z_hat, batch_stats)
        if self.variant == UNIFIED_VARIANT:
            ref_kl = kl[:3].mean().clamp_min(5e-4)
            w3_kl = kl[3].clamp_min(1e-6)
            w.desc_amp_scale.copy_(
                (w.desc_amp_scale * (ref_kl / w3_kl).sqrt().clamp(0.5, 1.5).pow(0.25)).clamp(0.02, 1.0)
            )
        if self.mukade is not None and waves.chosen_pose is not None:
            self.mukade.update_credit(waves, co, waves.chosen_pose, day_gain=waves.day_gain)
        if any(coefficients):
            w.install(waves, amplitudes)

        all_examples = list(propose_examples) + list(verify_examples)
        self.step += 1
        self.words += sum(x["words"] for x in all_examples)
        self.tokens += sum(len(x["ids"]) - 1 for x in all_examples)
        memberships = [[i for i, inside in enumerate(row) if inside] for row in plan.peers.tolist()]
        active_blends = w.blend if self.variant == "baseline_fjpt" else w.blend[list(w.topology.anchor_indices)]
        scalars = torch.stack((eta_opt, snr, curv_fit, vec_align, fb_blend, active_blends.mean(),
                               active_blends.std(correction=0), active_blends.max(), move, waves.high_count(),
                               waves.inner_high_count(), w.pipe_rank, (w.valve > 1e-4).sum().to(co.dtype))).tolist()
        out_rec = dict(
            variant=self.variant,
            step=self.step,
            words=self.words,
            tokens=self.tokens,
            alpha=alpha,
            action_eff=eff_action,
            step_limit=step_limit,
            probe_base=alpha,
            next_probe_base=self.probe_base,
            eta_opt=scalars[0],
            snr=scalars[1],
            curv_fit=scalars[2],
            fb_align=scalars[3],
            vec_align=scalars[3],
            fb_blend=scalars[4],
            next_fb_blend=scalars[5],
            fb_blend_std=scalars[6],
            fb_blend_max=scalars[7],
            move=scalars[8],
            inner_rank_co=coefficients[2] if waves.active_extra_high else 0.0,
            high_rank_co=coefficients[-1],
            high_rank_matrices=int(scalars[9]),
            inner_high_matrices=int(scalars[10]),
            high_rank_installed=bool((scalars[9] and coefficients[-1]) or (scalars[10] and coefficients[2])),
            pipe_rank=scalars[11],
            open_channels=int(scalars[12]),
            day_winner=int(waves.day_winner),
            day_gain=float(waves.day_gain),
            propose_tokens=len(z_rel),
            verify_tokens=observed.shape[1],
            input_captures=prop_captures,
            shared_inputs=shared_inputs,
            token_input_bytes=input_bytes,
            kl=kl.tolist(),
            coefficients=coefficients,
            bundles=memberships,
            trial_means=metrics.mean(-1).tolist(),
        )
        if self.variant == UNIFIED_VARIANT:
            out_rec["desc_amp_scale"] = float(w.desc_amp_scale.item())
            if fisher_gram is not None:
                corr_reg = _corr_from_gram(fisher_gram.double().mean(dim=0))
                out_rec["wave_offdiag_max"] = float(
                    (corr_reg - torch.eye(corr_reg.shape[0], device=corr_reg.device, dtype=corr_reg.dtype))
                    .abs()
                    .max()
                    .item()
                )
        return out_rec

    def state(self, sig):
        state = self.model.state_dict()
        state.update({m.name: m.native(m.master) for m in self.weights.matrices})
        alg, keys, pos, cached, gauss = np.random.get_state()
        schema = CHECKPOINT_SCHEMA if self.variant == "baseline_fjpt" else HYBRID_CHECKPOINT_SCHEMA
        payload = dict(
            schema=schema,
            variant=self.variant,
            signature=sig,
            cooldown=self.cooldown,
            model=state,
            scales={m.name: m.scale for m in self.weights.matrices},
            fb=self.weights.feedback,
            fb_confidence=self.weights.confidence,
            chan_conf=self.weights.chan_conf,
            q_top=self.weights.q_top,
            fb_steps=self.weights.fb_steps,
            feedback_batches=self.weights.feedback_batches,
            knob_filter=self.knob_filter.state_dict(),
            probe_base=self.probe_base,
            step=self.step,
            words=self.words,
            tokens=self.tokens,
            next_stream_step=self.step + 1,
            python=random.getstate(),
            numpy=(alg, keys.tolist(), pos, cached, gauss),
            torch=torch.get_rng_state(),
            cuda=torch.cuda.get_rng_state(self.device) if self.device.type == "cuda" else None,
        )
        if self.mukade is not None:
            payload["mukade"] = self.mukade.state_dict()
        if self.variant == UNIFIED_VARIANT:
            payload["unified_gear"] = self.weights.gear.clone()
            if self.coev_arch == "v31":
                payload["unified_gear_desc"] = self.weights.gear_desc.clone()
            elif self.coev_arch in ("v32", "v33"):
                payload["unified_gear_cot"] = self.weights.gear_cot.clone()
                payload["unified_gear_snap"] = self.weights.gear_snap.clone()
            payload["unified_skip_mix"] = self.weights.skip_mix.clone()
            payload["unified_action_scale"] = self.action_scale
            payload["unified_desc_amp_scale"] = float(self.weights.desc_amp_scale.item())
        return payload

    def restore(self, state, signature):
        expected_schema = CHECKPOINT_SCHEMA if self.variant == "baseline_fjpt" else HYBRID_CHECKPOINT_SCHEMA
        if state["schema"] != expected_schema or state["signature"] != signature:
            raise ValueError("Training checkpoint and run signature differ")
        if state.get("variant", "baseline_fjpt") != self.variant:
            raise ValueError("Training checkpoint variant differs from requested variant")
        if self.variant == UNIFIED_VARIANT:
            required = {
                "v2": set(),
                "v31": {"unified_gear_desc"},
                "v32": {"unified_gear_cot", "unified_gear_snap"},
                "v33": {"unified_gear_cot", "unified_gear_snap"},
            }
            actual = state.keys() & {"unified_gear_desc", "unified_gear_cot", "unified_gear_snap"}
            if actual != required[self.coev_arch] or "unified_gear" not in state:
                raise ValueError("Training checkpoint clutch state differs from requested co-evolution architecture")
        if state.get("cooldown") != self.cooldown:
            raise ValueError("Training checkpoint and trust-region cooldown differ")
        if state["next_stream_step"] != state["step"] + 1:
            raise ValueError("Training checkpoint has an invalid stream position")
        self.model.load_state_dict(state["model"])
        for m in self.weights.matrices:
            m.master.copy_(m.native(state["model"][m.name]))
            m.scale.copy_(state["scales"][m.name])
            m.release_pages()
        self.weights.feedback.copy_(state["fb"])
        self.weights.confidence.copy_(state["fb_confidence"])
        self.weights.chan_conf.copy_(state["chan_conf"])
        self.weights.q_top.copy_(state["q_top"])
        self.weights.fb_steps = state["fb_steps"]
        self.weights.feedback_batches = state["feedback_batches"]
        self.knob_filter.load_state_dict(state["knob_filter"])
        if self.mukade is not None:
            if "mukade" not in state:
                raise ValueError("Missing mukade controller state in checkpoint")
            self.mukade.load_state_dict(state["mukade"])
        if self.variant == UNIFIED_VARIANT:
            self.weights.gear.copy_(state["unified_gear"])
            if self.coev_arch == "v31":
                self.weights.gear_desc.copy_(state["unified_gear_desc"])
            elif self.coev_arch in ("v32", "v33"):
                self.weights.gear_cot.copy_(state["unified_gear_cot"])
                self.weights.gear_snap.copy_(state["unified_gear_snap"])
            self.weights.skip_mix.copy_(state["unified_skip_mix"])
            self.action_scale = float(state.get("unified_action_scale", 1.0))
            self.weights.desc_amp_scale.fill_(float(state.get("unified_desc_amp_scale", 0.25)))
        self.probe_base = state["probe_base"]
        self.step, self.words, self.tokens = (state[k] for k in ("step", "words", "tokens"))
        random.setstate(state["python"])
        algorithm, keys, pos, cached, gauss = state["numpy"]
        np.random.set_state((algorithm, np.asarray(keys, dtype=np.uint32), pos, cached, gauss))
        torch.set_rng_state(state["torch"])
        if self.device.type == "cuda":
            torch.cuda.set_rng_state(state["cuda"], self.device)


def panel(soma, data, collect):
    banks = defaultdict(list)
    for row in data:
        banks[row["name"]].append(row["example"])
    order = [
        (name, bank[i])
        for i in range(max(map(len, banks.values())))
        for name, bank in banks.items()
        if i < len(bank)
    ]
    all_samples = []
    totals = defaultdict(lambda: [0.0, 0])
    for start in range(0, len(order), soma.cfg["batch"]):
        rows = order[start:start + soma.cfg["batch"]]
        batch = batch_for([x for _, x in rows], soma.pad, soma.device, soma.cfg["lm_chunk"])
        score = forward(soma.model, batch, weights=soma.weights if collect else None)
        if collect:
            all_samples.append(soma.weights.samples.clone())
        for i, (key, x) in enumerate(rows):
            n = len(x["ids"]) - x["cut"]
            total = totals[key]
            total[0] += score.nll[i, 1].item() * n
            total[1] += n
    features = {}
    if collect:
        H = torch.cat(all_samples, dim=0)
        H_z = ((H - H.mean(0)) / H.std(0, correction=0).clamp_min(1e-6)).clamp(-5.0, 5.0)
        H_z = H_z / rms(H_z, dim=1, keepdim=True)
        for key in sorted(banks.keys()):
            idx = [k for k, (nm, _) in enumerate(order) if nm == key]
            features[key] = H_z[idx].mean(0)
        common = torch.stack(list(features.values())).mean(0)
        features = {k: v - common for k, v in features.items()}
    return {k: {"tokens": n, "ppl": math.exp(s / n)} for k, (s, n) in totals.items()}, features


def save_full_eval(path, step, contract, identity, scores, benchmark_keys, normalized):
    external = benchmark_keys[:7]
    avg = sum(scores[k]["acc_norm" if k in normalized else "acc"] for k in external) / len(external)
    saved = dict(step=step, contract=contract, external7_avg=avg, identity=identity, benchmarks=scores)
    atomic(path, lambda stream: stream.write(json.dumps(saved, indent=2, allow_nan=False).encode("utf-8")))
    return avg


def main():
    cli = argparse.ArgumentParser()
    for k in ("base", "stream", "bench", "run"):
        cli.add_argument("--" + k, required=True, type=Path)
    cli.add_argument("--steps", type=int, default=64)
    cli.add_argument("--eval-every", type=int, default=0)
    cli.add_argument("--full-bench-every", type=int, default=0)
    cli.add_argument("--export-hf", action="store_true")
    cli.add_argument("--resume", type=Path)
    a = cli.parse_args()
    cfg = json.loads((ROOT / "config.json").read_text())
    if a.eval_every > 0:
        cfg["eval_every"] = a.eval_every
    stream = json.loads(a.stream.read_text())
    bench = json.loads(a.bench.read_text())
    sig = dict(
        mode="soma-v5",
        config=cfg,
        stream=digest(a.stream),
        bench=digest(a.bench),
        base_config=digest(a.base / "config.json"),
        base_path=str(a.base.resolve()),
        code={f.name: digest(f) for f in sorted(ROOT.glob("*.py"))},
        torch=str(torch.__version__),
        transformers=__import__("transformers").__version__,
    )
    feeder = Stream(stream, cfg["batch"])
    with device_context("cuda") as device, torch.inference_mode():
        random.seed(cfg["seed"])
        np.random.seed(cfg["seed"])
        torch.manual_seed(cfg["seed"])
        torch.set_float32_matmul_precision("highest")
        model = load_model(a.base, device)
        tokenizer = tokenizer_at(a.base)
        soma = Soma(model, cfg, bench["meta"]["pad"])
        if a.resume:
            soma.restore(torch.load(a.resume, map_location="cpu", weights_only=True), sig)
            if soma.step >= a.steps:
                raise ValueError("--steps must exceed the resumed checkpoint step")
        held_init, features = panel(soma, stream["holdout"], True)
        a.run.mkdir(parents=True, exist_ok=False)
        log = a.run / "metrics.jsonl"
        emit(dict(event="start", signature=sig, step=soma.step, target=a.steps), log)
        emit(dict(event="heldout", step=soma.step, heldout=held_init), log)

        def evaluate_now():
            held, _ = panel(soma, stream["holdout"], False)
            emit(dict(event="eval", step=soma.step, heldout=held, **evaluate(model, bench, cfg, device, tokenizer)), log)

        full_bench_ctx = None
        if a.full_bench_every > 0:
            import v15_eval as ev
            fb_data = ev.load_hf_benchmarks()
            fb_contract = ev.evaluation_contract(fb_data)
            ev.require_canonical_data(fb_contract)
            full_bench_ctx = (ev, fb_data, fb_contract)

        def full_bench_now():
            if full_bench_ctx is None:
                return
            ev, fb_data, fb_contract = full_bench_ctx
            held, _ = panel(soma, stream["holdout"], False)
            scores = ev.evaluate_all(model, tokenizer, fb_data, device, dump_path=a.run / f"gsm8k_v15_{soma.step:06d}.jsonl")
            identity = dict(
                label=f"SOMA-v5 @{soma.step}", base_config_sha256=sig["base_config"],
                revision=cfg["revision"] if a.base.resolve().name == cfg["revision"] else getattr(model.config, "_commit_hash", None),
            )
            avg = save_full_eval(
                a.run / f"EVAL_V15_{soma.step:06d}.json", soma.step, fb_contract, identity,
                scores, ev.BENCHMARK_KEYS, ev.MC_NORMALIZED,
            )
            emit(dict(
                event="full_eval", step=soma.step, external7_avg=avg,
                gsm8k=scores["gsm8k"]["acc"], mmlu=scores["mmlu"]["acc"],
                boolq=scores["boolq"]["acc"], blimp=scores["blimp"]["acc"],
                lambada=scores["lambada"]["acc"], wt103_ppl=scores["wikitext103"]["ppl"],
                heldout=held,
            ), log)

        emit(dict(event="filter", step=soma.step, **soma.knob_filter.diagnostics(features)), log)
        if cfg["eval_every"] > 0:
            evaluate_now()
        while soma.step < a.steps:
            old_words = soma.words
            started = time.monotonic()
            prop_rows, ver_rows = feeder.paired_at(soma.step + 1)
            rows = prop_rows + ver_rows
            record = soma.update([r["example"] for r in prop_rows], [r["example"] for r in ver_rows])
            emit(
                dict(
                    event="step",
                    seconds=time.monotonic() - started,
                    peak_reserved=torch.cuda.max_memory_reserved(),
                    propose_ids=[r["example"]["id"] for r in prop_rows],
                    verify_ids=[r["example"]["id"] for r in ver_rows],
                    sources=[r["name"] for r in rows],
                    **record,
                ),
                log,
            )
            milestone = soma.words // MILESTONE
            if milestone > old_words // MILESTONE:
                atomic(a.run / f"checkpoint-{milestone * MILESTONE}-words.pt", lambda f: torch.save(soma.state(sig), f))
            if soma.step % 8 == 0 or soma.step == a.steps:
                emit(dict(event="filter", step=soma.step, **soma.knob_filter.diagnostics(features)), log)
            if cfg["eval_every"] > 0 and (soma.step % cfg["eval_every"] == 0 or soma.step == a.steps):
                evaluate_now()
            if a.full_bench_every > 0 and (soma.step % a.full_bench_every == 0 or soma.step == a.steps):
                full_bench_now()
        if a.export_hf:
            model.save_pretrained(a.run / "hf-export")
            tokenizer.save_pretrained(a.run / "hf-export")
        emit(dict(event="complete", step=soma.step, words=soma.words, tokens=soma.tokens), log)


if __name__ == "__main__":
    main()
