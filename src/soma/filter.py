"""Device-resident resonance, compliance, and signed response filters."""

from dataclasses import dataclass
import math
import torch
import torch.nn.functional as F


@dataclass
class Plan:
    peers: torch.Tensor
    chords: torch.Tensor
    aperture: torch.Tensor
    contrast: torch.Tensor
    prior_dir: torch.Tensor


def rms(x, dim=None, keepdim=False):
    return x.square().mean(dim=dim, keepdim=keepdim).clamp_min(1e-12).sqrt()


def orthonormalize_columns(mat):
    """Center and whiten columns with a small on-device Cholesky factorization."""
    centered = mat - mat.mean(dim=0, keepdim=True)
    normalized = centered.double() / math.sqrt(len(centered))
    gram = normalized.T @ normalized
    factor, _ = torch.linalg.cholesky_ex(gram)
    eye = torch.eye(gram.shape[0], dtype=gram.dtype, device=gram.device)
    whitening = torch.linalg.solve_triangular(factor.T, eye, upper=True)
    return centered @ whitening.to(centered.dtype)


class KnobFilter:
    def __init__(self, lines, dim, device, rng):
        self.lines = lines
        self.dim = min(dim, lines - 1)
        self.intrinsic = 0.90 + 0.20 * torch.rand(lines, device=device, generator=rng)
        self.basis = orthonormalize_columns(torch.randn((lines, self.dim), device=device, generator=rng))
        self.response = torch.zeros_like(self.basis)
        self.stiffness = torch.ones(lines, device=device)
        self.utility = torch.ones_like(self.stiffness)
        self.mu = torch.zeros_like(self.stiffness)
        self.var = torch.ones_like(self.stiffness)
        self.initialized = 0

    def standardize(self, samples):
        b_mean = samples.mean(dim=0)
        b_var = (samples - b_mean).square().mean(dim=0)
        prior_mu, prior_var = (self.mu, self.var) if self.initialized else (b_mean, b_var)
        z = ((samples - prior_mu) / prior_var.clamp_min(1e-12).sqrt()).clamp(-5.0, 5.0)
        return z / rms(z, dim=1, keepdim=True), (b_mean, b_var)

    def compliance(self):
        u_eps = 0.05 * self.utility.mean().clamp_min(1e-6)
        s_eps = 0.05 * self.stiffness.mean().clamp_min(1e-6)
        raw = ((self.utility + u_eps) / (self.stiffness + s_eps)).sqrt()
        return (raw / rms(raw)).clamp(0.05, 10.0)

    def peer_bundles(self, samples, waves):
        unit = F.normalize(samples, dim=1)
        sim = unit @ unit.T
        count = len(samples)
        eye = torch.eye(count, dtype=torch.bool, device=sim.device)
        threshold = (sim.masked_fill(eye, 0).sum() / max(count * (count - 1), 1)) if count > 2 else 0.0
        free = torch.ones(count, dtype=torch.bool, device=sim.device)
        sample_ids = torch.arange(count, device=sim.device)
        bundles = []
        for _ in range(waves):
            available = (free[:, None] & free[None, :]) & ~eye
            closest = sim.masked_fill(~available, -2.0).amax(dim=1).masked_fill(~free, -3.0)
            seed = closest.argmax()
            seed_sim = sim.index_select(0, seed.reshape(1)).squeeze(0)
            peers = ((seed_sim > threshold) | (sample_ids == seed)) & free
            free = free & ~peers
            bundles.append(peers)
        bundles = torch.stack(bundles)
        indices = torch.arange(waves, device=sim.device) % bundles.any(dim=1).sum().clamp_min(1)
        return bundles.index_select(0, indices), indices

    def plan(self, samples, difficulty, waves, rng):
        z_hat, stats = self.standardize(samples)
        peers, bundle_ids = self.peer_bundles(z_hat, waves)
        mask = peers.to(z_hat.dtype)
        sizes = mask.sum(dim=1, keepdim=True).clamp_min(1)
        summary = (mask @ z_hat) / sizes.sqrt()
        primary = F.normalize((summary @ self.basis) / math.sqrt(self.lines), dim=1)
        aux = torch.randn((waves, self.dim), device=samples.device, generator=rng)
        chords = []
        for w in range(waves):
            cand = aux[w]
            for j, q in enumerate(chords):
                shared = bundle_ids[w] == bundle_ids[j]
                cand = cand - (cand @ q) * q * shared
            reuse = (bundle_ids[w] != w)
            secondary = F.normalize(primary[w] + F.normalize(cand, dim=0), dim=0)
            chords.append(torch.where(reuse, secondary, primary[w]))
        chords = torch.stack(chords)

        proj = (chords @ self.basis.T).abs()
        res_gate = proj / rms(proj, dim=1, keepdim=True)
        act_gate = summary.abs() / rms(summary, dim=1, keepdim=True)
        aperture = self.intrinsic * self.compliance() * (res_gate * act_gate).sqrt().clamp_min(1e-3)
        aperture = aperture / rms(aperture, dim=1, keepdim=True)

        d_mean = (mask @ difficulty)[:, None] / sizes
        difference = mask * (difficulty[None] - d_mean)
        contrast = (difference / (0.5 * difference.abs().sum(dim=1, keepdim=True)).clamp_min(1e-8)) @ z_hat
        sign = torch.where(d_mean >= difficulty.mean(), 1.0, -1.0)
        singleton = sign * (summary - z_hat.mean(dim=0))
        contrast = torch.where(sizes > 1, contrast, singleton)
        return Plan(peers, chords, aperture, contrast, chords @ self.response.T), z_hat, stats

    def observe(self, plan, waves, coefficients, kl, alpha, z_hat, stats):
        b_mean, b_var = stats
        if self.initialized == 0:
            self.mu.copy_(b_mean)
            self.var.copy_(b_var)
        else:
            rate = 1.0 / min(self.initialized + 1, 20)
            delta = b_mean - self.mu
            self.mu.add_(rate * delta)
            self.var.lerp_(b_var + delta.square(), rate)
        self.initialized += 1

        proj = (z_hat @ self.basis) / math.sqrt(self.lines)
        self.basis.copy_(orthonormalize_columns(self.basis + (0.15 / len(z_hat)) * (z_hat.T @ proj)))

        power = []
        extra = getattr(waves, "extra_high", None) or {}
        for m_idx, ((a, b), high) in enumerate(zip(waves.factors, waves.high, strict=True)):
            row_power, col_power = a.square(), b.square()
            for w_idx, high_list in extra.items():
                h_extra = high_list[m_idx]
                if h_extra is not None:
                    row_power[w_idx].add_(h_extra.row_power)
                    col_power[w_idx].add_(h_extra.col_power)
            if high is not None:
                row_power[-1].add_(high.row_power)
                col_power[-1].add_(high.col_power)
            power.extend((row_power, col_power))
        loads = torch.cat(power, dim=1)
        loads = loads / loads.mean(dim=1, keepdim=True).clamp_min(1e-12)
        raw_sum = loads.sum(dim=0)
        observed = raw_sum > 1e-7
        load_sum = raw_sum.clamp_min(1e-8)
        raw_curv = kl / max(alpha ** 2, 1e-24)
        rel_curv = raw_curv / raw_curv.mean().clamp_min(1e-12)
        abs_coef = coefficients.abs()
        rel_util = abs_coef / abs_coef.mean().clamp_min(1e-6)
        stiff_est = (rel_curv @ loads) / load_sum
        self.stiffness.copy_(torch.where(observed, torch.lerp(self.stiffness, stiff_est, 0.10), self.stiffness))
        if bool(abs_coef.any().item()):
            util_est = (rel_util @ loads) / load_sum
            self.utility.copy_(torch.where(observed, torch.lerp(self.utility, util_est, 0.10), self.utility))

        # Row factors inherit the signed coefficient, column factors its magnitude.
        co = coefficients.tanh()
        target = torch.cat([part * scale[:, None] for a, b in waves.factors
                            for part, scale in ((a, co), (b, co.abs()))], dim=1)
        high_wave_indices = set()
        if waves.high_mode:
            high_wave_indices.add(waves.count - 1)
        for w_idx in getattr(waves, "active_extra_high", ()):
            high_wave_indices.add(w_idx)
        for w, (chord, row, strength) in enumerate(zip(plan.chords, target, co.abs(), strict=True)):
            if w in high_wave_indices:
                continue
            correction = row - self.response @ chord
            self.response.add_(torch.outer(0.25 * strength * correction, chord))

    def diagnostics(self, features):
        r2 = {}
        for name, row in features.items():
            centered = row - row.mean()
            proj = self.basis.T @ (centered / math.sqrt(self.lines))
            r2[name] = (proj.square().sum() / centered.square().sum().clamp_min(1e-12)).item()
        gamma = self.compliance()
        limits = torch.tensor([0.05, 0.95], device=gamma.device)
        q05, q95 = torch.quantile(gamma, limits).tolist()
        eye = torch.eye(self.dim, device=gamma.device)
        orth = ((self.basis.T @ self.basis) / self.lines - eye).abs().max()
        return dict(subspace_r2=r2, compliance_std=gamma.std(correction=0).item(),
                    compliance_p95_p05=q95 / max(q05, 1e-6), basis_orth_max_err=orth.item())

    def state_dict(self):
        names = ("intrinsic", "basis", "response", "stiffness", "utility", "mu", "var", "initialized")
        return {name: getattr(self, name) for name in names}

    def load_state_dict(self, state):
        for name, value in state.items():
            if name == "initialized":
                self.initialized = value
            else:
                getattr(self, name).copy_(value)
