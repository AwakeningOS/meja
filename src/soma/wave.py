"""Host projection hooks, unmixed Jacobian identification, and hybrid Mukade-SOMA rank-K waves."""

from contextlib import contextmanager
from dataclasses import dataclass, field
import errno
import fcntl
from functools import partial
import math
import mmap
import os
from pathlib import Path
import weakref

import torch
from torch import nn
import torch.nn.functional as F
from transformers.pytorch_utils import Conv1D

from filter import rms
from mukade_fusion import (
    BASE_LEVERAGE,
    INNER_RANK,
    UNIFIED_COT_RANK,
    UNIFIED_RANK,
    UNIFIED_SNAP_RANK,
    UNIFIED_VARIANT,
    MukadeControllerBridge,
    Topology,
    batched_lowrank_descent,
    discover_topology,
    exact_attention_pullback,
    exact_attention_pullbacks,
    exact_mlp_pullback,
    exact_mlp_pullbacks,
    rms_norm_jvp,
    rms_norm_vjp,
    thin_lowrank_combine,
)


@dataclass
class Matrix:
    name: str
    parameter: torch.Tensor
    transposed: bool
    rows: slice
    cols: slice
    scale: torch.Tensor
    master: torch.Tensor
    fb: torch.Tensor
    fb_conf: torch.Tensor
    mapping: mmap.mmap | None = None

    @property
    def fb_blend(self):
        return self.fb_conf.clamp(0.0, 0.85)

    def native(self, tensor):
        return tensor.T if self.transposed else tensor

    def release_pages(self):
        if self.mapping is not None:
            self.mapping.madvise(mmap.MADV_DONTNEED)


@dataclass
class HighRank:
    u: torch.Tensor            # (output, K)
    v: torch.Tensor            # (K, input)
    enabled: torch.Tensor
    row_power: torch.Tensor
    col_power: torch.Tensor


@dataclass
class Waves:
    factors: list
    high: list
    directions: torch.Tensor    # (probes, calib_matrices, K)
    high_mode: bool
    extra_high: dict[int, list] = field(default_factory=dict)
    active_extra_high: tuple[int, ...] = ()
    probe_indices: tuple[int, ...] | None = None
    has_rank1: tuple[bool, ...] | None = None
    chosen_pose: torch.Tensor | None = None
    day_winner: int = 0
    day_gain: float = 0.0
    # Unified trials and calibration use gear-free factors. Installation and replay apply the live gears.
    base_high: list | None = None
    probe_gear: torch.Tensor | None = None
    base_cot: list | None = None
    base_snap: list | None = None

    @property
    def probe_count(self):
        return len(self.directions)

    @property
    def count(self):
        return len(self.factors[0][0])

    def high_count(self):
        enabled = [factor.enabled for factor in self.high if factor is not None]
        return torch.stack(enabled).sum() if enabled else self.directions.new_zeros(())

    def inner_high_count(self):
        h2 = self.extra_high.get(2)
        if not h2:
            return self.directions.new_zeros(())
        enabled = [factor.enabled for factor in h2 if factor is not None]
        return torch.stack(enabled).sum() if enabled else self.directions.new_zeros(())


def direction(activity, inertia, guide, noise, gate, mass, blend=None):
    def centered(v):
        mean = (v * gate).sum(dim=-1, keepdim=True) / gate.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        return gate * (v - mean)

    raw = centered(activity)
    act_strength = rms(raw, dim=-1, keepdim=True)
    active = raw / act_strength
    raw_carry = centered(inertia)
    carry_strength = rms(raw_carry, dim=-1, keepdim=True)
    carry = raw_carry - (raw_carry * active).mean(dim=-1, keepdim=True) * active
    carry = carry / rms(carry, dim=-1, keepdim=True)
    explore = centered(noise)
    explore = explore - (explore * active).mean(dim=-1, keepdim=True) * active
    explore = explore - (explore * carry).mean(dim=-1, keepdim=True) * carry
    explore = explore / rms(explore, dim=-1, keepdim=True)

    w_carry = carry_strength / (carry_strength + act_strength + 1e-12)
    w_explore = (0.5 * (1.0 - blend)).clamp_min(0.05) if blend is not None else 0.5
    base = (1.0 - w_carry).clamp_min(0.1) * active + w_carry * carry + w_explore * explore
    base = base / rms(base, dim=-1, keepdim=True)
    if guide is not None:
        guide = centered(guide)
        mix = (1.0 - blend) * base + blend * guide / rms(guide, dim=-1, keepdim=True)
        base = torch.where(mix.any(dim=-1, keepdim=True), mix / rms(mix, dim=-1, keepdim=True), base)
    return mass.sqrt() * base


def rank_waves_cpu(x, y, a, b, rows, *, independent_waves=False):
    signs = a.new_tensor([1.0, -1.0]).view(1, 2, 1, 1)
    columns = x.reshape(len(a), 2 * rows, x.shape[-1]).float()
    vectors = b.unsqueeze(-1)
    if independent_waves and len(a) > 1:
        # Keep each hybrid probe's dot-product reduction identical across CPU wave batch sizes.
        projection = torch.cat([columns[i:i+1] @ vectors[i:i+1] for i in range(len(a))])
    else:
        projection = columns @ vectors
    projection = projection.reshape(len(a), 2, rows, 1) * signs
    result = torch.addcmul(y.reshape(len(a), 2, rows, y.shape[-1]).float(),
                           projection, a[:, None, None, :])
    return result.to(y.dtype).reshape_as(y)


def rank_k(u, v):
    """Normalize UV to unit entry RMS using only K-by-K Gram matrices."""
    tiny = torch.finfo(u.dtype).tiny
    u_peak, v_peak = u.abs().amax(), v.abs().amax()
    u = u / u_peak.clamp_min(tiny)
    v = v / v_peak.clamp_min(tiny)
    gram_u, gram_v = u.T @ u, v @ v.T
    row_power = ((u @ gram_v) * u).sum(dim=1).clamp_min(0) / v.shape[1]
    col_power = ((gram_u @ v) * v).sum(dim=0).clamp_min(0) / u.shape[0]
    size = row_power.mean().sqrt()
    eps = torch.finfo(u.dtype).eps
    enabled = (size > eps) & (size * u_peak * v_peak > tiny)
    inv = enabled.to(u.dtype) / size.clamp_min(eps)
    factor = inv.sqrt()
    return HighRank(u * factor, v * factor, enabled, row_power * inv.square(), col_power * inv.square())


def scale_high_rank(candidate, gain, *, left_only=False):
    """Apply per-matrix layer trust outside unit-RMS normalization."""
    s = gain if left_only else gain.sqrt()
    g2 = gain.square()
    return HighRank(candidate.u * s, candidate.v if left_only else candidate.v * s, candidate.enabled & (gain > 0),
                    candidate.row_power * g2, candidate.col_power * g2)


def _enabled_factors(candidates):
    """Resolve device-side enable flags together, including partially populated channels."""
    flags = [c.enabled for c in candidates if c is not None]
    active = iter(torch.stack(flags).tolist() if flags else ())
    return [c if c is not None and next(active) else None for c in candidates]


def _sum_high_ranks(cot, snap):
    if cot is None:
        return snap
    if snap is None:
        return cot
    return HighRank(torch.cat((cot.u, snap.u), dim=1), torch.cat((cot.v, snap.v), dim=0),
                    cot.enabled | snap.enabled, cot.row_power + snap.row_power, cot.col_power + snap.col_power)


def quadrature_weights(blend, has_open_fb):
    if not has_open_fb or blend <= 1e-4:
        return 1.0, 0.0
    phi = 0.5 * math.pi * min(0.75, max(0.0, 1.25 * blend))
    return math.cos(phi), math.sin(phi)


def add_rank_k(x, y, factors, amplitude, rows):
    """Apply signed +/- amplitude low-rank delta to a pair of forward poles (2 * rows tokens)."""
    columns = x.reshape(2, rows, -1)
    dtype = torch.bfloat16 if x.is_cuda else torch.float32
    delta = (columns.to(dtype) @ factors.v.T.to(dtype)) @ factors.u.T.to(dtype)
    signed = torch.stack((amplitude, -amplitude)).view(2, 1, 1)
    y.copy_(torch.addcmul(y.view(2, rows, -1).float(), delta.float(), signed).reshape_as(y))


def orthobasis(columns):
    q, r = torch.linalg.qr(columns, mode="reduced")
    return q * torch.where(r.diagonal() < 0.0, -1.0, 1.0)


class Weights:
    def __init__(self, model, fb_dim, seed, master_mmap_dir: Path | None = None, *,
                 variant: str = "baseline_fjpt", coev_arch: str = "v2"):
        head = model.get_output_embeddings()
        if head is None or not hasattr(head, "weight") or head.weight.ndim != 2:
            raise ValueError("CausalLM needs an output head with a two-dimensional weight")
        device = head.weight.device
        hidden = head.weight.shape[0 if isinstance(head, Conv1D) else 1]
        self.variant = variant
        self.coev_arch = coev_arch
        self.fb_dim = min(hidden, fb_dim)
        rng = torch.Generator(device=device).manual_seed(seed + 991)
        self.q_top = orthobasis(torch.randn((hidden, self.fb_dim), device=device, generator=rng))
        self.fb_steps = 0
        self.feedback_batches = 0
        self._capture = None
        self._trial = None
        self._day_trial = None
        self.handles = []
        self.kernel = rank_waves_cpu
        if device.type == "cuda":
            from rank_cuda import rank_waves
            self.kernel = rank_waves
        elif variant not in ("baseline_fjpt", UNIFIED_VARIANT):
            self.kernel = partial(rank_waves_cpu, independent_waves=True)

        params = {id(p): name for name, p in model.named_parameters()}
        targets = [(module, isinstance(module, Conv1D)) for _, module in model.named_modules()
                   if isinstance(module, (nn.Linear, Conv1D))
                   and module is not head and module.weight is not head.weight]
        unique = {id(module.weight): (module, transpose) for module, transpose in targets}
        if not unique:
            raise ValueError("CausalLM needs at least one internal linear projection")
        self.master_buffer = None
        self._master_lock = None
        if master_mmap_dir is not None:
            master_mmap_dir = Path(master_mmap_dir)
            master_mmap_dir.mkdir(parents=True, exist_ok=True)
            self._master_lock = (master_mmap_dir / ".soma-master.lock").open("a")
            try:
                fcntl.flock(self._master_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as err:
                self._master_lock.close()
                raise ValueError(f"Another SOMA instance owns {master_mmap_dir}") from err
            if device.type != "cpu":
                largest = max(module.weight.numel() for module, _ in unique.values())
                self.master_buffer = torch.empty(largest, dtype=torch.float32, device=device)
        width = sum(module.weight.shape[int(transpose)] for module, transpose in unique.values())
        self.feedback = self.q_top.new_zeros(width, self.fb_dim)
        self.confidence = self.q_top.new_zeros(len(unique))
        self.chan_conf = self.q_top.new_zeros(self.fb_dim)
        self.matrices = []
        self.lines = 0
        offset = 0
        by_param = {}
        for index, (pid, (module, transpose)) in enumerate(unique.items()):
            parameter = module.weight
            source = (parameter.T if transpose else parameter).detach()
            rows, cols = source.shape
            mapping = None
            if master_mmap_dir is None:
                master = source.to(torch.float32, copy=True).contiguous()
                work = master
            else:
                path = master_mmap_dir / f"matrix-{index:04d}.f32"
                size = parameter.numel() * 4
                with path.open("a+b") as file:
                    file.truncate(size)
                    try:
                        os.posix_fallocate(file.fileno(), 0, size)
                    except OSError as err:
                        if err.errno not in (errno.ENOSYS, errno.EOPNOTSUPP):
                            raise
                    mapping = mmap.mmap(file.fileno(), size, access=mmap.ACCESS_WRITE)
                master = torch.frombuffer(mapping, dtype=torch.float32).view(rows, cols)
                work = self._master_work(master)
                work.copy_(source)
                if self.master_buffer is not None:
                    master.copy_(work)
            output = slice(self.lines, self.lines + rows)
            inputs = slice(output.stop, output.stop + cols)
            scale = (torch.linalg.vector_norm(work) / math.sqrt(work.numel())).clamp_min(1e-8)
            matrix = Matrix(params[pid], parameter, transpose, output, inputs, scale, master,
                            self.feedback[offset:offset + rows], self.confidence[index], mapping)
            matrix.release_pages()
            by_param[pid] = (index, matrix)
            self.matrices.append(matrix)
            self.lines = inputs.stop
            offset += rows
        for module, _ in targets:
            self.handles.append(module.register_forward_hook(self._hook(*by_param[id(module.weight)]), with_kwargs=True))

        self.topology: Topology | None = None
        if variant != "baseline_fjpt":
            self.topology = discover_topology(model, self.matrices)
        if variant == UNIFIED_VARIANT:
            self.final_norm = model.model.norm
            self.last_norm_in_resp = None
            self.gear = torch.ones_like(self.confidence)
            self.gear_desc = torch.ones_like(self.confidence)
            self.gear_cot = torch.ones_like(self.confidence)
            self.gear_snap = torch.ones_like(self.confidence)
            self.skip_mix = torch.ones_like(self.confidence)
            self.desc_amp_scale = self.q_top.new_tensor(0.25)
            self.install_observer = None
            self.anchor_set = set(self.topology.anchor_indices)
            col_groups: dict[int, list[int]] = {}
            row_groups: dict[int, list[int]] = {}
            for idx, m in enumerate(self.matrices):
                col_groups.setdefault(m.cols.stop - m.cols.start, []).append(idx)
                row_groups.setdefault(m.rows.stop - m.rows.start, []).append(idx)
            self._col_buckets = [
                (
                    idxs,
                    torch.stack([
                        torch.arange(self.matrices[i].cols.start, self.matrices[i].cols.stop, device=device)
                        for i in idxs
                    ]),
                )
                for idxs in col_groups.values()
            ]
            self._row_buckets = [
                (
                    idxs,
                    torch.tensor(idxs, device=device, dtype=torch.long),
                    torch.stack([
                        torch.arange(self.matrices[i].rows.start, self.matrices[i].rows.stop, device=device)
                        for i in idxs
                    ]),
                )
                for idxs in row_groups.values()
            ]

    def _master_work(self, master):
        if self.master_buffer is None:
            return master
        return self.master_buffer[:master.numel()].view_as(master)

    def release_master_pages(self):
        for matrix in self.matrices:
            matrix.release_pages()

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        self.release_master_pages()
        if self._master_lock is not None:
            self._master_lock.close()
            self._master_lock = None

    def _hook(self, index, matrix):
        def observe(_module, args, kwargs, output):
            day_trial = self._day_trial
            if day_trial is not None:
                pose_lists, alpha, rows = day_trial
                n_groups = 1 + len(pose_lists)
                x = args[0] if args else kwargs["input"]
                if x.numel() // x.shape[-1] != n_groups * rows:
                    raise ValueError("Day tournament forward shape mismatch")
                dtype = torch.bfloat16 if x.is_cuda else torch.float32
                x_g = x.reshape(n_groups, rows, -1)
                y_out = output.clone()
                y_g = y_out.view(n_groups, rows, -1)
                amp = (matrix.scale * alpha).to(torch.float32)
                for p_idx, plist in enumerate(pose_lists):
                    cand = plist[index]
                    if cand is not None:
                        delta = (x_g[p_idx + 1].to(dtype) @ cand.v.T.to(dtype)) @ cand.u.T.to(dtype)
                        y_g[p_idx + 1].copy_(torch.addcmul(y_g[p_idx + 1].float(), delta.float(), amp).to(output.dtype))
                return y_out

            capture, trial = self._capture, self._trial
            if capture is None and trial is None:
                return None
            x = args[0] if args else kwargs["input"]
            rows = capture[0].numel() if capture is not None else trial[4]
            groups = 1 if capture is not None else 2 * (trial[2] - trial[1])
            if x.numel() // x.shape[-1] != groups * rows:
                raise ValueError(f"{matrix.name} does not expose dense token-aligned input to its projection hook")
            if capture is not None:
                valid, response, counts, shared = capture
                source = x
                x = x.reshape(*valid.shape, x.shape[-1])
                y = output.reshape(*valid.shape, output.shape[-1])
                inbound = (x * valid[..., None]).sum(dim=1, dtype=torch.float32) / counts
                outbound = (y * valid[..., None]).sum(dim=1, dtype=torch.float32) / counts
                self.samples[:, matrix.rows].add_(outbound)
                self.samples[:, matrix.cols].add_(inbound)
                if response is not None and (self.variant != UNIFIED_VARIANT or index in self.anchor_set):
                    key = (source.data_ptr(), source.shape, source.stride(), source.dtype)
                    cached = shared.get(key)
                    if cached is None or cached[0]() is None:
                        cached = (weakref.ref(source), len(self.token_inputs))
                        tokens = x[response]
                        self.token_inputs.append(tokens if self.variant == UNIFIED_VARIANT else tokens.to(torch.bfloat16))
                        shared[key] = cached
                    self.input_refs[index].append(cached[1])
                self.calls[index] += 1
                return None
            waves, start, stop, alpha, _ = trial
            a, b = waves.factors[index]
            amplitude = matrix.scale * alpha
            if waves.has_rank1 is None or waves.has_rank1[index]:
                probe_amp = amplitude if waves.probe_gear is None else amplitude * waves.probe_gear[index]
                result = self.kernel(x, output, a[start:stop] * probe_amp, b[start:stop], rows)
            else:
                result = output.clone()
            if waves.extra_high:
                x_flat = x.reshape(-1, x.shape[-1])
                r_flat = result.view(-1, output.shape[-1])
                for w_idx, high_list in waves.extra_high.items():
                    if start <= w_idx < stop:
                        h_cand = high_list[index]
                        if h_cand is not None:
                            local = w_idx - start
                            sl = slice(2 * local * rows, 2 * (local + 1) * rows)
                            add_rank_k(x_flat[sl], r_flat[sl], h_cand, amplitude, rows)
            high = waves.high[index]
            if high is not None and stop == waves.count:
                add_rank_k(x.reshape(-1, x.shape[-1])[-2 * rows:],
                           result.view(-1, output.shape[-1])[-2 * rows:], high, amplitude, rows)
            return result
        return observe

    @contextmanager
    def capture(self, batch, feedback):
        self.samples = self.q_top.new_zeros(batch.size, self.lines)
        self.calls = [0] * len(self.matrices)
        self.token_inputs = []
        self.input_refs = [[] for _ in self.matrices]
        valid = batch.valid
        response = (batch.response_row, batch.response_pos) if feedback else None
        self._capture = (valid, response, valid.sum(dim=1, keepdim=True).clamp_min(1), {})
        norm_hook = None
        try:
            if self.variant == UNIFIED_VARIANT and feedback:
                def capture_norm(_, args):
                    x = args[0].reshape(*valid.shape, -1)
                    self.last_norm_in_resp = x[response].detach()
                norm_hook = self.final_norm.register_forward_pre_hook(capture_norm)
            yield
        finally:
            self._capture = None
            if norm_hook is not None:
                norm_hook.remove()
        if not any(self.calls):
            raise ValueError("The host forward did not invoke any hooked projection")
        for m, count in zip(self.matrices, self.calls, strict=True):
            if count > 1:
                self.samples[:, m.rows.start:m.cols.stop].div_(count)

    @contextmanager
    def trial(self, waves, start, stop, alpha, group_tokens):
        self._trial = (waves, start, stop, alpha, group_tokens)
        try:
            yield
        finally:
            self._trial = None

    @contextmanager
    def day_trial(self, pose_lists, alpha, group_tokens):
        self._day_trial = (pose_lists, alpha, group_tokens)
        try:
            yield
        finally:
            self._day_trial = None

    def _shared_groups(self):
        groups = {}
        for i, ids in enumerate(self.input_refs):
            if ids:
                groups.setdefault(tuple(ids), []).append(i)
        return groups

    def input_products(self, b, z_weighted, *, corr_indices: set[int] | None = None):
        """One input gather and one example-balanced correlation per unique source input."""
        projections = [z_weighted.new_zeros((len(b[0]), len(z_weighted)))] * len(b)
        correlations = [None] * len(b)
        top = z_weighted.T.to(torch.bfloat16) if z_weighted.is_cuda else z_weighted.T
        for ids, indices in self._shared_groups().items():
            if len(ids) == 1:
                shared = self.token_inputs[ids[0]]
            else:
                shared = torch.stack([self.token_inputs[j] for j in ids]).float().sum(dim=0)
            x32 = shared.float()
            all_b = torch.cat([b[i] for i in indices], dim=0)
            product = (all_b @ x32.T).split(len(b[0]))
            need_corr = self.fb_steps and (corr_indices is None or any(i in corr_indices for i in indices))
            correlation = None
            if need_corr:
                x_corr = shared.to(top.dtype) if z_weighted.is_cuda else x32
                correlation = (top @ x_corr).float()
            for i, p in zip(indices, product, strict=True):
                projections[i] = self.matrices[i].scale * p
                if corr_indices is None or i in corr_indices:
                    correlations[i] = correlation
        return projections, correlations

    def probe_projections(self, waves):
        """Evaluate probe projections on a disjoint verification batch."""
        probe_n = waves.probe_count
        n_tok = self.token_inputs[0].shape[0] if self.token_inputs else 0
        target_set = None if waves.probe_indices is None else set(waves.probe_indices)
        out = {i: self.q_top.new_zeros((probe_n, n_tok))
               for i in (range(len(self.matrices)) if target_set is None else waves.probe_indices)}
        for ids, indices in self._shared_groups().items():
            sub_indices = indices if target_set is None else [i for i in indices if i in target_set]
            if not sub_indices:
                continue
            if len(ids) == 1:
                x32 = self.token_inputs[ids[0]].float()
            else:
                x32 = torch.stack([self.token_inputs[j] for j in ids]).float().sum(dim=0)
            all_b = torch.cat([waves.factors[i][1][:probe_n] for i in sub_indices], dim=0)
            for i, p in zip(sub_indices, (all_b @ x32.T).split(probe_n), strict=True):
                out[i] = self.matrices[i].scale * p
        ordered = [out[i] for i in (range(len(self.matrices)) if target_set is None else waves.probe_indices)]
        projected = torch.stack(ordered, dim=2)
        if waves.probe_gear is not None:
            projected.mul_(waves.probe_gear[list(waves.probe_indices)])
        return projected

    def factors(self, plan, noise, z_rel, batch, rng):
        """Canonical baseline SOMA-v5 Final factor construction (bit-identical when variant=='baseline_fjpt')."""
        signs = torch.where(torch.rand((len(noise), len(self.matrices)), device=z_rel.device, generator=rng) > 0.5,
                            1.0, -1.0)
        gate = plan.aperture.sqrt()
        peers = plan.peers.to(z_rel.dtype)
        peers = peers / peers.sum(dim=1, keepdim=True).clamp_min(1)
        resp_counts = batch.counts[1::2].to(z_rel.dtype)
        token_weights = (peers / resp_counts)[:, batch.response_row]
        ex_weights = (1.0 / (batch.size * resp_counts))[batch.response_row, None]
        z_weighted = z_rel * ex_weights

        columns = []
        for m in self.matrices:
            c = m.cols
            columns.append(direction(plan.contrast[:, c], plan.prior_dir[:, c], None, noise[:, c],
                                     gate[:, c], rms(plan.aperture[:, c], dim=1, keepdim=True)))
        for indices in self._shared_groups().values():
            if len(indices) > 1 and columns[indices[0]].shape[1] >= len(indices):
                for w_idx in range(len(noise) - 1):
                    sib = torch.stack([columns[i][w_idx] for i in indices], dim=1)
                    norms = rms(sib, dim=0)
                    q_sib = orthobasis(sib)
                    for k_idx, i in enumerate(indices):
                        columns[i][w_idx] = q_sib[:, k_idx] * (norms[k_idx] * math.sqrt(sib.shape[0]))
        projections, correlations = self.input_products(columns, z_weighted)
        valve = self.valve
        active = valve > 1e-4
        has_open = bool(active.any().item()) if self.fb_steps else False
        v_open = valve[active] if has_open else None

        factors, raw_candidates, directions = [], [], []
        for i, (m, b, p, corr) in enumerate(zip(self.matrices, columns, projections, correlations, strict=True)):
            rows = m.rows
            guide = -(((token_weights * p) @ z_rel) @ m.fb.T)
            a = (self.calls[i] > 0) * signs[:, i, None] * direction(
                plan.contrast[:, rows], plan.prior_dir[:, rows], guide, noise[:, rows],
                gate[:, rows], rms(plan.aperture[:, rows], dim=1, keepdim=True), m.fb_blend,
            )
            if self.calls[i] > 0 and a.shape[1] >= len(a) - 1:
                row_rms = rms(a[:-1], dim=1, keepdim=True)
                a[:-1] = orthobasis(a[:-1].T).T * (row_rms * math.sqrt(a.shape[1]))
            directions.append(a[:-1] @ m.fb)
            candidate = None
            if corr is not None and has_open and self.calls[i] > 0:
                u = -gate[-1, rows, None] * (m.fb[:, active] * v_open[None, :])
                v = gate[-1, None, m.cols] * corr[active, :]
                candidate = rank_k(u, v)
            raw_candidates.append(candidate)
            factors.append((a, b))

        blends = self.blend
        enabled_mask = torch.stack([
            (cand.enabled & (blends[i] > 0)) if cand is not None else blends.new_zeros((), dtype=torch.bool)
            for i, cand in enumerate(raw_candidates)
        ])
        ok_list = enabled_mask.tolist()
        high_mode = any(ok_list)
        if high_mode:
            pos_rms = blends[enabled_mask].square().mean().clamp_min(1e-12).sqrt().clamp_min(0.25)
            gains = torch.where(enabled_mask, (blends / pos_rms).clamp_max(2.0), torch.zeros_like(blends))
            high = []
            for (a, b), cand, ok, gain in zip(factors, raw_candidates, ok_list, gains, strict=True):
                a[-1].zero_()
                b[-1].zero_()
                high.append(scale_high_rank(cand, gain) if (cand is not None and ok) else None)
        else:
            high = [None] * len(factors)
        return Waves(factors, high, torch.stack(directions, dim=1), high_mode)

    def _shared_input_means(self, batch, cap) -> dict[int, torch.Tensor]:
        """Compute per-projection unit batch-mean input anisotropy vectors `mu_x` on multi-example batches."""
        topo = self.topology
        row, pos = batch.response_row, batch.response_pos
        if not (batch.size > 1 and len(row) > 1):
            return {}
        weights = (1.0 / (batch.size * batch.counts[1::2].float()))[row, None]
        w_prob = weights / weights.sum().clamp_min(1e-12)
        valid_f = batch.valid.unsqueeze(-1).float()
        mu_in_map: dict[int, torch.Tensor] = {}
        for layer in topo.layers:
            x_att = cap.x_attn.get(layer.layer_idx)
            if x_att is not None:
                mu_att = F.normalize((x_att.float() * valid_f).sum(dim=(0, 1)), dim=0, eps=1e-8)
                for r_att in ("q_proj", "k_proj", "v_proj"):
                    mu_in_map[layer.role_to_matrix[r_att]] = mu_att
            x_mlp_l = cap.x_mlp.get(layer.layer_idx)
            if x_mlp_l is not None:
                xm_r = x_mlp_l.float() if x_mlp_l.ndim == 2 else x_mlp_l[row, pos].float()
                mu_m = F.normalize((w_prob * xm_r).sum(dim=0), dim=0, eps=1e-8)
                mu_in_map[layer.role_to_matrix["gate_proj"]] = mu_m
                mu_in_map[layer.role_to_matrix["up_proj"]] = mu_m
            for anc_idx in (layer.attn_anchor, layer.mlp_anchor):
                anc_in = cap.anchor_inputs.get(anc_idx)
                if anc_in is not None:
                    mu_anc = F.normalize((w_prob * anc_in.float()).sum(dim=0), dim=0, eps=1e-8)
                    mu_in_map[anc_idx] = mu_anc
        return mu_in_map

    def unified_descent(
        self, batch, cap, e_rel, gate, skip_mix, *, step, rank=UNIFIED_RANK, desc_scale=None, mu_in_map=None
    ):
        """Form the physical, gear-free Wave 3, also used for transient reflexes.

        For multi-example training batches (`batch.size > 1`), removes the cross-example unigram DC mean
        from `e_rel`/`dy` AND projects out each projection's shared batch-mean input anisotropy cone
        `mu_x` so `(U_i @ V_i) @ mu_x == 0` identically (preventing context-blind Yes/unigram bias drift
        while keeping 100% of conditional input->output covariance). Single-example `TestTimeReflex`
        (`batch.size == 1`) remains uncentered.
        """
        topo = self.topology
        row, pos = batch.response_row, batch.response_pos
        weights = (1.0 / (batch.size * batch.counts[1::2].float()))[row, None]
        decenter = batch.size > 1 and len(row) > 1
        w_prob = (weights / weights.sum().clamp_min(1e-12)) if decenter else None
        if decenter:
            e_rel = e_rel - (w_prob * e_rel).sum(dim=0, keepdim=True)
        direct = rms_norm_vjp(self.final_norm, cap.norm_in_resp, e_rel)
        # A zero valve is exactly the omitted column of the residual pullback.
        valve = self.valve
        z_open = (e_rel @ self.q_top) * torch.where(valve > 1e-4, valve, 0.0)
        blends = self.blend
        cut = batch.valid.sum(1) - batch.counts[1::2]
        t = torch.arange(batch.valid.shape[1], device=row.device)
        kv_weight = batch.valid * torch.where(t[None, :] >= cut[:, None] - 1, 1.0, 0.25)
        cos, sin = cap.rotary
        base = [None] * len(self.matrices)
        buckets = {}
        if mu_in_map is None:
            mu_in_map = self._shared_input_means(batch, cap) if decenter else {}

        num_layers = max(1, len(topo.layers) - 1)

        def compress(items):
            indices, matrices = zip(*items)
            u, v, _ = batched_lowrank_descent(
                torch.stack(matrices), rank, [step * 997 + i + 17 for i in indices], fast_sketch=True
            )
            for i, left, right in zip(indices, u, v, strict=True):
                mu_x = mu_in_map.get(i)
                if mu_x is not None:
                    right = right - (right @ mu_x[:, None]) * mu_x[None, :]
                depth_frac = topo.matrix_layer[i] / num_layers if len(topo.layers) > 1 else 0.0
                late_taper = 1.0 - 0.30 * max(0.0, (depth_frac - 0.75) / 0.25)
                leverage = BASE_LEVERAGE[topo.matrix_role[i]] * late_taper
                scale_t = gate.new_tensor(leverage) if desc_scale is None else (desc_scale * leverage)
                base[i] = scale_high_rank(rank_k(left, right), scale_t)
            items.clear()

        def collect(index, gradient):
            m = self.matrices[index]
            descent = gradient.mul_(-gate[m.rows, None]).mul_(gate[None, m.cols])
            items = buckets.setdefault(tuple(descent.shape), [])
            items.append((index, descent))
            # Bound dense gradient/stack workspace independently of decoder depth.
            if len(items) >= 16:
                compress(items)

        def anchor(index):
            dy = skip_mix[index] * direct
            if self.fb_steps:
                dy = dy + blends[index] * (z_open @ self.matrices[index].fb.T)
            if decenter:
                dy = dy - (w_prob * dy).sum(dim=0, keepdim=True)
            dy = weights * dy
            anc_in = cap.anchor_inputs[index]
            tc_dt = torch.bfloat16 if (anc_in.is_cuda and anc_in.dtype == torch.bfloat16) else torch.float32
            mu_anc = mu_in_map.get(index)
            if decenter and mu_anc is not None:
                anc_f = anc_in.float()
                anc_src = (anc_f - (anc_f @ mu_anc[:, None]) * mu_anc[None, :]).to(tc_dt)
            else:
                anc_src = anc_in.to(tc_dt)
            collect(index, (dy.to(tc_dt).T @ anc_src).float())
            return dy

        for layer in topo.layers:
            x_att = cap.x_attn[layer.layer_idx]
            x_mlp_l = cap.x_mlp[layer.layer_idx]

            dy = anchor(layer.attn_anchor)
            dy_attn = dy.new_zeros((*batch.valid.shape, dy.shape[-1]))
            dy_attn[row, pos] = dy
            q, k, v, _ = exact_attention_pullback(
                layer.attn, x_att, batch.valid, cos, sin, dy_attn,
                pos_weight=kv_weight, need_summaries=False, decenter_dc=decenter,
            )
            for role, gradient in (("q_proj", q), ("k_proj", k), ("v_proj", v)):
                collect(layer.role_to_matrix[role], gradient)
            dy = anchor(layer.mlp_anchor)
            gg, gu, _ = exact_mlp_pullback(
                layer.mlp, x_mlp_l, row, pos, dy,
                need_summaries=False, decenter_dc=decenter, resp_prob=w_prob,
            )
            collect(layer.role_to_matrix["gate_proj"], gg)
            collect(layer.role_to_matrix["up_proj"], gu)
        for items in buckets.values():
            if items:
                compress(items)
        return base

    def unified_descent_tri(
        self, batch, cap, e_rel, gate, *, step, cot_rank=UNIFIED_COT_RANK, snap_rank=UNIFIED_SNAP_RANK,
        desc_scale=None, mu_in_map=None,
    ) -> tuple[list, list, list]:
        """Pull back direct and learned cotangents independently, retaining their physical sum for verification."""
        topo = self.topology
        row, pos = batch.response_row, batch.response_pos
        weights = (1.0 / (batch.size * batch.counts[1::2].float()))[row, None]
        decenter = batch.size > 1 and len(row) > 1
        w_prob = weights / weights.sum().clamp_min(1e-12) if decenter else None
        e_work = e_rel - (w_prob * e_rel).sum(0, keepdim=True) if decenter else e_rel

        def weighted_dy(dy):
            if decenter:
                dy = dy - (w_prob * dy).sum(0, keepdim=True)
            return weights * dy

        dy_snap = weighted_dy(rms_norm_vjp(self.final_norm, cap.norm_in_resp, e_work))
        valve = self.valve
        z_open = (e_work @ self.q_top) * torch.where(valve > 1e-4, valve, 0.0)
        has_open_fb = self.fb_steps > 0 and bool(((valve > 1e-4).any() & (z_open.abs().amax() > 1e-12)).item())
        blends_cpu = self.blend.tolist()
        mix = {i: quadrature_weights(blends_cpu[i], has_open_fb) for i in topo.anchor_indices}
        if mu_in_map is None:
            mu_in_map = self._shared_input_means(batch, cap)
        if desc_scale is None:
            desc_scale = gate.new_ones(())
        cut = batch.valid.sum(1) - batch.counts[1::2]
        t = torch.arange(batch.valid.shape[1], device=row.device)
        kv_weight = batch.valid * torch.where(t[None, :] >= cut[:, None] - 1, 1.0, 0.25)
        cos, sin = cap.rotary

        size = len(self.matrices)
        snap_high, cot_high = [None] * size, [None] * size
        channels = ((snap_high, snap_rank, 17), (cot_high, cot_rank, 509))
        buckets = {}

        def compress(channel, items):
            out, rank, seed_offset = channels[channel]
            indices, gradients = zip(*items)
            u, v, _ = batched_lowrank_descent(
                torch.stack(gradients), rank, [step * 997 + i + seed_offset for i in indices],
                fast_sketch=True, independent_seeds=True,
            )
            for i, left, right in zip(indices, u, v, strict=True):
                mu_x = mu_in_map.get(i)
                if mu_x is not None:
                    right = right - (right @ mu_x[:, None]) * mu_x[None, :]
                depth = topo.matrix_layer[i] / max(1, len(topo.layers) - 1)
                taper = 1.0 - 0.30 * max(0.0, (depth - 0.75) / 0.25)
                scale_base = desc_scale * (BASE_LEVERAGE[topo.matrix_role[i]] * taper)
                out[i] = scale_high_rank(rank_k(left, right), scale_base * mix[topo.parent_anchor[i]][channel])
            items.clear()

        def collect(channel, i, gradient):
            m = self.matrices[i]
            gradient.mul_(-gate[m.rows, None]).mul_(gate[None, m.cols])
            items = buckets.setdefault((channel, gradient.shape), [])
            items.append((i, gradient))
            if len(items) >= 8:
                compress(channel, items)

        def anchor(i):
            dys = (dy_snap,)
            if mix[i][1] > 0.0:
                dys += (weighted_dy(z_open @ self.matrices[i].fb.T),)
            x = cap.anchor_inputs[i]
            dtype = torch.bfloat16 if x.is_cuda and x.dtype == torch.bfloat16 else torch.float32
            mu_x = mu_in_map.get(i)
            if decenter and mu_x is not None:
                x = x.float()
                x = x - (x @ mu_x[:, None]) * mu_x[None, :]
            x = x.to(dtype)
            for ch, dy in enumerate(dys):
                collect(ch, i, (dy.to(dtype).T @ x).float())
            return dys

        def at_response_positions(dy):
            field = dy.new_zeros((*batch.valid.shape, dy.shape[-1]))
            field[row, pos] = dy
            return field

        snap_field = at_response_positions(dy_snap)
        for layer in topo.layers:
            dys = anchor(layer.attn_anchor)
            fields = (snap_field,) + tuple(at_response_positions(dy) for dy in dys[1:])
            for ch, (dq, dk, dv, _) in enumerate(exact_attention_pullbacks(
                layer.attn, cap.x_attn[layer.layer_idx], batch.valid, cos, sin, fields, kv_weight,
                need_summaries=False, decenter_dc=decenter,
            )):
                for role, gradient in (("q_proj", dq), ("k_proj", dk), ("v_proj", dv)):
                    collect(ch, layer.role_to_matrix[role], gradient)
            dys = anchor(layer.mlp_anchor)
            for ch, (dg, du, _) in enumerate(exact_mlp_pullbacks(
                layer.mlp, cap.x_mlp[layer.layer_idx], row, pos, dys,
                need_summaries=False, decenter_dc=decenter, resp_prob=w_prob,
            )):
                collect(ch, layer.role_to_matrix["gate_proj"], dg)
                collect(ch, layer.role_to_matrix["up_proj"], du)
        for (ch, _), items in buckets.items():
            if items:
                compress(ch, items)

        enabled = _enabled_factors(cot_high + snap_high)
        cot_high, snap_high = enabled[:size], enabled[size:]
        combined = [_sum_high_ranks(c, s) for c, s in zip(cot_high, snap_high, strict=True)]
        return combined, cot_high, snap_high

    def unified_factors(self, plan, noise, e_rel, batch, rng, cap, *, step):
        probe_n = 3
        topo = self.topology
        anchors = topo.anchor_indices
        gate = plan.aperture.sqrt()
        signs = torch.where(torch.rand((probe_n, len(self.matrices)), device=e_rel.device, generator=rng) > 0.5, 1., -1.)

        # Full 168-matrix KnobFilter Rank-1 engine on Waves 0..2 (preserves no_jacobian's GSM8K/ARC-E/BoolQ gains
        # and keeps KnobFilter.response active across all 168 matrices; Wave 3 slot is zeroed for unified HighRank).
        # Project out shared batch-mean input anisotropy `mu_x` on Waves 0..2 as well as Wave 3 so ALL 4 waves
        # satisfy `(V_w @ mu_x) == 0` identically (preventing context-blind BoolQ Yes-rate prior drift over 5k+ steps).
        mu_in_map = self._shared_input_means(batch, cap)
        cols_p: list[torch.Tensor] = [None] * len(self.matrices)  # type: ignore[list-item]
        for idxs, lin_idx in self._col_buckets:
            c_batch = direction(
                plan.contrast[:probe_n, lin_idx],
                plan.prior_dir[:probe_n, lin_idx],
                None,
                noise[:probe_n, lin_idx],
                gate[:probe_n, lin_idx],
                rms(plan.aperture[:probe_n, lin_idx], dim=-1, keepdim=True),
            )
            for m_i, v_c in zip(idxs, c_batch.unbind(dim=1)):
                mu_x = mu_in_map.get(m_i)
                if mu_x is not None and v_c.shape[1] > 1:
                    target_rms = v_c.square().mean(dim=-1, keepdim=True).sqrt()
                    v_proj = v_c - (v_c @ mu_x[:, None]) * mu_x[None, :]
                    proj_rms = v_proj.square().mean(dim=-1, keepdim=True).sqrt()
                    v_c = torch.where(
                        proj_rms > 1e-4 * target_rms.clamp_min(1e-20),
                        v_proj * (target_rms / proj_rms.clamp_min(1e-20)),
                        torch.zeros_like(v_c),
                    )
                cols_p[m_i] = v_c

        # Batched FP32 QR orthogonalization across shared-input sibling projections: (q,k,v) and (gate,up)
        for roles_sib in (("q_proj", "k_proj", "v_proj"), ("gate_proj", "up_proj")):
            if cols_p[topo.layers[0].role_to_matrix[roles_sib[0]]].shape[1] >= len(roles_sib):
                sib_idx = [[lay.role_to_matrix[r] for r in roles_sib] for lay in topo.layers]
                stacked_c = torch.stack([
                    torch.stack([cols_p[i][w] for i in grp], dim=1)
                    for grp in sib_idx for w in range(probe_n)
                ], dim=0)
                c_norms = rms(stacked_c, dim=1, keepdim=True)
                qc, rc = torch.linalg.qr(stacked_c, mode="reduced")
                sc = torch.where(rc.diagonal(dim1=-2, dim2=-1) < 0, -1., 1.).unsqueeze(1)
                ortho_c = (qc * sc) * (c_norms * math.sqrt(stacked_c.shape[1]))
                ptr = 0
                for grp in sib_idx:
                    mu_sib = mu_in_map.get(grp[0])
                    for w in range(probe_n):
                        for s_i, m_i in enumerate(grp):
                            col_out = ortho_c[ptr, :, s_i]
                            if mu_sib is not None:
                                col_out = col_out - (col_out @ mu_sib) * mu_sib
                            cols_p[m_i][w].copy_(col_out)
                        ptr += 1

        # Batched 3D row probe directions + fused FP32 row QR orthogonalization across width buckets
        calls_active = [c > 0 for c in self.calls]
        calls_mask = torch.tensor(calls_active, device=e_rel.device, dtype=noise.dtype)
        signed_mask = signs * calls_mask[None, :]
        raw_rows: list[torch.Tensor] = [None] * len(self.matrices)  # type: ignore[list-item]
        for idxs, idx_t, lin_idx in self._row_buckets:
            r_batch = direction(
                plan.contrast[:probe_n, lin_idx],
                plan.prior_dir[:probe_n, lin_idx],
                None,
                noise[:probe_n, lin_idx],
                gate[:probe_n, lin_idx],
                rms(plan.aperture[:probe_n, lin_idx], dim=-1, keepdim=True),
            ) * signed_mask[:, idx_t, None]
            st_r = r_batch.transpose(0, 1)  # (N_b, probe_n, d_out)
            if st_r.shape[2] >= probe_n:
                if all(calls_active[i] for i in idxs):
                    qr_q, qr_r = torch.linalg.qr(st_r.transpose(1, 2), mode="reduced")
                    sr = torch.where(qr_r.diagonal(dim1=-2, dim2=-1) < 0, -1., 1.)
                    st_r = (qr_q * sr[:, None]).transpose(1, 2) * st_r.norm(dim=2, keepdim=True)
                else:
                    act_sub = [k_i for k_i, m_i in enumerate(idxs) if calls_active[m_i]]
                    if act_sub:
                        sub_r = st_r[act_sub]
                        qr_q, qr_r = torch.linalg.qr(sub_r.transpose(1, 2), mode="reduced")
                        sr = torch.where(qr_r.diagonal(dim1=-2, dim2=-1) < 0, -1., 1.)
                        ortho_sub = (qr_q * sr[:, None]).transpose(1, 2) * sub_r.norm(dim=2, keepdim=True)
                        st_r = st_r.clone()
                        for sub_k, k_i in enumerate(act_sub):
                            st_r[k_i] = ortho_sub[sub_k]
            for m_i, r_mat in zip(idxs, st_r.unbind(dim=0)):
                raw_rows[m_i] = r_mat

        factors = []
        for a_r, b_c in zip(raw_rows, cols_p, strict=True):
            a_full = noise.new_zeros((4, a_r.shape[1]))
            b_full = noise.new_zeros((4, b_c.shape[1]))
            a_full[:probe_n].copy_(a_r)
            b_full[:probe_n].copy_(b_c)
            factors.append((a_full, b_full))

        directions = [factors[i][0][:probe_n] @ self.matrices[i].fb for i in anchors]
        if self.coev_arch in ("v32", "v33"):
            base, cot, snap = self.unified_descent_tri(
                batch, cap, e_rel, gate[3], step=step, desc_scale=self.desc_amp_scale, mu_in_map=mu_in_map,
            )
            return Waves(factors, base, torch.stack(directions, dim=1), any(c is not None for c in base),
                         probe_indices=anchors, base_high=base, base_cot=cot, base_snap=snap)
        base = self.unified_descent(
            batch, cap, e_rel, gate[3], self.skip_mix, step=step, desc_scale=self.desc_amp_scale, mu_in_map=mu_in_map
        )
        # Keep SOMA's inner trial/verify/calibration strictly gear-free (1.0); apply self.gear ONLY at install/replay!
        return Waves(factors, base, torch.stack(directions, dim=1), True,
                     probe_indices=anchors, has_rank1=None,
                     base_high=base, probe_gear=None)

    def hybrid_factors(
        self,
        plan,
        noise,
        z_rel,
        batch,
        rng,
        layer_cap,
        *,
        step: int,
        mukade: MukadeControllerBridge | None = None,
        day_runner=None,
    ):
        """Centipede-SOMA hybrid factor & wave builder for Proto-A, Proto-B, and Proto-C.

        - Waves 0, 1: Unmixed residual-anchor identification probes (48 o_proj/down_proj matrices only).
        - Wave 2: Closed-form intra-block exact nonlinear pullback wave (120 q/k/v/gate/up matrices, Rank-32).
        - Wave 3: Inter-layer residual anchor wave (48 o_proj/down_proj matrices, Rank-K).
        """
        topo = self.topology
        assert topo is not None
        anchor_set = set(topo.anchor_indices)
        probe_n = 2  # Waves 0 and 1 are pure anchor identification probes

        signs = torch.where(torch.rand((len(noise), len(self.matrices)), device=z_rel.device, generator=rng) > 0.5,
                            1.0, -1.0)
        gate = plan.aperture.sqrt()
        peers = plan.peers.to(z_rel.dtype)
        peers = peers / peers.sum(dim=1, keepdim=True).clamp_min(1)
        resp_counts = batch.counts[1::2].to(z_rel.dtype)
        token_weights = (peers / resp_counts)[:, batch.response_row]
        ex_weights = (1.0 / (batch.size * resp_counts))[batch.response_row, None]
        z_weighted = z_rel * ex_weights

        columns = []
        for m in self.matrices:
            c = m.cols
            columns.append(direction(plan.contrast[:, c], plan.prior_dir[:, c], None, noise[:, c],
                                     gate[:, c], rms(plan.aperture[:, c], dim=1, keepdim=True)))

        # Orthogonalize anchor probe columns across any shared inputs
        for indices in self._shared_groups().values():
            anc_sibs = [i for i in indices if i in anchor_set]
            if len(anc_sibs) > 1 and columns[anc_sibs[0]].shape[1] >= len(anc_sibs):
                for w_idx in range(probe_n):
                    sib = torch.stack([columns[i][w_idx] for i in anc_sibs], dim=1)
                    norms = rms(sib, dim=0)
                    q_sib = orthobasis(sib)
                    for k_idx, i in enumerate(anc_sibs):
                        columns[i][w_idx] = q_sib[:, k_idx] * (norms[k_idx] * math.sqrt(sib.shape[0]))

        projections, correlations = self.input_products(columns, z_weighted, corr_indices=anchor_set)
        valve = self.valve
        active = valve > 1e-4
        has_open = bool(active.any().item()) if self.fb_steps else False
        v_open = valve[active] if has_open else None
        blends = self.blend

        # Total probe energy matching factor so 48 anchors carry the same total stencil signal as 168 matrices
        anchor_probe_boost = math.sqrt(len(self.matrices) / max(1, len(topo.anchor_indices)))

        factors = []
        directions = []
        anchor_raw_uv: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None] = [None] * len(self.matrices)
        tail_summaries: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

        for i, (m, b, p, corr) in enumerate(zip(self.matrices, columns, projections, correlations, strict=True)):
            rows = m.rows
            is_anchor = i in anchor_set
            guide = -(((token_weights * p) @ z_rel) @ m.fb.T) if is_anchor else None
            blend_i = m.fb_blend if is_anchor else None
            a = (self.calls[i] > 0) * signs[:, i, None] * direction(
                plan.contrast[:, rows], plan.prior_dir[:, rows], guide, noise[:, rows],
                gate[:, rows], rms(plan.aperture[:, rows], dim=1, keepdim=True), blend_i,
            )
            if is_anchor:
                if self.calls[i] > 0 and a.shape[1] >= probe_n:
                    row_rms = rms(a[:probe_n], dim=1, keepdim=True)
                    a[:probe_n] = orthobasis(a[:probe_n].T).T * (row_rms * math.sqrt(a.shape[1]))
                a[:probe_n].mul_(anchor_probe_boost)
                # Wave 2 is reserved for inner nonlinear projections -> zero on anchors
                a[2].zero_()
                b[2].zero_()
                directions.append(a[:probe_n] @ m.fb)
                if corr is not None and has_open and self.calls[i] > 0:
                    u_anc = -gate[3, rows, None] * (m.fb[:, active] * v_open[None, :])
                    v_anc = gate[3, None, m.cols] * corr[active, :]
                    amps_anc = u_anc.norm(dim=0) * v_anc.norm(dim=1)
                    order_anc = amps_anc.argsort(descending=True, stable=True)
                    u_anc, v_anc, amps_anc = u_anc[:, order_anc], v_anc[order_anc, :], amps_anc[order_anc]
                    anchor_raw_uv[i] = (u_anc, v_anc, amps_anc)
                    tail_out = F.normalize(self.samples[:, rows].float().mean(0), dim=0, eps=1e-8)
                    pull_dir = F.normalize(u_anc[:, 0], dim=0, eps=1e-8) if u_anc.shape[1] else tail_out
                    tail_summaries[i] = (tail_out, pull_dir)
            else:
                # Inner nonlinear matrix: never perturb during anchor identification probes (Waves 0, 1) or Wave 3
                a[:probe_n].zero_()
                b[:probe_n].zero_()
                a[3].zero_()
                b[3].zero_()
            factors.append((a, b))

        # Exact closed-form intra-block pullbacks -> grouped by shape & compressed via 3 batched FP32 QR calls (zero FP64, zero loop syncs)
        raw_uv = list(anchor_raw_uv)
        blends_cpu = blends.tolist()  # Single GPU->CPU sync for all 168 module trust values
        shape_buckets: dict[tuple[int, int], list[tuple[int, torch.Tensor, int]]] = {}

        if has_open and layer_cap is not None and layer_cap.rotary is not None:
            cos, sin = layer_cap.rotary
            weighted_z = z_weighted[:, active] * v_open[None, :]  # (N_resp, K_open)
            bsz, seqlen = batch.valid.shape

            for spec in topo.layers:
                l_idx = spec.layer_idx
                o_idx = spec.attn_anchor
                d_idx = spec.mlp_anchor

                if blends_cpu[o_idx] > 0.0 and l_idx in layer_cap.x_attn:
                    m_o = self.matrices[o_idx]
                    dy_resp_attn = weighted_z @ m_o.fb[:, active].T
                    dy_attn = dy_resp_attn.new_zeros((bsz, seqlen, dy_resp_attn.shape[-1]))
                    dy_attn[batch.response_row, batch.response_pos] = dy_resp_attn
                    gq, gk, gv, attn_sum = exact_attention_pullback(
                        spec.attn, layer_cap.x_attn[l_idx], batch.valid, cos, sin, dy_attn
                    )
                    del dy_attn, dy_resp_attn
                    for role_name, g_mat in (("q_proj", gq), ("k_proj", gk), ("v_proj", gv)):
                        m_id = spec.role_to_matrix[role_name]
                        m_obj = self.matrices[m_id]
                        desc = -(gate[2, m_obj.rows, None] * g_mat * gate[2, None, m_obj.cols])
                        shape_buckets.setdefault(tuple(desc.shape), []).append((m_id, desc, step * 997 + m_id + 17))
                        tail_summaries[m_id] = attn_sum[role_name]
                    del gq, gk, gv

                if blends_cpu[d_idx] > 0.0 and l_idx in layer_cap.x_mlp:
                    m_d = self.matrices[d_idx]
                    dy_resp_mlp = weighted_z @ m_d.fb[:, active].T
                    gg, gu, mlp_sum = exact_mlp_pullback(
                        spec.mlp, layer_cap.x_mlp[l_idx], batch.response_row, batch.response_pos, dy_resp_mlp
                    )
                    del dy_resp_mlp
                    for role_name, g_mat in (("gate_proj", gg), ("up_proj", gu)):
                        m_id = spec.role_to_matrix[role_name]
                        m_obj = self.matrices[m_id]
                        desc = -(gate[2, m_obj.rows, None] * g_mat * gate[2, None, m_obj.cols])
                        shape_buckets.setdefault(tuple(desc.shape), []).append((m_id, desc, step * 997 + m_id + 17))
                        tail_summaries[m_id] = mlp_sum[role_name]
                    del gg, gu

        has_any_inner = bool(shape_buckets)
        for _shape, items in shape_buckets.items():
            stacked = torch.stack([it[1] for it in items], dim=0)
            seeds = [it[2] for it in items]
            u_b, v_b, a_b = batched_lowrank_descent(stacked, INNER_RANK, seeds)
            del stacked
            for idx_in_b, (m_id, _desc, _s) in enumerate(items):
                raw_uv[m_id] = (u_b[idx_in_b], v_b[idx_in_b], a_b[idx_in_b])
        shape_buckets.clear()

        # Optionally query 757p Mukade controller and blend sign-invariant low-rank credit on-device in FP32
        prelim_policy = None
        if mukade is not None and has_open and (has_any_inner or any(x is not None for x in anchor_raw_uv)):
            dummy_ent = layer_cap.logit_entropy if (layer_cap and layer_cap.logit_entropy is not None) else z_rel.new_tensor(0.5)
            dummy_gap = layer_cap.logit_gap if (layer_cap and layer_cap.logit_gap is not None) else z_rel.new_tensor(0.2)
            static_feats = mukade.build_static_features(
                self.matrices, raw_uv, self.samples, tail_summaries,
                layer_cap.residual if layer_cap is not None else {}, dummy_ent, dummy_gap,
            )
            prelim_policy = mukade.query_policy(static_feats, step)
            _, _, _, _, cred_out = prelim_policy
            if any(mukade.has_credit):
                cred_weights_cpu = (cred_out.sigmoid().mean(dim=-1) * 0.35).tolist()
                for m_id in range(len(self.matrices)):
                    if raw_uv[m_id] is None or not mukade.has_credit[m_id]:
                        continue
                    u_cur, v_cur, _ = raw_uv[m_id]
                    cu, cv = mukade.credit_u[m_id], mukade.credit_v[m_id]
                    w_c = cred_weights_cpu[m_id]
                    # Compute power ratio on device and clamp; pass scalar without multiple syncs
                    ratio = ((u_cur.square().sum() * v_cur.square().sum())
                             / (cu.square().sum() * cv.square().sum()).clamp_min(1e-24)).sqrt().clamp(0.0, 5.0)
                    rel_w = float((w_c * ratio).item())
                    if rel_w > 1e-8:
                        cap_r = self.fb_dim if m_id in anchor_set else INNER_RANK
                        u_b, v_b, amps_b = thin_lowrank_combine(
                            u_cur, v_cur, 1.0, cu, cv, rel_w, max_rank=cap_r, seed=step * 313 + m_id
                        )
                        raw_uv[m_id] = (u_b, v_b, amps_b)

        # Parent-inherited trust blends for all 168 modules (single GPU->CPU sync)
        parent_idx = torch.tensor(topo.parent_anchor, device=z_rel.device, dtype=torch.long)
        parent_blends = blends[parent_idx]
        anchor_blends = blends[list(topo.anchor_indices)]
        has_pos_anc = any(blends_cpu[i] > 0.0 for i in topo.anchor_indices)
        pos_rms = (anchor_blends[anchor_blends > 0.0].square().mean().clamp_min(1e-12).sqrt().clamp_min(0.25)
                   if has_pos_anc else z_rel.new_tensor(1.0))
        base_gains = torch.where(parent_blends > 0.0, (parent_blends / pos_rms).clamp_max(2.0), torch.zeros_like(parent_blends))
        base_gains_cpu = base_gains.tolist()

        def build_wave_lists(
            pose_weights: torch.Tensor | None,
            inner_flags: list[bool] | None,
            anchor_flags: list[bool] | None,
        ):
            h2_list = [None] * len(self.matrices)
            h3_list = [None] * len(self.matrices)
            pending_ids = []
            pending_cands = []
            pending_mod_amp = []

            # Module-level overall Mukade amplitude preserved outside unit-RMS rank_k normalization!
            mod_amps = pose_weights.square().mean(dim=-1).sqrt().clamp(0.25, 1.75) if pose_weights is not None else None

            for m_id, uv_item in enumerate(raw_uv):
                if uv_item is None or base_gains_cpu[m_id] <= 0.0:
                    continue
                if m_id in anchor_set and anchor_flags is not None and not anchor_flags[m_id]:
                    continue
                if m_id not in anchor_set and inner_flags is not None and not inner_flags[m_id]:
                    continue
                u_m, v_m, _ = uv_item
                if pose_weights is not None:
                    u_m, v_m = MukadeControllerBridge.apply_mode_scales(u_m, v_m, pose_weights[m_id])
                pending_ids.append(m_id)
                pending_cands.append(rank_k(u_m, v_m))
                pending_mod_amp.append(mod_amps[m_id] if mod_amps is not None else None)

            if not pending_cands:
                return h2_list, h3_list, False, False

            # Single batched GPU->CPU sync for all candidate enabled flags!
            enabled_flags = torch.stack([c.enabled for c in pending_cands]).tolist()
            ok_inner = False
            ok_anchor = False
            for m_id, cand, m_amp, is_ok in zip(pending_ids, pending_cands, pending_mod_amp, enabled_flags, strict=True):
                if not is_ok:
                    continue
                # No artificial sparse variance boost -> preserves sparse KL reduction while applying Mukade amplitude!
                g = base_gains[m_id] if m_amp is None else (base_gains[m_id] * m_amp).clamp_max(2.5)
                scaled = scale_high_rank(cand, g)
                if m_id in anchor_set:
                    h3_list[m_id] = scaled
                    ok_anchor = True
                else:
                    h2_list[m_id] = scaled
                    ok_inner = True
            return h2_list, h3_list, ok_inner, ok_anchor

        chosen_pose = None
        day_winner = 0
        day_gain = 0.0

        if mukade is None or prelim_policy is None:
            # Proto-A: Pure Hybrid-Jacobian without Mukade controller gating
            high2, high3, ok2, ok3 = build_wave_lists(None, None, None)
        else:
            init_o, drift_o, sigma_o, gate_o, cred_o = prelim_policy
            eligible_list = [(raw_uv[m_i] is not None and base_gains_cpu[m_i] > 0.0) for m_i in range(len(self.matrices))]
            det_pose = (
                mukade.pose_best * 0.50
                + 0.35 * init_o.tanh()
                + 0.15 * drift_o.tanh()
                + cred_o.sigmoid() * mukade.pose_trace
            )
            pose0_weights = (1.0 + 0.60 * det_pose.tanh()).clamp(0.25, 1.85)
            in_flags0, anc_flags0 = mukade.select_sparse_masks(
                gate_o, base_gains, eligible_list, inner_fraction=0.25, anchor_fraction=0.50
            )

            if day_runner is None:
                # Proto-B: Deterministic Mukade 25% sparse gating + outer amplitude modulation + credit trace
                chosen_pose = det_pose
                high2, high3, ok2, ok3 = build_wave_lists(pose0_weights, in_flags0, anc_flags0)
            else:
                # Proto-C: Day-Night 4-pose tournament strictly on inner nonlinear Wave-2 poses
                pose_candidates = [det_pose]
                weight_candidates = [pose0_weights]
                in_flag_list = [in_flags0]
                sig_scale = 0.08 + 0.72 * sigma_o.sigmoid()

                for _p_i in range(3):
                    eps = torch.randn(det_pose.shape, dtype=det_pose.dtype, device=det_pose.device, generator=rng)
                    u_rand = torch.rand(len(self.matrices), device=z_rel.device, generator=rng).clamp(1e-6, 1.0 - 1e-6)
                    gumbel = -(-u_rand.log()).log()
                    cand_pose = (
                        mukade.pose_best * 0.50
                        + 0.25 * init_o.tanh()
                        + 0.15 * drift_o.tanh()
                        + sig_scale * eps
                        + cred_o.sigmoid() * mukade.pose_trace
                    ).clamp(-mukade.LIMIT, mukade.LIMIT)
                    w01 = (1.0 + 0.65 * (cand_pose[:, :2] / 1.25).tanh()).clamp(0.20, 1.90)
                    w2 = (0.80 + 1.25 * (cand_pose[:, 2:3] / 1.25).tanh()).clamp(-0.45, 1.95)
                    cand_w = torch.cat((w01, w2), dim=1)
                    in_f, _ = mukade.select_sparse_masks(
                        gate_o, base_gains, eligible_list, inner_fraction=0.25, anchor_fraction=0.50, gumbel=gumbel
                    )
                    pose_candidates.append(cand_pose)
                    weight_candidates.append(cand_w)
                    in_flag_list.append(in_f)

                _, high3, _, ok3 = build_wave_lists(pose0_weights, in_flags0, anc_flags0)
                inner_candidates = [
                    build_wave_lists(w_c, in_f, None)
                    for w_c, in_f in zip(weight_candidates, in_flag_list, strict=True)
                ]
                if any(b_item[2] for b_item in inner_candidates):
                    day_winner, day_gain = day_runner([b_item[0] for b_item in inner_candidates])
                chosen_pose = pose_candidates[day_winner].clone()
                for anc_i in topo.anchor_indices:
                    chosen_pose[anc_i] = det_pose[anc_i]
                high2, ok2 = inner_candidates[day_winner][0], inner_candidates[day_winner][2]

        extra_high = {}
        active_extra = []
        if ok2:
            for i in topo.inner_indices:
                factors[i][0][2].zero_()
                factors[i][1][2].zero_()
            extra_high[2] = high2
            active_extra.append(2)
        if ok3:
            for i in topo.anchor_indices:
                factors[i][0][3].zero_()
                factors[i][1][3].zero_()
        else:
            high3 = [None] * len(self.matrices)

        # Single batched GPU->CPU sync for rank-1 activity flags across all 168 matrices
        has_rank1 = tuple(torch.stack([factors[i][0].abs().amax() > 0.0 for i in range(len(self.matrices))]).tolist())

        return Waves(
            factors=factors,
            high=high3,
            directions=torch.stack(directions, dim=1),
            high_mode=ok3,
            extra_high=extra_high,
            active_extra_high=tuple(active_extra),
            probe_indices=topo.anchor_indices,
            has_rank1=has_rank1,
            chosen_pose=chosen_pose,
            day_winner=day_winner,
            day_gain=day_gain,
        )

    def calibrate_feedback(self, waves, projections, observed, unit_errors, move):
        calib_indices = list(range(len(self.matrices))) if waves.probe_indices is None else list(waves.probe_indices)
        probe_n = waves.probe_count
        a_norms = torch.stack([waves.factors[i][0][:probe_n].norm(dim=1) for i in calib_indices], dim=1)
        inv_a = torch.where(a_norms > 0, 1.0 / a_norms.clamp_min(1e-8), torch.zeros_like(a_norms))
        tilde_p = projections * a_norms[:, None, :]
        tilde_dirs = waves.directions * inv_a[:, :, None]
        residual_pred = tilde_p @ tilde_dirs
        obs_res = observed
        total = residual_pred
        if self.variant == UNIFIED_VARIANT:
            unit = torch.stack([waves.factors[i][0][:probe_n] * inv_a[:, slot:slot+1]
                                for slot, i in enumerate(calib_indices)], dim=1)
            dx_skip = torch.einsum("ptm,pmd->ptd", tilde_p.float(), unit.float())
            y_skip = rms_norm_jvp(self.final_norm, self.last_norm_in_resp.unsqueeze(0), dx_skip) @ self.q_top
            self.last_norm_in_resp = None
            obs_res = observed - y_skip
            total = y_skip + residual_pred
        align = F.cosine_similarity(total.flatten(), observed.flatten(), dim=0)

        tp64 = tilde_p.double()
        gram = tp64.transpose(1, 2) @ tp64
        diag = gram.diagonal(dim1=-2, dim2=-1)
        n_tok = max(observed.shape[1], 1)
        lam = (diag.sum(dim=-1, keepdim=True) / n_tok).clamp_min(1e-8)
        reg = gram + torch.diag_embed(lam.expand_as(diag))
        chol, info = torch.linalg.cholesky_ex(reg)
        if info.any():
            raise ValueError("Non-SPD projection Gram matrix in calibrate_feedback")
        rhs = tp64.transpose(1, 2) @ torch.cat((obs_res, obs_res - residual_pred), dim=-1).double()
        mid = torch.linalg.solve_triangular(chol, rhs, upper=False)
        sol = torch.linalg.solve_triangular(chol.transpose(-1, -2), mid, upper=True).to(tilde_dirs.dtype)
        d_obs, delta_d = sol.chunk(2, dim=-1)

        pw = diag.to(tilde_dirs.dtype).clamp_min(0.0).sqrt().unsqueeze(-1)
        local = F.cosine_similarity((pw * tilde_dirs).permute(1, 0, 2).flatten(1),
                                    (pw * d_obs).permute(1, 0, 2).flatten(1), dim=1)

        if not torch.isfinite(sol).all():
            raise ValueError("Non-finite feedback calibration solve")
        for slot, m_idx in enumerate(calib_indices):
            m = self.matrices[m_idx]
            a_sub = waves.factors[m_idx][0][:probe_n]
            u_a = a_sub * inv_a[:, slot:slot + 1]
            overlap = (u_a @ u_a.T).abs().sum(dim=1, keepdim=True).clamp_min(1.0)
            m.fb.addmm_((u_a / overlap).T, delta_d[:, slot, :])

        self.feedback_batches += 1
        rate_ema = 1.0 / min(self.feedback_batches, 16)
        chan_rate = rate_ema
        if self.coev_arch in ("v31", "v32", "v33"):
            mux_gain = math.sqrt(len(calib_indices) / max(1, probe_n))
            local = torch.where(local > 0.0, (local * mux_gain).clamp_max(0.85), local)
            rate_ema = 1.0 / min(self.feedback_batches, 64)
        if waves.probe_indices is None:
            self.confidence.lerp_(local, rate_ema)
        else:
            idx_t = torch.tensor(calib_indices, device=self.confidence.device, dtype=torch.long)
            self.confidence[idx_t] = torch.lerp(self.confidence[idx_t], local, rate_ema)
        chan_align = F.cosine_similarity(total.flatten(0, 1), observed.flatten(0, 1), dim=0)
        self.chan_conf.lerp_(chan_align, chan_rate)
        self.fb_steps += probe_n

        z = unit_errors @ self.q_top
        tangent = unit_errors.T @ z - self.q_top @ (z.T @ z)
        q_new = orthobasis(self.q_top + (0.15 / len(unit_errors)) * tangent)
        self.transport(q_new, move)
        return align

    def transport(self, q_new, move):
        overlap = self.q_top.T @ q_new
        decay = torch.exp(-move)
        rotated = self.feedback @ overlap
        self.feedback.copy_(rotated.mul_(decay))
        self.confidence.mul_(decay)
        self.chan_conf.copy_((self.chan_conf @ overlap.square()).mul_(decay))
        self.q_top.copy_(q_new)

    @property
    def valve(self):
        return self.chan_conf.clamp(0.0, 1.0)

    @property
    def pipe_rank(self):
        v = self.valve
        denom = v.square().sum()
        return torch.where(denom > 0, v.sum().square() / denom, v.new_zeros(()))

    def install(self, waves, amplitudes):
        if waves.base_high is not None:
            return self._install_unified(waves, amplitudes)
        scales_cpu = amplitudes.tolist()
        for index, (matrix, (a, b), high) in enumerate(zip(self.matrices, waves.factors, waves.high, strict=True)):
            scales = matrix.scale * amplitudes
            left = a.T * scales
            b_cat = b
            if waves.extra_high:
                for w_idx, high_list in sorted(waves.extra_high.items()):
                    h_cand = high_list[index]
                    if h_cand is not None and scales_cpu[w_idx] != 0.0:
                        left = torch.cat((left, h_cand.u * scales[w_idx]), dim=1)
                        b_cat = torch.cat((b_cat, h_cand.v), dim=0)
            if high is not None and scales_cpu[-1] != 0.0:
                left = torch.cat((left, high.u * scales[-1]), dim=1)
                b_cat = torch.cat((b_cat, high.v), dim=0)
            work = self._master_work(matrix.master)
            if self.master_buffer is not None:
                work.copy_(matrix.master)
            work.addmm_(left, b_cat)
            matrix.parameter.copy_(matrix.native(work))
            if self.master_buffer is not None:
                matrix.master.copy_(work)
            matrix.release_pages()

    def _install_unified(self, waves, amplitudes):
        active = amplitudes.ne(0).tolist()
        if self.coev_arch in ("v31", "v32", "v33"):
            tri = self.coev_arch in ("v32", "v33")
            if tri:
                size = len(self.matrices)
                desc = _enabled_factors((waves.base_cot or [None] * size) + (waves.base_snap or [None] * size)) if active[3] else [None] * (2 * size)
            for i, (m, (a, b), base) in enumerate(zip(self.matrices, waves.factors, waves.base_high, strict=True)):
                scales = m.scale * amplitudes
                exp_pair = None
                if (waves.has_rank1 is None or waves.has_rank1[i]) and any(active[:3]):
                    exp_pair = (a[:3].T * scales[:3], b[:3])
                if tri:
                    cot, snap = desc[i], desc[size + i]
                    pairs = (exp_pair, (cot.u * scales[3], cot.v) if cot is not None else None,
                             (snap.u * scales[3], snap.v) if snap is not None else None)
                    gears = (self.gear, self.gear_cot, self.gear_snap)
                else:
                    pairs = (exp_pair, (base.u * scales[3], base.v) if active[3] and base is not None else None)
                    gears = (self.gear, self.gear_desc)
                if all(p is None for p in pairs):
                    continue
                work = self._master_work(m.master)
                if self.master_buffer is not None:
                    work.copy_(m.master)
                if self.install_observer is not None:
                    if tri:
                        self.install_observer(i, work, pairs, None)
                    else:
                        self.install_observer(i, work, *pairs)
                lefts, rights = [], []
                for pair, gear in zip(pairs, gears, strict=True):
                    if pair is not None:
                        lefts.append(pair[0] * gear[i])
                        rights.append(pair[1])
                left = torch.cat(lefts, dim=1) if len(lefts) > 1 else lefts[0]
                right = torch.cat(rights, dim=0) if len(rights) > 1 else rights[0]
                work.addmm_(left, right)
                m.parameter.copy_(m.native(work))
                if self.master_buffer is not None:
                    m.master.copy_(work)
                m.release_pages()
            return
        for i, (m, (a, b), base) in enumerate(zip(self.matrices, waves.factors, waves.base_high, strict=True)):
            left, right = [], []
            scales = m.scale * amplitudes
            if (waves.has_rank1 is None or waves.has_rank1[i]) and any(active[:3]):
                left.append(a[:3].T * scales[:3])
                right.append(b[:3])
            if active[3]:
                left.append(base.u * scales[3])
                right.append(base.v)
            if not left:
                continue
            left = torch.cat(left, dim=1) if len(left) > 1 else left[0]
            right = torch.cat(right, dim=0) if len(right) > 1 else right[0]
            work = self._master_work(m.master)
            if self.master_buffer is not None:
                work.copy_(m.master)
            if self.install_observer is not None:
                self.install_observer(i, work, left, right)
            work.addmm_(left * self.gear[i], right)
            m.parameter.copy_(m.native(work))
            if self.master_buffer is not None:
                m.master.copy_(work)
            m.release_pages()

    @property
    def blend(self):
        return self.confidence.clamp(0.0, 0.85)
