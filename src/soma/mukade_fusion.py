"""Centipede-SOMA (DWC-v2.1 x FJPT) hybrid Jacobian pullback, 757p gate controller, and Day-Night consolidation."""

from __future__ import annotations

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
import math
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F

from filter import rms


VARIANTS = (
    "baseline_fjpt",
    "proto_a_hybrid_jac",
    "proto_b_mukade_gate",
    "proto_c_day_night",
    "proto_d_coev_unified",
)

ROLES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
ANCHOR_ROLES = ("o_proj", "down_proj")
INNER_RANK = 32
CREDIT_RANK = 8
UNIFIED_RANK = 16
UNIFIED_COT_RANK = 8
UNIFIED_SNAP_RANK = 12
UNIFIED_VARIANT = "proto_d_coev_unified"
BASE_LEVERAGE = dict.fromkeys(ANCHOR_ROLES, 0.32) | dict.fromkeys(ROLES[:3], 0.26) | dict.fromkeys(ROLES[4:6], 0.20)


def _rms_projection(norm, x, tangent):
    x = x.float()
    eps = getattr(norm, "variance_epsilon", getattr(norm, "eps", 1e-6))
    inv = (x.square().mean(-1, keepdim=True) + eps).rsqrt()
    z = x * inv
    return (tangent - z * (tangent * z).mean(-1, keepdim=True)) * inv


def rms_norm_jvp(norm, x, dx):
    return norm.weight.float() * _rms_projection(norm, x, dx.float())


def rms_norm_vjp(norm, x, g):
    return _rms_projection(norm, x, norm.weight.float() * g.float())


@dataclass(frozen=True)
class LayerSpec:
    layer_idx: int
    layer_module: nn.Module
    attn: nn.Module
    mlp: nn.Module
    role_to_matrix: dict[str, int]  # role -> index in Weights.matrices
    attn_anchor: int                # matrix index of o_proj
    mlp_anchor: int                 # matrix index of down_proj


@dataclass(frozen=True)
class Topology:
    layers: tuple[LayerSpec, ...]
    anchor_indices: tuple[int, ...]          # sorted 2*L indices (o_proj, down_proj)
    inner_indices: tuple[int, ...]           # sorted 5*L indices (q, k, v, gate, up)
    matrix_role: tuple[str, ...]             # length M
    matrix_layer: tuple[int, ...]            # length M
    parent_anchor: tuple[int, ...]           # length M (for anchors, points to self)
    anchor_slot: dict[int, int]              # anchor matrix idx -> 0..2L-1


def discover_topology(model: nn.Module, matrices: list) -> Topology:
    backbone = getattr(model, "model", None)
    if backbone is None or not hasattr(backbone, "layers") or not hasattr(backbone, "rotary_emb"):
        raise ValueError("Hybrid Jacobian requires a decoder backbone with .model.layers and .model.rotary_emb")

    param_to_idx = {id(m.parameter): idx for idx, m in enumerate(matrices)}
    layers_list: list[LayerSpec] = []
    anchor_list: list[int] = []
    inner_list: list[int] = []
    role_by_m = [""] * len(matrices)
    layer_by_m = [-1] * len(matrices)
    parent_by_m = [-1] * len(matrices)

    for l_idx, layer in enumerate(backbone.layers):
        attn = layer.self_attn
        mlp = layer.mlp
        rmap: dict[str, int] = {}
        for role in ROLES:
            mod = getattr(attn if role in ROLES[:4] else mlp, role, None)
            if not isinstance(mod, nn.Linear):
                raise ValueError(f"Layer {l_idx} missing standard Linear projection {role}")
            m_idx = param_to_idx.get(id(mod.weight))
            if m_idx is None:
                raise ValueError(f"Layer {l_idx}.{role} not registered in Weights.matrices")
            rmap[role] = m_idx
            role_by_m[m_idx] = role
            layer_by_m[m_idx] = l_idx

        o_idx = rmap["o_proj"]
        d_idx = rmap["down_proj"]
        anchor_list.extend((o_idx, d_idx))
        for role in ("q_proj", "k_proj", "v_proj"):
            m_idx = rmap[role]
            inner_list.append(m_idx)
            parent_by_m[m_idx] = o_idx
        parent_by_m[o_idx] = o_idx
        for role in ("gate_proj", "up_proj"):
            m_idx = rmap[role]
            inner_list.append(m_idx)
            parent_by_m[m_idx] = d_idx
        parent_by_m[d_idx] = d_idx

        layers_list.append(LayerSpec(l_idx, layer, attn, mlp, rmap, o_idx, d_idx))

    if len(anchor_list) + len(inner_list) != len(matrices):
        raise ValueError(
            f"Topology mapped {len(anchor_list) + len(inner_list)} matrices, expected {len(matrices)}"
        )
    anchor_tuple = tuple(sorted(anchor_list))
    inner_tuple = tuple(sorted(inner_list))
    anchor_slot = {m_idx: slot for slot, m_idx in enumerate(anchor_tuple)}
    return Topology(
        layers=tuple(layers_list),
        anchor_indices=anchor_tuple,
        inner_indices=inner_tuple,
        matrix_role=tuple(role_by_m),
        matrix_layer=tuple(layer_by_m),
        parent_anchor=tuple(parent_by_m),
        anchor_slot=anchor_slot,
    )


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    first, second = x.chunk(2, dim=-1)
    return torch.cat((-second, first), dim=-1)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    width = cos.shape[-1]
    while cos.ndim < x.ndim:
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)
    rot, rest = x[..., :width], x[..., width:]
    return torch.cat((rot * cos + rotate_half(rot) * sin, rest), dim=-1)


def pullback_rope(g: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    width = cos.shape[-1]
    while cos.ndim < g.ndim:
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)
    rot, rest = g[..., :width], g[..., width:]
    return torch.cat((rot * cos - rotate_half(rot * sin), rest), dim=-1)


def pullback_rmsnorm(
    dy: torch.Tensor, x_hat: torch.Tensor, rstd: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    g = dy.float() * weight.float()
    return rstd * (g - x_hat * (g * x_hat).mean(dim=-1, keepdim=True))


def silu_prime(x: torch.Tensor) -> torch.Tensor:
    sig = x.sigmoid()
    return sig * (1.0 + x * (1.0 - sig))


def exact_attention_pullback(
    attn: nn.Module,
    x_attn: torch.Tensor,      # (B, T, d_in) float32/bf16
    valid: torch.Tensor,       # (B, T) bool
    cos: torch.Tensor,         # (1 or B, T, head_dim) float32
    sin: torch.Tensor,         # (1 or B, T, head_dim) float32
    dy_out: torch.Tensor,      # (B, T, d_out_o) float32, nonzero only on valid response positions
    pos_weight: torch.Tensor | None = None,
    *,
    need_summaries: bool = True,
    decenter_dc: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, tuple[torch.Tensor, torch.Tensor]]]:
    """Transpose-Jacobian product for a single causal GQA + RoPE cotangent."""
    return exact_attention_pullbacks(attn, x_attn, valid, cos, sin, (dy_out,), pos_weight,
                                     need_summaries=need_summaries, decenter_dc=decenter_dc)[0]


def exact_attention_pullbacks(
    attn: nn.Module,
    x_attn: torch.Tensor,      # (B, T, d_in) float32/bf16
    valid: torch.Tensor,       # (B, T) bool
    cos: torch.Tensor,         # (1 or B, T, head_dim) float32
    sin: torch.Tensor,         # (1 or B, T, head_dim) float32
    cotangents: tuple[torch.Tensor, ...],
    pos_weight: torch.Tensor | None = None,
    *,
    need_summaries: bool = True,
    decenter_dc: bool = False,
) -> list:
    """Reuse projections, masked probabilities and centered inputs across cotangents."""
    bsz, seqlen, _ = x_attn.shape
    head_dim = attn.head_dim
    groups = attn.num_key_value_groups
    kv_heads = attn.k_proj.out_features // head_dim
    q_heads = kv_heads * groups
    if attn.q_proj.out_features != q_heads * head_dim:
        raise ValueError("Incompatible GQA projection dimensions")

    w_dtype = attn.q_proj.weight.dtype
    tc_dtype = torch.bfloat16 if (x_attn.is_cuda and w_dtype == torch.bfloat16) else torch.float32
    x_cast = x_attn.to(w_dtype)
    q_raw = F.linear(x_cast, attn.q_proj.weight)
    k_raw = F.linear(x_cast, attn.k_proj.weight)
    v_raw = F.linear(x_cast, attn.v_proj.weight)

    q = q_raw.to(tc_dtype).view(bsz, seqlen, kv_heads, groups, head_dim).permute(0, 2, 3, 1, 4)
    k = k_raw.to(tc_dtype).view(bsz, seqlen, kv_heads, head_dim).permute(0, 2, 1, 3)
    v = v_raw.to(tc_dtype).view(bsz, seqlen, kv_heads, head_dim).permute(0, 2, 1, 3)

    q_norm = getattr(attn, "q_norm", None)
    k_norm = getattr(attn, "k_norm", None)
    q_hat = q_rstd = k_hat = k_rstd = None
    if q_norm is not None:
        qf = q.float()
        q_eps = float(getattr(q_norm, "eps", getattr(q_norm, "variance_epsilon", 1e-6)))
        q_rstd = torch.rsqrt(qf.square().mean(dim=-1, keepdim=True) + q_eps)
        q_hat = qf * q_rstd
        q = (q_hat * q_norm.weight.float()).to(tc_dtype)
    if k_norm is not None:
        kf = k.float()
        k_eps = float(getattr(k_norm, "eps", getattr(k_norm, "variance_epsilon", 1e-6)))
        k_rstd = torch.rsqrt(kf.square().mean(dim=-1, keepdim=True) + k_eps)
        k_hat = kf * k_rstd
        k = (k_hat * k_norm.weight.float()).to(tc_dtype)

    cos_c, sin_c = cos.to(tc_dtype), sin.to(tc_dtype)
    q_rot = apply_rope(q, cos_c, sin_c)
    k_rot = apply_rope(k, cos_c, sin_c)

    scale = float(getattr(attn, "scaling", 1.0 / math.sqrt(head_dim)))
    # Keep softmax & centered score difference in exact FP32; run heavy contractions on Tensor Cores!
    scores = torch.einsum("bhgtd,bhsd->bhgts", q_rot, k_rot).float() * scale
    causal = torch.tril(torch.ones((seqlen, seqlen), dtype=torch.bool, device=x_attn.device))
    mask = causal[None, None, None, :, :] & valid[:, None, None, None, :] & valid[:, None, None, :, None]
    scores = scores.masked_fill(~mask, -1e30)
    probs = scores.softmax(dim=-1) * valid[:, None, None, :, None].float()

    probs_tc = probs.to(tc_dtype)
    v_mask = valid.unsqueeze(-1).to(tc_dtype)
    x_valid = (x_attn.to(tc_dtype) * v_mask).reshape(-1, x_attn.shape[-1])
    if pos_weight is not None:
        v_mask_kv = v_mask * pos_weight.unsqueeze(-1).to(tc_dtype)
    else:
        v_mask_kv = v_mask
    if decenter_dc:
        vf = valid.reshape(-1, 1).float()
        vf_sum = vf.sum().clamp_min(1.0)
        x_f = x_valid.float()
        mu_x = F.normalize(x_f.sum(dim=0), dim=0, eps=1e-8)
        x_valid = (x_f - ((x_f @ mu_x[:, None]) * mu_x[None, :]) * vf).to(tc_dtype)
        vk_f = v_mask_kv.reshape(-1, 1).float()
        vk_sum = vk_f.sum().clamp_min(1e-12)

    gradients = []
    for dy_out in cotangents:
        d_pre_o = (dy_out.to(w_dtype) @ attn.o_proj.weight).to(tc_dtype)
        d_o = d_pre_o.view(bsz, seqlen, kv_heads, groups, head_dim).permute(0, 2, 3, 1, 4)

        d_v = torch.einsum("bhgts,bhgtd->bhsd", probs_tc, d_o)
        val_score = torch.einsum("bhgtd,bhsd->bhgts", d_o, v).float()
        weighted_sum = (probs * val_score).sum(dim=-1, keepdim=True)
        d_scores = (probs * (val_score - weighted_sum) * scale).to(tc_dtype)

        d_q_rot = torch.einsum("bhgts,bhsd->bhgtd", d_scores, k_rot)
        d_k_rot = torch.einsum("bhgts,bhgtd->bhsd", d_scores, q_rot)

        d_q_pre = pullback_rope(d_q_rot, cos_c, sin_c)
        d_k_pre = pullback_rope(d_k_rot, cos_c, sin_c)
        if q_norm is not None and q_hat is not None and q_rstd is not None:
            d_q_pre = pullback_rmsnorm(d_q_pre, q_hat, q_rstd, q_norm.weight).to(tc_dtype)
        if k_norm is not None and k_hat is not None and k_rstd is not None:
            d_k_pre = pullback_rmsnorm(d_k_pre, k_hat, k_rstd, k_norm.weight).to(tc_dtype)
        d_q = d_q_pre.permute(0, 3, 1, 2, 4).reshape(bsz, seqlen, q_heads * head_dim)
        d_k = d_k_pre.permute(0, 2, 1, 3).reshape(bsz, seqlen, kv_heads * head_dim)
        d_v_flat = d_v.permute(0, 2, 1, 3).reshape(bsz, seqlen, kv_heads * head_dim)

        dq_flat = (d_q * v_mask).reshape(-1, d_q.shape[-1])
        dk_flat = (d_k * v_mask_kv).reshape(-1, d_k.shape[-1])
        dv_flat = (d_v_flat * v_mask_kv).reshape(-1, d_v_flat.shape[-1])

        if decenter_dc:
            dq_f = dq_flat.float()
            dq_flat = (dq_f - vf * (dq_f.sum(dim=0, keepdim=True) / vf_sum)).to(tc_dtype)
            dk_f = dk_flat.float()
            dv_f = dv_flat.float()
            dk_flat = (dk_f - vk_f * (dk_f.sum(dim=0, keepdim=True) / vk_sum)).to(tc_dtype)
            dv_flat = (dv_f - vk_f * (dv_f.sum(dim=0, keepdim=True) / vk_sum)).to(tc_dtype)

        grad_q = (dq_flat.T @ x_valid).float()
        grad_k = (dk_flat.T @ x_valid).float()
        grad_v = (dv_flat.T @ x_valid).float()

        if not need_summaries:
            gradients.append((grad_q, grad_k, grad_v, {}))
            continue

        vm_f = v_mask_kv.float()
        summaries = {
            "q_proj": (F.normalize((q_raw.float() * vm_f).sum((0, 1)), dim=0, eps=1e-8),
                       F.normalize(-dq_flat.float().sum(0), dim=0, eps=1e-8)),
            "k_proj": (F.normalize((k_raw.float() * vm_f).sum((0, 1)), dim=0, eps=1e-8),
                       F.normalize(-dk_flat.float().sum(0), dim=0, eps=1e-8)),
            "v_proj": (F.normalize((v_raw.float() * vm_f).sum((0, 1)), dim=0, eps=1e-8),
                       F.normalize(-dv_flat.float().sum(0), dim=0, eps=1e-8)),
        }
        gradients.append((grad_q, grad_k, grad_v, summaries))
    return gradients


def exact_mlp_pullback(
    mlp: nn.Module,
    x_mlp: torch.Tensor,       # (B, T, d_in) or pre-sliced (N_resp, d_in)
    resp_row: torch.Tensor,    # (N_resp,)
    resp_pos: torch.Tensor,    # (N_resp,)
    dy_resp: torch.Tensor,     # (N_resp, d_out_down) float32
    *,
    need_summaries: bool = True,
    decenter_dc: bool = False,
    resp_prob: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, tuple[torch.Tensor, torch.Tensor]]]:
    """Pointwise transpose-Jacobian product for one response-token SwiGLU cotangent."""
    return exact_mlp_pullbacks(mlp, x_mlp, resp_row, resp_pos, (dy_resp,), need_summaries=need_summaries,
                               decenter_dc=decenter_dc, resp_prob=resp_prob)[0]


def exact_mlp_pullbacks(
    mlp: nn.Module,
    x_mlp: torch.Tensor,       # (B, T, d_in) or pre-sliced (N_resp, d_in)
    resp_row: torch.Tensor,    # (N_resp,)
    resp_pos: torch.Tensor,    # (N_resp,)
    cotangents: tuple[torch.Tensor, ...],
    *,
    need_summaries: bool = True,
    decenter_dc: bool = False,
    resp_prob: torch.Tensor | None = None,
) -> list:
    """Share gate, up, SiLU and centered response inputs for all reverse products."""
    w_dtype = mlp.gate_proj.weight.dtype
    tc_dtype = torch.bfloat16 if (x_mlp.is_cuda and w_dtype == torch.bfloat16) else torch.float32
    x_resp = x_mlp if x_mlp.ndim == 2 else x_mlp[resp_row, resp_pos]
    x_cast = x_resp.to(w_dtype)

    gate = F.linear(x_cast, mlp.gate_proj.weight).float()
    up = F.linear(x_cast, mlp.up_proj.weight).float()

    silu_gate = F.silu(gate)
    gate_slope = up * silu_prime(gate)
    if decenter_dc:
        xr_f = x_resp.float()
        mean_x = xr_f.mean(dim=0) if resp_prob is None else (resp_prob * xr_f).sum(dim=0)
        mu_x = F.normalize(mean_x, dim=0, eps=1e-8)
        x_tc = (xr_f - (xr_f @ mu_x[:, None]) * mu_x[None, :]).to(tc_dtype)
    else:
        x_tc = x_resp.to(tc_dtype)

    gradients = []
    for dy_resp in cotangents:
        d_mid = (dy_resp.to(w_dtype) @ mlp.down_proj.weight).float()
        d_up = d_mid * silu_gate
        d_gate = d_mid * gate_slope
        if decenter_dc:
            if resp_prob is not None:
                d_gate = d_gate - resp_prob * d_gate.sum(dim=0, keepdim=True)
                d_up = d_up - resp_prob * d_up.sum(dim=0, keepdim=True)
            else:
                d_gate = d_gate - d_gate.mean(dim=0, keepdim=True)
                d_up = d_up - d_up.mean(dim=0, keepdim=True)
        grad_gate = (d_gate.to(tc_dtype).T @ x_tc).float()
        grad_up = (d_up.to(tc_dtype).T @ x_tc).float()

        if not need_summaries:
            gradients.append((grad_gate, grad_up, {}))
            continue

        summaries = {
            "gate_proj": (F.normalize(gate.mean(0), dim=0, eps=1e-8),
                          F.normalize(-d_gate.mean(0), dim=0, eps=1e-8)),
            "up_proj": (F.normalize(up.mean(0), dim=0, eps=1e-8),
                        F.normalize(-d_up.mean(0), dim=0, eps=1e-8)),
        }
        gradients.append((grad_gate, grad_up, summaries))
    return gradients


def _qr_ortho_fp32(cols: torch.Tensor) -> torch.Tensor:
    """Pure FP32 sign-stabilized QR orthonormalization (works on 2D (M, R) or 3D batched (B, M, R), zero CPU sync)."""
    peak = cols.abs().amax(dim=(-2, -1), keepdim=True).clamp_min(1e-30)
    q, r_mat = torch.linalg.qr((cols / peak).to(torch.float32), mode="reduced")
    diag = torch.diagonal(r_mat, dim1=-2, dim2=-1)
    signs = torch.where(diag < 0.0, -1.0, 1.0).unsqueeze(-2)
    return q * signs


def batched_lowrank_descent(
    descent_mats: torch.Tensor,  # (N_batch, d_out, d_in) float32
    rank: int,
    seeds: list[int],
    *,
    fast_sketch: bool = False,
    independent_seeds: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Batched pure-FP32 2-iteration subspace range finder with ZERO CPU-GPU syncs and ZERO FP64 ops."""
    n_b, d_out, d_in = descent_mats.shape
    r = min(rank, d_out, d_in)
    device = descent_mats.device
    if fast_sketch and len(seeds) > 1 and not independent_seeds:
        gen = torch.Generator(device=device).manual_seed(seeds[0])
        omega = torch.randn((n_b, d_in, r), device=device, dtype=torch.float32, generator=gen)
    else:
        omegas = []
        for s in seeds:
            gen = torch.Generator(device=device).manual_seed(s)
            omegas.append(torch.randn((d_in, r), device=device, dtype=torch.float32, generator=gen))
        omega = torch.stack(omegas, dim=0)  # (N_batch, d_in, r)

    if fast_sketch and descent_mats.is_cuda:
        dm_tc = descent_mats.to(torch.bfloat16)
        y1 = torch.bmm(dm_tc, omega.to(torch.bfloat16)).float()
    else:
        dm_tc = None
        y1 = torch.bmm(descent_mats, omega)  # (N_batch, d_out, r)
    non_empty = (y1.abs().amax(dim=(-2, -1), keepdim=True) >= 1e-30).to(torch.float32)
    safe_y1 = torch.where(non_empty > 0, y1, omega[:, :d_out, :] if d_out <= d_in else F.pad(omega, (0, 0, 0, d_out - d_in)))
    q1 = _qr_ortho_fp32(safe_y1)
    if dm_tc is not None:
        z1 = torch.bmm(dm_tc.transpose(1, 2), q1.to(torch.bfloat16)).float()
    else:
        z1 = torch.bmm(descent_mats.transpose(1, 2), q1)
    safe_z1 = torch.where(non_empty > 0, z1, omega)
    p1 = _qr_ortho_fp32(safe_z1)                      # (N_batch, d_in, r)
    if dm_tc is not None:
        u_raw = torch.bmm(dm_tc, p1.to(torch.bfloat16)).float() * non_empty
    else:
        u_raw = torch.bmm(descent_mats, p1) * non_empty   # (N_batch, d_out, r)

    amps = u_raw.norm(dim=1)                          # (N_batch, r)
    order = amps.argsort(dim=-1, descending=True, stable=True)
    u_sorted = torch.gather(u_raw, 2, order.unsqueeze(1).expand(-1, d_out, -1))
    p_sorted = torch.gather(p1, 2, order.unsqueeze(1).expand(-1, d_in, -1))
    amps_sorted = torch.gather(amps, 1, order)
    return u_sorted, p_sorted.transpose(1, 2).contiguous(), amps_sorted * non_empty.squeeze(-1).squeeze(-1)[:, None]


def deterministic_lowrank_descent(
    descent_mat: torch.Tensor,
    rank: int,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    u_b, v_b, a_b = batched_lowrank_descent(descent_mat.unsqueeze(0), rank, [seed])
    return u_b[0], v_b[0], a_b[0]


def thin_lowrank_combine(
    u1: torch.Tensor,
    v1: torch.Tensor,
    w1: float,
    u2: torch.Tensor,
    v2: torch.Tensor,
    w2: float,
    max_rank: int,
    seed: int = 20261203,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Device-native pure-FP32 rank-truncated sum of (w1 * u1 @ v1 + w2 * u2 @ v2).

    Zero CPU-GPU transfers, zero FP64 ops, completely invariant to basis sign flips (-u, -v),
    and free of factor cross-terms.
    """
    device = u1.device
    parts_u, parts_v = [], []
    if w1 > 0.0 and u1.shape[1] > 0:
        s1 = math.sqrt(w1)
        parts_u.append(u1.to(torch.float32) * s1)
        parts_v.append(v1.to(torch.float32) * s1)
    if w2 > 0.0 and u2.shape[1] > 0:
        s2 = math.sqrt(w2)
        parts_u.append(u2.to(torch.float32) * s2)
        parts_v.append(v2.to(torch.float32) * s2)
    if not parts_u:
        r0 = min(max_rank, u1.shape[0], v1.shape[1])
        return (
            torch.zeros((u1.shape[0], r0), device=device, dtype=torch.float32),
            torch.zeros((r0, v1.shape[1]), device=device, dtype=torch.float32),
            torch.zeros((r0,), device=device, dtype=torch.float32),
        )

    u_cat = torch.cat(parts_u, dim=1)   # (d_out, R_sum)
    v_cat = torch.cat(parts_v, dim=0)   # (R_sum, d_in)
    u_peak = u_cat.abs().amax().clamp_min(1e-30)
    v_peak = v_cat.abs().amax().clamp_min(1e-30)
    qu, ru = torch.linalg.qr(u_cat / u_peak, mode="reduced")
    qv, rv = torch.linalg.qr((v_cat / v_peak).T, mode="reduced")

    # Small (R_sum x R_sum) core matrix; depends ONLY on the product u_cat @ v_cat -> 100% sign-flip invariant!
    core = (ru @ rv.T) * (u_peak * v_peak)
    keep = min(max_rank, core.shape[0], core.shape[1])
    if core.shape[0] <= keep and core.shape[1] <= keep:
        u_core, v_core = core, torch.eye(core.shape[1], device=device, dtype=torch.float32)
        amps = u_core.norm(dim=0)
        order = amps.argsort(descending=True, stable=True)
        u_core, v_core, amps = u_core[:, order], v_core[order, :], amps[order]
    else:
        u_core, v_core, amps = deterministic_lowrank_descent(core, keep, seed=seed)

    # Split singular norm evenly across U and V for well-conditioned factors
    col_n = u_core.norm(dim=0).clamp_min(1e-30)
    sqrt_n = col_n.sqrt()
    u_bal = (u_core / col_n[None, :]) * sqrt_n[None, :]
    v_bal = v_core * sqrt_n[:, None]
    return qu @ u_bal, v_bal @ qv.T, amps


class LayerInputCapture:
    """Lightweight temporary capture of per-layer x_attn, x_mlp, residual, and rotary (cos, sin) during Propose."""

    def __init__(self, *, unified=False):
        self.unified = unified
        self.norm_in_resp = None
        self.anchor_inputs = {}
        self.x_attn: dict[int, torch.Tensor] = {}
        self.x_mlp: dict[int, torch.Tensor] = {}
        self.residual: dict[int, torch.Tensor] = {}
        self.rotary: tuple[torch.Tensor, torch.Tensor] | None = None
        self.logit_entropy: torch.Tensor | None = None
        self.logit_gap: torch.Tensor | None = None

    def clear(self):
        self.norm_in_resp = None
        self.anchor_inputs.clear()
        self.x_attn.clear()
        self.x_mlp.clear()
        self.residual.clear()
        self.rotary = None
        self.logit_entropy = None
        self.logit_gap = None

    @contextmanager
    def record(self, model: nn.Module, topology: Topology, batch):
        self.clear()
        backbone = model.model

        def on_rotary(_, _args, out):
            self.rotary = (out[0].detach(), out[1].detach())

        def on_layer_pre(l_idx: int):
            def hook(_, args, kwargs):
                x = args[0] if args else kwargs["hidden_states"]
                v = batch.valid.unsqueeze(-1).to(x.dtype)
                res = (x * v).float().sum((0, 1))
                self.residual[l_idx] = F.normalize(res, dim=0, eps=1e-8)
            return hook

        def on_mlp_resp_in(l_idx: int):
            def hook(_, args):
                x = args[0].reshape(*batch.valid.shape, -1)
                self.x_mlp[l_idx] = x[batch.response_row, batch.response_pos].detach().to(
                    torch.bfloat16 if x.is_cuda else torch.float32
                )
            return hook

        def on_proj_in(store: dict[int, torch.Tensor], l_idx: int):
            def hook(_, args):
                x = args[0].reshape(*batch.valid.shape, -1)
                store[l_idx] = x.detach().to(torch.bfloat16 if x.is_cuda else torch.float32)
            return hook

        def capture_norm(_, args):
            x = args[0].reshape(*batch.valid.shape, -1)
            self.norm_in_resp = x[batch.response_row, batch.response_pos].detach()

        def capture_anchor(index):
            def hook(_, args):
                x = args[0].reshape(*batch.valid.shape, -1)
                self.anchor_inputs[index] = x[batch.response_row, batch.response_pos].detach()
            return hook

        with ExitStack() as stack:
            stack.callback(backbone.rotary_emb.register_forward_hook(on_rotary).remove)
            if self.unified:
                stack.callback(backbone.norm.register_forward_pre_hook(capture_norm).remove)
            for spec in topology.layers:
                l_idx = spec.layer_idx
                if self.unified:
                    for mod, index in ((spec.attn.o_proj, spec.attn_anchor), (spec.mlp.down_proj, spec.mlp_anchor)):
                        stack.callback(mod.register_forward_pre_hook(capture_anchor(index)).remove)
                else:
                    stack.callback(spec.layer_module.register_forward_pre_hook(on_layer_pre(l_idx), with_kwargs=True).remove)
                stack.callback(spec.attn.q_proj.register_forward_pre_hook(on_proj_in(self.x_attn, l_idx)).remove)
                if self.unified:
                    stack.callback(spec.mlp.gate_proj.register_forward_pre_hook(on_mlp_resp_in(l_idx)).remove)
                else:
                    stack.callback(spec.mlp.gate_proj.register_forward_pre_hook(on_proj_in(self.x_mlp, l_idx)).remove)
            yield self


class MukadeControllerBridge:
    """757-parameter trained DWC-v2.1 multiplicative policy + directional credit trace + Day-Night tournament."""

    FEATURES = 16
    DYNAMIC = 4
    HIDDEN = 16
    OUTPUT = 5
    MODES = 3
    LIMIT = 2.5
    SHAPES = (
        (FEATURES + DYNAMIC, HIDDEN), (1, HIDDEN),
        (FEATURES + DYNAMIC, HIDDEN), (1, HIDDEN),
        (HIDDEN, OUTPUT), (1, OUTPUT),
    )
    SIZES = tuple(math.prod(s) for s in SHAPES)
    NUM_PARAMS = sum(SIZES)  # 757

    def __init__(self, theta_path: Path, matrices: list, topology: Topology, device: torch.device):
        payload = torch.load(theta_path, map_location="cpu", weights_only=True)
        theta = payload["theta"] if isinstance(payload, dict) else payload
        if theta.shape != (self.NUM_PARAMS,):
            raise ValueError(f"Expected 757-param DWC-v2.1 controller, got {tuple(theta.shape)}")
        self.theta = theta.to(device=device, dtype=torch.float32)
        self.num_modules = len(matrices)
        self.topology = topology
        self.device = device

        self.pose_best = torch.zeros((self.num_modules, self.MODES), device=device, dtype=torch.float32)
        self.pose_trace = torch.zeros((self.num_modules, self.MODES), device=device, dtype=torch.float32)
        self.last_gain = torch.zeros((), device=device, dtype=torch.float32)
        self.credit_u = [
            torch.zeros((m.rows.stop - m.rows.start, min(CREDIT_RANK, m.rows.stop - m.rows.start, m.cols.stop - m.cols.start)),
                        device=device, dtype=torch.float32)
            for m in matrices
        ]
        self.credit_v = [
            torch.zeros((min(CREDIT_RANK, m.rows.stop - m.rows.start, m.cols.stop - m.cols.start), m.cols.stop - m.cols.start),
                        device=device, dtype=torch.float32)
            for m in matrices
        ]
        self.has_credit = [False] * self.num_modules

    def unpack_theta(self, theta: torch.Tensor | None = None):
        t = self.theta if theta is None else theta
        return tuple(
            b.reshape(-1, *shape)
            for b, shape in zip(t.reshape(-1, self.NUM_PARAMS).split(self.SIZES, 1), self.SHAPES)
        )

    def policy_forward(self, features: torch.Tensor, dynamic: torch.Tensor, weights=None):
        if weights is None:
            weights = self.unpack_theta()
        x = torch.cat((features, dynamic), dim=-1)
        inputs = x.flatten(1, 2)
        w_u, b_u, w_v, b_v, w_o, b_o = weights
        hidden = (inputs.bmm(w_u) + b_u).tanh() * (inputs.bmm(w_v) + b_v).tanh()
        return (hidden.bmm(w_o) + b_o).reshape(*x.shape[:3], -1).unbind(-1)

    @staticmethod
    def split_three_modes(u: torch.Tensor, v: torch.Tensor) -> tuple[slice, slice, slice]:
        r = u.shape[1]
        if r >= 3:
            return slice(0, 1), slice(1, 2), slice(2, r)
        if r == 2:
            return slice(0, 1), slice(1, 2), slice(1, 2)
        return slice(0, 1), slice(0, 1), slice(0, 1)

    @staticmethod
    def apply_mode_scales(u: torch.Tensor, v: torch.Tensor, mode_weights: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Modulate relative 3-mode balance inside rank_k; overall module amplitude is applied outside rank_k."""
        r = u.shape[1]
        scales = u.new_ones(r)
        s0, s1, s2 = MukadeControllerBridge.split_three_modes(u, v)
        scales[s0] = mode_weights[0]
        if r >= 2:
            scales[s1] = mode_weights[1]
        if r >= 3:
            scales[s2] = mode_weights[2]
        signs = torch.where(scales >= 0.0, 1.0, -1.0)
        mag_sqrt = scales.abs().clamp_min(1e-8).sqrt()
        return u * (signs * mag_sqrt)[None, :], v * mag_sqrt[:, None]

    def build_static_features(
        self,
        matrices: list,
        raw_uv: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None],
        input_means: torch.Tensor,
        tail_summaries: dict[int, tuple[torch.Tensor, torch.Tensor]],
        residual_dirs: dict[int, torch.Tensor],
        entropy: torch.Tensor,
        gap: torch.Tensor,
    ) -> torch.Tensor:
        num_layers = len(self.topology.layers)
        feats = []
        ent_val = entropy.clamp(0.0, 1.0)
        gap_val = gap.clamp(-1.0, 1.0)
        axis_ids = self.theta.new_tensor((-1.0, 0.0, 1.0))

        for m_idx, m in enumerate(matrices):
            role = self.topology.matrix_role[m_idx]
            role_id = ROLES.index(role)
            l_idx = self.topology.matrix_layer[m_idx]
            depth = 2.0 * l_idx / max(1, num_layers - 1) - 1.0

            role_oh = self.theta.new_zeros((self.MODES, len(ROLES)))
            role_oh[:, role_id] = 1.0

            x_mean = input_means[:, m.cols].float()
            x_rms_total = x_mean.square().mean().sqrt().clamp_min(1e-6)
            tail_out, pull_dir = tail_summaries.get(
                m_idx,
                (
                    F.normalize(input_means[:, m.rows].float().mean(0), dim=0, eps=1e-8),
                    self.theta.new_zeros(m.rows.stop - m.rows.start),
                ),
            )
            res_dir = residual_dirs.get(l_idx, self.theta.new_zeros(tail_out.shape[0]))
            if res_dir.shape[0] != tail_out.shape[0]:
                res_align = self.theta.new_zeros(self.MODES)
            else:
                res_align = (tail_out @ res_dir).clamp(-1.0, 1.0).expand(self.MODES)

            uv_entry = raw_uv[m_idx]
            if uv_entry is None or uv_entry[0].shape[1] == 0:
                in_rms_feat = self.theta.new_zeros(self.MODES)
                amp_feat = self.theta.new_zeros(self.MODES)
                out_cos = self.theta.new_zeros(self.MODES)
            else:
                u_mat, v_mat, amps = uv_entry
                s0, s1, s2 = self.split_three_modes(u_mat, v_mat)
                v_modes = torch.stack((
                    F.normalize(v_mat[s0].mean(0), dim=0, eps=1e-8),
                    F.normalize(v_mat[s1].mean(0), dim=0, eps=1e-8),
                    F.normalize(v_mat[s2].mean(0), dim=0, eps=1e-8),
                ), dim=1)
                u_modes = torch.stack((
                    F.normalize(u_mat[:, s0].mean(1), dim=0, eps=1e-8),
                    F.normalize(u_mat[:, s1].mean(1), dim=0, eps=1e-8),
                    F.normalize(u_mat[:, s2].mean(1), dim=0, eps=1e-8),
                ), dim=1)
                proj_rms = (x_mean @ v_modes).square().mean(0).sqrt() / x_rms_total
                in_rms_feat = proj_rms.log1p().tanh()
                mode_amps = torch.stack((amps[s0].mean(), amps[s1].mean(), amps[s2].mean()))
                amp_scale = m.scale.float().clamp_min(1e-6) * math.sqrt(m.cols.stop - m.cols.start)
                amp_feat = (mode_amps / amp_scale).log1p().tanh()
                out_cos = (tail_out @ u_modes).clamp(-1.0, 1.0)

            pull_cos = (tail_out @ pull_dir).clamp(-1.0, 1.0).expand(self.MODES)
            static = torch.stack((
                self.theta.new_full((self.MODES,), depth),
                axis_ids,
                in_rms_feat,
                amp_feat,
                out_cos,
                pull_cos,
                res_align,
                ent_val.expand(self.MODES),
                gap_val.expand(self.MODES),
            ), dim=1)
            feats.append(torch.cat((role_oh, static), dim=1))
        return torch.stack(feats, dim=0)

    def query_policy(self, features: torch.Tensor, step: int) -> tuple[torch.Tensor, ...]:
        prog = step / (step + 100.0)
        dynamic = torch.stack((
            (self.pose_best / self.LIMIT).clamp(-1.0, 1.0),
            self.pose_trace.clamp(-2.0, 2.0),
            (self.last_gain / 0.05).tanh().expand_as(self.pose_best),
            torch.full_like(self.pose_best, prog),
        ), dim=-1)
        outputs = self.policy_forward(features.unsqueeze(0), dynamic.unsqueeze(0))
        return tuple(o.squeeze(0) for o in outputs)

    def select_sparse_masks(
        self,
        gate_out: torch.Tensor,
        parent_gains: torch.Tensor,
        eligible_list: list[bool],
        inner_fraction: float = 0.25,
        anchor_fraction: float = 0.50,
        gumbel: torch.Tensor | None = None,
    ) -> tuple[list[bool], list[bool]]:
        """Select top-25% eligible inner + top-50% eligible anchor modules with a single GPU->CPU sync."""
        eligible_mask = torch.tensor(eligible_list, device=self.device, dtype=torch.bool)
        priority = gate_out.mean(-1) + 0.75 * self.pose_trace.abs().amax(-1) + 0.50 * parent_gains
        if gumbel is not None:
            priority = priority + 0.25 * gumbel
        priority = priority.masked_fill(~eligible_mask, -1e30)

        inner_idx = torch.tensor(self.topology.inner_indices, device=self.device, dtype=torch.long)
        anchor_idx = torch.tensor(self.topology.anchor_indices, device=self.device, dtype=torch.long)

        elig_inner = sum(eligible_list[i] for i in self.topology.inner_indices)
        elig_anchor = sum(eligible_list[i] for i in self.topology.anchor_indices)
        k_inner = min(elig_inner, max(1, round(inner_fraction * len(self.topology.inner_indices))))
        k_anchor = min(elig_anchor, max(1, round(anchor_fraction * len(self.topology.anchor_indices))))

        inner_flags = [False] * self.num_modules
        anchor_flags = [False] * self.num_modules
        selected_tensors = []
        if k_inner > 0:
            selected_tensors.append(inner_idx[priority[inner_idx].argsort(descending=True, stable=True)[:k_inner]])
        if k_anchor > 0:
            selected_tensors.append(anchor_idx[priority[anchor_idx].argsort(descending=True, stable=True)[:k_anchor]])
        if selected_tensors:
            flat_sel = torch.cat(selected_tensors).tolist()  # Single GPU->CPU sync!
            for idx in flat_sel[:k_inner]:
                inner_flags[idx] = True
            for idx in flat_sel[k_inner:]:
                anchor_flags[idx] = True
        return inner_flags, anchor_flags

    def update_credit(
        self,
        waves,
        co: torch.Tensor,
        chosen_pose: torch.Tensor,
        day_gain: float = 0.0,
    ):
        co_list = co.tolist()
        c_inner = float(co_list[2]) if len(co_list) > 2 else 0.0
        c_anchor = float(co_list[3]) if len(co_list) > 3 else 0.0
        self.last_gain.fill_(0.5 * (c_inner + c_anchor))

        inner_set = set(self.topology.inner_indices)
        high2 = waves.extra_high.get(2)
        high3 = waves.high

        for m_idx in range(self.num_modules):
            is_inner = m_idx in inner_set
            c_val = c_inner if is_inner else c_anchor
            cand = (high2[m_idx] if high2 is not None else None) if is_inner else high3[m_idx]
            if cand is None:
                self.pose_trace[m_idx].mul_(0.90)
                continue

            consistency = 1.0
            if is_inner and day_gain > 0.0:
                consistency = 1.25 if c_val > 0.0 else 0.50

            signed_reward = math.tanh(c_val / 0.025) * consistency
            delta_pose = chosen_pose[m_idx] - self.pose_best[m_idx]
            self.pose_trace[m_idx].mul_(0.80).add_(0.20 * signed_reward * delta_pose)
            if c_val > 0.0:
                self.pose_best[m_idx].lerp_(chosen_pose[m_idx].clamp(-self.LIMIT, self.LIMIT), 0.15)
                r_keep = self.credit_u[m_idx].shape[1]
                rate = min(0.30, 0.20 * abs(signed_reward))
                w_old = (1.0 - rate) if self.has_credit[m_idx] else 0.0
                u_new, v_new, _ = thin_lowrank_combine(
                    self.credit_u[m_idx], self.credit_v[m_idx], w_old,
                    cand.u[:, :INNER_RANK], cand.v[:INNER_RANK, :], rate,
                    max_rank=r_keep,
                    seed=10007 + m_idx,
                )
                if u_new.shape[1] < r_keep:
                    pad_r = r_keep - u_new.shape[1]
                    u_new = F.pad(u_new, (0, pad_r))
                    v_new = F.pad(v_new, (0, 0, 0, pad_r))
                self.credit_u[m_idx].copy_(u_new)
                self.credit_v[m_idx].copy_(v_new)
                self.has_credit[m_idx] = True
            elif c_val < 0.0 and self.has_credit[m_idx]:
                self.credit_u[m_idx].mul_(math.sqrt(0.85))
                self.credit_v[m_idx].mul_(math.sqrt(0.85))

    def state_dict(self) -> dict:
        return {
            "pose_best": self.pose_best.clone(),
            "pose_trace": self.pose_trace.clone(),
            "last_gain": self.last_gain.clone(),
            "credit_u": [t.clone() for t in self.credit_u],
            "credit_v": [t.clone() for t in self.credit_v],
            "has_credit": list(self.has_credit),
        }

    def load_state_dict(self, state: dict):
        self.pose_best.copy_(state["pose_best"])
        self.pose_trace.copy_(state["pose_trace"])
        self.last_gain.copy_(state["last_gain"])
        for dst, src in zip(self.credit_u, state["credit_u"], strict=True):
            dst.copy_(src)
        for dst, src in zip(self.credit_v, state["credit_v"], strict=True):
            dst.copy_(src)
        if "has_credit" in state:
            self.has_credit = list(state["has_credit"])
        else:
            self.has_credit = [bool(t.abs().amax().item() > 1e-12) for t in self.credit_u]
