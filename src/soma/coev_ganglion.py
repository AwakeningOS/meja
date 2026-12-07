"""Centipede-SOMA recurrent controllers, fused ES screening, on-policy replay and test-time reflexes."""

from __future__ import annotations

from collections import defaultdict
from contextlib import ExitStack, contextmanager
from copy import deepcopy
from dataclasses import dataclass, field
import hashlib
import json
import math
import random
from typing import Callable

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from metabolism import batch_for, compute_batch_situation, forward, head_logits, hidden_forward, padded
from mukade_fusion import BASE_LEVERAGE, ROLES, UNIFIED_VARIANT, LayerInputCapture, Topology


# 16 diverse, self-authored multi-domain reference passages (4 STEM, 4 Math CoT, 4 Python Code, 4 General/Logic)
# so cumulative Base-KL pain guards factual knowledge, multi-step arithmetic, code syntax, and natural prose simultaneously.
MULTI_DOMAIN_ANCHORS: tuple[str, ...] = (
    # STEM & Factual Knowledge (4)
    "In cellular respiration, mitochondria oxidize pyruvate through the citric acid cycle and oxidative phosphorylation to synthesize adenosine triphosphate across the inner membrane.",
    "By Faraday's law of electromagnetic induction, a time-varying magnetic flux through a closed conducting loop induces an electromotive force proportional to the rate of change.",
    "Plate tectonics explains continental drift through convection in the silicate mantle, where oceanic crust forms at mid-ocean ridges and subducts beneath denser trenches.",
    "In chemical equilibrium, Le Chatelier's principle states that increasing system pressure shifts a reversible gas-phase reaction toward the side with fewer moles of gas.",
    # Multi-step Arithmetic & Algebraic CoT (4)
    "A bakery packs 18 muffins per tray across 4 trays, giving 18 * 4 = 72 muffins. After selling 27 muffins in the morning, 72 - 27 = 45 muffins remain. #### 45",
    "Three notebooks cost $4 each for 3 * 4 = $12, and two pens cost $1.50 each for 2 * 1.50 = $3. Subtracting a $2 coupon gives 12 + 3 - 2 = $13 total. #### 13",
    "A train travels 135 kilometers in 1.5 hours at 135 / 1.5 = 90 km/h, then continues at 90 km/h for 2.5 more hours to cover 90 * 2.5 = 225 additional kilometers. #### 225",
    "If 3x + 7 = 28, subtracting 7 from both sides leaves 3x = 21, and dividing by 3 yields x = 7, so 5x - 4 equals 5 * 7 - 4 = 31. #### 31",
    # Python Code & Algorithmic Structure (4)
    "def binary_search(arr, target):\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == target:\n            return mid\n    return -1",
    "def gcd_lcm(a: int, b: int) -> tuple[int, int]:\n    x, y = abs(a), abs(b)\n    while y:\n        x, y = y, x % y\n    return x, (abs(a * b) // x if x else 0)",
    "def prefix_sums(values: list[float]) -> list[float]:\n    out = [0.0]\n    running = 0.0\n    for v in values:\n        running += float(v)\n        out.append(running)\n    return out",
    "def merge_counts(left: dict[str, int], right: dict[str, int]) -> dict[str, int]:\n    merged = dict(left)\n    for key, val in right.items():\n        merged[key] = merged.get(key, 0) + val\n    return merged",
    # General Prose, Causal Reasoning & Discourse (4)
    "Although the mountain pass remained clear at dawn, sudden barometer drops convinced the expedition leader to pitch camp below the timberline before dusk.",
    "Every witness who arrived before the bell heard the announcement, and since Clara never heard the announcement, she could not have arrived before the bell.",
    "The archival restoration team photographed each brittle manuscript leaf under raking light before flattening creased margins between breathable blotter sheets.",
    "Whenever supply chains carry zero buffer inventory, even a brief port delay propagates upstream and stalls assembly lines hundreds of miles inland.",
)

# 8 fallback prompt-to-answer decision-boundary sequences used only when holdout_examples is not provided.
DECISION_FALLBACK_ANCHORS: tuple[str, ...] = (
    "Question: Does liquid water expand or contract when it freezes into ice? Answer: It expands.",
    "Question: Which planet has the largest mass in the solar system? Answer: Jupiter is largest.",
    "Question: If all roses are flowers and some flowers fade quickly, must all roses fade quickly? Answer: No, not necessarily.",
    "Question: Choose the best option: (A) Conductor (B) Insulator for dry glass. Answer: (B) Insulator.",
    "Question: Compute 14 * 6 - 9 step by step. Answer: 84 - 9 = 75.",
    "Question: What does len({'a': 1, 'b': 2, 'c': 3}) return in Python? Answer: It returns 3.",
    "Question: Is the sum of two odd integers always even? Answer: Yes, always even.",
    "Question: Which layer of the atmosphere contains the ozone layer? Answer: The stratosphere layer.",
)


def snapshot_soma_meta(soma) -> dict:
    """Snapshot all mutable non-master SOMA internal states and RNG states on device."""
    w = soma.weights
    kf_state = {
        k: (
            v.clone()
            if torch.is_tensor(v)
            else (int(v) if isinstance(v, int) and not isinstance(v, bool) else deepcopy(v))
        )
        for k, v in soma.knob_filter.state_dict().items()
    }
    snap = dict(
        feedback=w.feedback.clone(),
        confidence=w.confidence.clone(),
        chan_conf=w.chan_conf.clone(),
        q_top=w.q_top.clone(),
        fb_steps=int(w.fb_steps),
        feedback_batches=int(w.feedback_batches),
        gear=w.gear.clone(),
        skip_mix=w.skip_mix.clone(),
        desc_amp_scale=w.desc_amp_scale.clone(),
        knob_filter=kf_state,
        probe_base=float(soma.probe_base),
        action_scale=float(soma.action_scale),
        step=int(soma.step),
        words=int(soma.words),
        tokens=int(soma.tokens),
        py_rng=random.getstate(),
        np_rng=deepcopy(np.random.get_state()),
        torch_rng=torch.get_rng_state(),
        cuda_rng=(torch.cuda.get_rng_state(soma.device) if soma.device.type == "cuda" else None),
    )
    if soma.coev_arch != "v2":
        snap["coev_arch"] = soma.coev_arch
    if soma.coev_arch in ("v32", "v33"):
        snap["unified_gear_cot"] = w.gear_cot.clone()
        snap["unified_gear_snap"] = w.gear_snap.clone()
    elif hasattr(w, "gear_desc"):
        snap["gear_desc"] = w.gear_desc.clone()
    if hasattr(soma, "rng") and isinstance(soma.rng, torch.Generator):
        snap["soma_rng"] = soma.rng.get_state()
    return snap


def restore_soma_meta(soma, snap: dict):
    """Restore all mutable non-master SOMA internal states and RNG states from a snapshot."""
    w = soma.weights
    tri_keys = {"unified_gear_cot", "unified_gear_snap"}
    expected = tri_keys if soma.coev_arch in ("v32", "v33") else set()
    if (snap.get("coev_arch", "v2") != soma.coev_arch or (snap.keys() & tri_keys) != expected
            or (soma.coev_arch in ("v32", "v33") and "gear_desc" in snap)):
        raise ValueError("SOMA snapshot clutch state differs from requested co-evolution architecture")
    w.feedback.copy_(snap["feedback"])
    w.confidence.copy_(snap["confidence"])
    w.chan_conf.copy_(snap["chan_conf"])
    w.q_top.copy_(snap["q_top"])
    w.fb_steps = int(snap["fb_steps"])
    w.feedback_batches = int(snap["feedback_batches"])
    w.gear.copy_(snap["gear"])
    if soma.coev_arch in ("v32", "v33"):
        w.gear_cot.copy_(snap["unified_gear_cot"])
        w.gear_snap.copy_(snap["unified_gear_snap"])
    elif hasattr(w, "gear_desc") and "gear_desc" in snap:
        w.gear_desc.copy_(snap["gear_desc"])
    w.skip_mix.copy_(snap["skip_mix"])
    w.desc_amp_scale.copy_(snap["desc_amp_scale"])
    soma.knob_filter.load_state_dict({
        k: (v.clone() if torch.is_tensor(v) else deepcopy(v))
        for k, v in snap["knob_filter"].items()
    })
    soma.probe_base = float(snap["probe_base"])
    soma.action_scale = float(snap["action_scale"])
    soma.step = int(snap["step"])
    soma.words = int(snap["words"])
    soma.tokens = int(snap["tokens"])
    if hasattr(w, "token_inputs"):
        w.token_inputs.clear()
    random.setstate(snap["py_rng"])
    np.random.set_state(deepcopy(snap["np_rng"]))
    torch.set_rng_state(snap["torch_rng"])
    if snap["cuda_rng"] is not None and soma.device.type == "cuda":
        torch.cuda.set_rng_state(snap["cuda_rng"], soma.device)
    if "soma_rng" in snap and hasattr(soma, "rng") and isinstance(soma.rng, torch.Generator):
        soma.rng.set_state(snap["soma_rng"])


def build_ganglion_static(topology: Topology, device: torch.device) -> torch.Tensor:
    """Build (M, 8) per-segment static proprioceptive features: depth in [-1, 1] + 7-role one-hot."""
    num_layers = max(1, len(topology.layers) - 1)
    rows = []
    for role, l_idx in zip(topology.matrix_role, topology.matrix_layer, strict=True):
        depth = 2.0 * l_idx / num_layers - 1.0 if len(topology.layers) > 1 else 0.0
        vec = [depth] + [1.0 if r == role else 0.0 for r in ROLES]
        rows.append(vec)
    return torch.tensor(rows, device=device, dtype=torch.float32)


class CentipedeGanglion(nn.Module):
    """Compact 440-parameter 1-output recurrent metameric circuit evaluated in parallel across all joints.

    Every joint is unlocked in (0, 1.5) with exact neutral 1.0 initialization; skip_mix stays constant 1.0.
    """

    STATIC_DIM = 8
    LOCAL_DIM = 3
    BROADCAST_DIM = 5
    NEIGHBOR_DIM = 3
    MEM_DIM = 4
    HIDDEN_DIM = 7
    OUT_DIM = 1
    GEAR_MAX = 1.5
    GEAR_BIAS = math.log(1.0 / (GEAR_MAX - 1.0))  # exact 1.0 when head output == 0

    def __init__(self):
        super().__init__()
        width = self.STATIC_DIM + self.LOCAL_DIM + self.BROADCAST_DIM + self.NEIGHBOR_DIM + self.MEM_DIM  # 23
        self.u = nn.Linear(width, self.HIDDEN_DIM)
        self.v = nn.Linear(width, self.HIDDEN_DIM)
        self.memory = nn.Linear(width, self.MEM_DIM)
        self.head = nn.Linear(self.HIDDEN_DIM, self.OUT_DIM)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.requires_grad_(False)

    @property
    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def initial_state(self, num_segments: int, device: torch.device) -> dict[str, torch.Tensor]:
        return dict(
            gear=torch.ones(num_segments, device=device, dtype=torch.float32),
            skip_mix=torch.ones(num_segments, device=device, dtype=torch.float32),
            h=torch.zeros((num_segments, self.MEM_DIM), device=device, dtype=torch.float32),
            prev_norm=torch.zeros(num_segments, device=device, dtype=torch.float32),
            prev_signal=torch.zeros(self.BROADCAST_DIM, device=device, dtype=torch.float32),
        )

    @torch.no_grad()
    def forward(
        self,
        static: torch.Tensor,       # (M, 8)
        parent_conf: torch.Tensor,  # (M,)
        gear: torch.Tensor,         # (M,)
        skip_mix: torch.Tensor,     # (M,) unused; kept for caller compatibility
        h: torch.Tensor,            # (M, 4)
        norm_z: torch.Tensor,       # (M,)
        broadcast: torch.Tensor,    # (5,)
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        del skip_mix
        g_off = gear - 1.0
        neighbors = torch.stack((
            F.pad(g_off[:-1], (1, 0)),
            F.pad(h[:-1, 0], (1, 0)),
            F.pad(g_off[1:], (0, 1)),
        ), dim=1)
        local = torch.stack((parent_conf.clamp(0.0, 1.0), g_off, norm_z.clamp(-5.0, 5.0)), dim=1)
        x = torch.cat((static, local, broadcast.expand(len(h), -1), neighbors, h), dim=1)
        gate = self.u(x).tanh() * self.v(x).tanh()
        raw = self.head(gate)
        next_gear = self.GEAR_MAX * torch.sigmoid(raw[:, 0] + self.GEAR_BIAS)
        next_skip = torch.ones_like(next_gear)
        next_h = self.memory(x).tanh()
        return next_gear, next_skip, next_h


def build_ganglion_static_v31(topology: Topology, device: torch.device) -> torch.Tensor:
    legacy = build_ganglion_static(topology, device)
    depth = legacy[:, :1]
    is_anchor = torch.zeros_like(depth)
    is_anchor[list(topology.anchor_indices)] = 1.0
    return torch.cat((depth, depth.square() - 1.0 / 3.0, is_anchor, legacy[:, 1:]), dim=1)


def build_metameric_maps(topology: Topology, device: torch.device) -> tuple[torch.Tensor, ...]:
    segments = list(zip(topology.matrix_layer, topology.matrix_role, strict=True))
    index = {segment: i for i, segment in enumerate(segments)}
    layers = torch.tensor(topology.matrix_layer, device=device)
    prev = torch.tensor([index.get((layer - 1, role), 0) for layer, role in segments], device=device)
    nxt = torch.tensor([index.get((layer + 1, role), 0) for layer, role in segments], device=device)
    layer_mean = (layers[:, None] == layers[None, :]).float() / len(ROLES)
    return prev, (layers > 0).float(), nxt, (layers < len(topology.layers) - 1).float(), layer_mean


class _MetamericGanglion(nn.Module):
    STATIC_DIM, BROADCAST_DIM, MEM_DIM, HIDDEN_DIM = 10, 7, 6, 16
    GEAR_EXP_MAX = 1.50
    BIAS_EXP = math.log(1.0 / (GEAR_EXP_MAX - 1.0))

    def __init__(self):
        super().__init__()
        width = self.STATIC_DIM + self.LOCAL_DIM + self.BROADCAST_DIM + self.SITUATION_DIM + self.NEIGHBOR_DIM + self.MEM_DIM
        self.u = nn.Linear(width, self.HIDDEN_DIM)
        self.v = nn.Linear(width, self.HIDDEN_DIM)
        self.memory = nn.Linear(width + self.HIDDEN_DIM, self.MEM_DIM)
        self.head = nn.Linear(self.HIDDEN_DIM, self.OUT_DIM)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.requires_grad_(False)

    @property
    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    @staticmethod
    def neighbors(offsets, maps):
        prev, prev_valid, nxt, next_valid, layer_mean = maps
        return torch.cat((offsets[prev] * prev_valid[:, None], offsets[nxt] * next_valid[:, None],
                          layer_mean @ offsets), dim=1)


class DualClutchGanglion(_MetamericGanglion):
    """Shared recurrent controller for per-matrix exploration and descent gains."""

    LOCAL_DIM, SITUATION_DIM, NEIGHBOR_DIM, OUT_DIM = 6, 0, 6, 2
    GEAR_DESC_MAX = 1.75
    BIAS_DESC = math.log(1.0 / (GEAR_DESC_MAX - 1.0))

    def initial_state(self, num_segments: int, device: torch.device) -> dict[str, torch.Tensor]:
        ones = torch.ones(num_segments, device=device, dtype=torch.float32)
        return dict(gear_exp=ones, gear_desc=ones.clone(), skip_mix=ones.clone(),
                    h=ones.new_zeros(num_segments, self.MEM_DIM),
                    prev_norm_exp=torch.zeros_like(ones), prev_norm_desc=torch.zeros_like(ones),
                    prev_signal=ones.new_zeros(self.BROADCAST_DIM))

    @torch.no_grad()
    def forward(self, static, parent_conf, gear_exp, gear_desc, h, norm_exp_z, norm_desc_z, broadcast, maps):
        exp_off = gear_exp - 1.0
        desc_off = gear_desc - 1.0
        local = torch.stack((parent_conf.clamp(0.0, 1.0), exp_off, desc_off,
                             norm_exp_z.clamp(-5.0, 5.0), norm_desc_z.clamp(-5.0, 5.0),
                             desc_off - desc_off.mean()), dim=1)
        offsets = torch.stack((exp_off, desc_off), dim=1)
        neighbors = self.neighbors(offsets, maps)
        x = torch.cat((static, local, broadcast.expand(len(h), -1), neighbors, h), dim=1)
        gate = self.u(x).tanh() * self.v(x).tanh()
        raw = self.head(gate)
        next_exp = self.GEAR_EXP_MAX * torch.sigmoid(raw[:, 0] + self.BIAS_EXP)
        next_desc = self.GEAR_DESC_MAX * torch.sigmoid(raw[:, 1] + self.BIAS_DESC)
        next_h = self.memory(torch.cat((x, gate), dim=1)).tanh()
        return next_exp, next_desc, torch.ones_like(next_exp), next_h


class TriClutchGanglion(_MetamericGanglion):
    """Regulate exploration, learned feedback, and direct descent from the live propose batch."""

    LOCAL_DIM, SITUATION_DIM, NEIGHBOR_DIM, OUT_DIM = 9, 6, 9, 3
    GEAR_COT_MAX = GEAR_SNAP_MAX = 1.65
    BIAS_COT = math.log(1.0 / (GEAR_COT_MAX - 1.0))
    BIAS_SNAP = math.log(1.0 / (GEAR_SNAP_MAX - 1.0))

    def initial_state(self, num_segments, device):
        ones = torch.ones(num_segments, device=device, dtype=torch.float32)
        return dict(gear_exp=ones, gear_cot=ones.clone(), gear_snap=ones.clone(), skip_mix=ones.clone(),
                    h=ones.new_zeros(num_segments, self.MEM_DIM),
                    prev_norm_exp=torch.zeros_like(ones), prev_norm_cot=torch.zeros_like(ones),
                    prev_norm_snap=torch.zeros_like(ones), prev_signal=ones.new_zeros(self.BROADCAST_DIM),
                    prev_situation=ones.new_zeros(self.SITUATION_DIM))

    @torch.no_grad()
    def forward(self, static, parent_conf, gear_exp, gear_cot, gear_snap, h,
                norm_exp_z, norm_cot_z, norm_snap_z, broadcast, situation, maps):
        exp_off, cot_off, snap_off = gear_exp - 1.0, gear_cot - 1.0, gear_snap - 1.0
        share = gear_snap / (gear_snap + gear_cot).clamp_min(1e-6) - 0.5
        local = torch.stack((parent_conf.clamp(0.0, 1.0), exp_off, cot_off, snap_off,
                             norm_exp_z.clamp(-5.0, 5.0), norm_cot_z.clamp(-5.0, 5.0),
                             norm_snap_z.clamp(-5.0, 5.0), share, snap_off - snap_off.mean()), dim=1)
        neighbors = self.neighbors(torch.stack((exp_off, cot_off, snap_off), dim=1), maps)
        x = torch.cat((static, local, broadcast.expand(len(h), -1), situation.expand(len(h), -1), neighbors, h), dim=1)
        hidden = self.u(x).tanh() * self.v(x).tanh()
        raw = self.head(hidden)
        maxima = raw.new_tensor((self.GEAR_EXP_MAX, self.GEAR_COT_MAX, self.GEAR_SNAP_MAX))
        bias = raw.new_tensor((self.BIAS_EXP, self.BIAS_COT, self.BIAS_SNAP))
        gears = torch.where(raw == 0.0, 1.0, maxima * torch.sigmoid(raw + bias))
        next_h = self.memory(torch.cat((x, hidden), dim=1)).tanh()
        return *gears.unbind(-1), torch.ones_like(gear_exp), next_h


class SelfBalancingTriGanglion(TriClutchGanglion):
    """Tri-clutch ganglion with live Primal-Dual Pareto balance proprioception (`BROADCAST_DIM = 8`, `2,009p`)."""

    BROADCAST_DIM = 8


def _prompt_key(ex: dict) -> str:
    """Prompt-prefix digest preventing Judge/Propose/Verify/Holdout prompt leakage across contrast banks."""
    return hashlib.sha256(json.dumps(ex["ids"][: ex["cut"]], separators=(",", ":")).encode()).hexdigest()


class JudgeSampler:
    """Deterministic round-robin bank-balanced sampler strictly disjoint (by ID and prompt) from Propose, Verify, and Holdout."""

    def __init__(self, stream: dict):
        self.seed = stream.get("seed", 20261129)
        seen_ids = {r["example"]["id"] for r in stream.get("holdout", ())}
        seen_prompts = {_prompt_key(r["example"]) for r in stream.get("holdout", ())}
        self.groups: dict[str, list[dict]] = defaultdict(list)
        for row in stream["train"]:
            ex = row["example"]
            eid = ex["id"]
            pk = _prompt_key(ex)
            if eid not in seen_ids and pk not in seen_prompts:
                seen_ids.add(eid)
                self.groups[row["name"]].append(row)
        if not self.groups:
            raise ValueError("JudgeSampler requires non-empty disjoint train examples")

    def sample(
        self, chunk: int, size: int, excluded: set[str], excluded_prompts: set[str] | None = None
    ) -> list[dict]:
        rng = random.Random(f"{self.seed}:judge_v2:{chunk}")
        names = sorted(self.groups)
        rng.shuffle(names)
        offsets = {n: rng.randrange(len(self.groups[n])) for n in names}
        counts = dict.fromkeys(names, 0)
        selected: list[dict] = []
        excl_ids = set(excluded)
        excl_p = set(excluded_prompts) if excluded_prompts is not None else set()
        while names:
            active = []
            for n in names:
                bank = self.groups[n]
                while counts[n] < len(bank):
                    ex = bank[(offsets[n] + counts[n]) % len(bank)]["example"]
                    counts[n] += 1
                    pk = _prompt_key(ex)
                    if ex["id"] not in excl_ids and pk not in excl_p:
                        selected.append(ex)
                        excl_ids.add(ex["id"])
                        excl_p.add(pk)
                        break
                if len(selected) == size:
                    return selected
                if counts[n] < len(bank):
                    active.append(n)
            names = active
        raise ValueError(f"Insufficient disjoint training examples for judge (needed {size}, got {len(selected)})")


class FusedChunkEvaluator:
    """Evaluates disjoint Judge NLL + Decision-Aware Multi-Domain Quantile Base-KL with Dual Reference Anchors."""

    ANCHOR_TAIL = 6
    DECISION_MAX_EXAMPLES = 24
    DECISION_POS_PER_EXAMPLE = 4

    @torch.no_grad()
    def __init__(
        self,
        model: nn.Module,
        pad_id: int,
        device: torch.device,
        lm_chunk: int = 128,
        tokenizer=None,
        holdout_examples: list[dict] | None = None,
    ):
        self.pad_id = pad_id
        self.device = device
        self.lm_chunk = lm_chunk
        vocab_size = model.get_output_embeddings().weight.shape[0]

        # 1. Continuation Anchors (16 passages * 6 tail positions = 96 positions)
        cont_rows: list[list[int]] = []
        if tokenizer is not None and vocab_size >= 1000:
            for text in MULTI_DOMAIN_ANCHORS:
                ids = tokenizer.encode(text, add_special_tokens=False)
                if len(ids) < self.ANCHOR_TAIL + 2:
                    raise ValueError(f"Anchor passage too short ({len(ids)} tokens): {text[:40]}")
                cont_rows.append(ids)
        else:
            g = torch.Generator().manual_seed(20261204)
            hi = max(2, vocab_size)
            for idx in range(len(MULTI_DOMAIN_ANCHORS)):
                row = torch.randint(1 if hi > 2 else 0, hi, (self.ANCHOR_TAIL + 6 + (idx % 5),), generator=g).tolist()
                cont_rows.append(row)

        _, _, cont_ends = padded(cont_rows, pad_id, device)
        cont_r = torch.arange(len(cont_rows), device=device)[:, None].expand(-1, self.ANCHOR_TAIL).reshape(-1)
        cont_p = (cont_ends[:, None] - torch.arange(self.ANCHOR_TAIL, 0, -1, device=device)).reshape(-1)

        # 2. Decision-Boundary Anchors (up to 24 held-out examples * first 4 response positions <= 96 positions)
        dec_rows: list[list[int]] = []
        dec_r_list: list[torch.Tensor] = []
        dec_p_list: list[torch.Tensor] = []
        row_offset = len(cont_rows)

        selected_holdout = self._select_holdout(holdout_examples)
        if selected_holdout:
            d_batch = batch_for(selected_holdout, pad_id, device, lm_chunk)
            dec_rows = [ex["ids"] for ex in selected_holdout]
            for i in range(len(selected_holdout)):
                pos_i = d_batch.response_pos[d_batch.response_row == i][: self.DECISION_POS_PER_EXAMPLE]
                if len(pos_i) > 0:
                    dec_r_list.append(torch.full_like(pos_i, row_offset + i))
                    dec_p_list.append(pos_i)

        if not dec_r_list:
            dec_rows = []
            if tokenizer is not None and vocab_size >= 1000:
                for text in DECISION_FALLBACK_ANCHORS:
                    ids = tokenizer.encode(text, add_special_tokens=False)
                    if len(ids) < self.DECISION_POS_PER_EXAMPLE + 2:
                        raise ValueError(f"Decision fallback passage too short ({len(ids)} tokens): {text[:40]}")
                    dec_rows.append(ids)
            else:
                g_dec = torch.Generator().manual_seed(20261205)
                hi = max(2, vocab_size)
                for idx in range(len(DECISION_FALLBACK_ANCHORS)):
                    row = torch.randint(
                        1 if hi > 2 else 0, hi, (self.DECISION_POS_PER_EXAMPLE + 5 + (idx % 4),), generator=g_dec
                    ).tolist()
                    dec_rows.append(row)
            _, _, dec_ends = padded(dec_rows, pad_id, device)
            dec_r = (
                row_offset + torch.arange(len(dec_rows), device=device)
            )[:, None].expand(-1, self.DECISION_POS_PER_EXAMPLE).reshape(-1)
            dec_p = (dec_ends[:, None] - torch.arange(self.DECISION_POS_PER_EXAMPLE, 0, -1, device=device)).reshape(-1)
        else:
            dec_r = torch.cat(dec_r_list, dim=0)
            dec_p = torch.cat(dec_p_list, dim=0)

        self.anchor_rows = cont_rows + dec_rows
        self.num_anchors = len(self.anchor_rows)
        self.anchor_local_row = torch.cat((cont_r, dec_r), dim=0)
        self.anchor_local_pos = torch.cat((cont_p, dec_p), dim=0)
        self.is_decision_pos = torch.cat((
            torch.zeros(len(cont_r), device=device, dtype=torch.bool),
            torch.ones(len(dec_r), device=device, dtype=torch.bool),
        ), dim=0)
        self.num_cont_pos = int(len(cont_r))
        self.num_decision_pos = int(len(dec_r))
        self.last_cont_kl: float = 0.0
        self.last_decision_kl: float = 0.0
        self.last_kl_p95: float = 0.0
        self.last_kl_max_pos: float = 0.0
        self.last_step0_kl: float = 0.0
        self.last_cont_step0_kl: float = 0.0
        self.last_dec_step0_kl: float = 0.0
        self.has_cot_judge = False
        self.last_cot_nll = 0.0
        self.has_quiz_judge = False
        self.last_quiz_nll = 0.0

        # Cache exact Step-0 Base log-probabilities across all continuation + decision positions
        a_ids, a_valid, _ = padded(self.anchor_rows, pad_id, device)
        h0 = hidden_forward(model, a_ids, a_valid)
        base_chunks = []
        for r_c, p_c in zip(
            self.anchor_local_row.split(lm_chunk),
            self.anchor_local_pos.split(lm_chunk),
            strict=True,
        ):
            logits = head_logits(model, h0[r_c, p_c]).float()
            base_chunks.append(logits.log_softmax(dim=-1))
        self.step0_logp = torch.cat(base_chunks, dim=0)
        self.base_logp = self.step0_logp.clone()

        # Prepared chunk buffers
        self._combined_ids: torch.Tensor | None = None
        self._combined_valid: torch.Tensor | None = None
        self._j_row: torch.Tensor | None = None
        self._j_pos: torch.Tensor | None = None
        self._j_target: torch.Tensor | None = None
        self._j_weight: torch.Tensor | None = None
        self._a_row_offset: int = 0

    @torch.no_grad()
    def ratchet_reference_anchor(self, model: nn.Module, blend: float = 0.35, *, decision_only: bool = True):
        """Advance decision-anchor reference toward current model while keeping continuation positions locked to Step-0."""
        blend = float(max(0.0, min(1.0, blend)))
        if blend <= 0.0:
            return
        a_ids, a_valid, _ = padded(self.anchor_rows, self.pad_id, self.device)
        h = hidden_forward(model, a_ids, a_valid)
        cur_chunks = []
        for r_c, p_c in zip(
            self.anchor_local_row.split(self.lm_chunk),
            self.anchor_local_pos.split(self.lm_chunk),
            strict=True,
        ):
            cur_chunks.append(head_logits(model, h[r_c, p_c]).float().log_softmax(dim=-1))
        cur_logp = torch.cat(cur_chunks, dim=0)
        if blend >= 1.0:
            blended = cur_logp
        else:
            log_1mb = math.log(max(1e-12, 1.0 - blend))
            log_b = math.log(max(1e-12, blend))
            blended = torch.logaddexp(self.base_logp + log_1mb, cur_logp + log_b).log_softmax(dim=-1)
        if decision_only and self.num_decision_pos > 0:
            self.base_logp = torch.where(self.is_decision_pos[:, None], blended, self.step0_logp)
        else:
            self.base_logp = blended

    @classmethod
    def _select_holdout(cls, holdout_examples: list[dict] | None) -> list[dict]:
        if not holdout_examples:
            return []
        limit = cls.DECISION_MAX_EXAMPLES
        first = holdout_examples[0]
        if isinstance(first, dict) and "name" in first:
            by_bank: dict[str, list[dict]] = defaultdict(list)
            for row in holdout_examples:
                ex = row["example"] if "example" in row else row
                by_bank[str(row["name"])].append(ex)
            names = sorted(by_bank)
            idx_map = dict.fromkeys(names, 0)
            selected: list[dict] = []
            while len(selected) < limit:
                progressed = False
                for name in names:
                    bank = by_bank[name]
                    i = idx_map[name]
                    if i < len(bank):
                        selected.append(bank[i])
                        idx_map[name] = i + 1
                        progressed = True
                        if len(selected) == limit:
                            break
                if not progressed:
                    break
            return selected

        unwrapped = [row["example"] if isinstance(row, dict) and "example" in row else row for row in holdout_examples]
        n = len(unwrapped)
        if n <= limit:
            return unwrapped
        return [unwrapped[(i * n) // limit] for i in range(limit)]

    @torch.no_grad()
    def prepare_chunk(self, judge_examples: list[dict]):
        j_batch = batch_for(judge_examples, self.pad_id, self.device, self.lm_chunk)
        j_rows = [ex["ids"] for ex in judge_examples]
        all_rows = j_rows + self.anchor_rows
        self._combined_ids, self._combined_valid, _ = padded(all_rows, self.pad_id, self.device)
        self._j_row = j_batch.response_row
        self._j_pos = j_batch.response_pos
        self._j_target = j_batch.ids[j_batch.response_row, j_batch.response_pos + 1]
        resp_counts = j_batch.counts[1::2].to(torch.float64)
        self._j_weight = (1.0 / (max(1, j_batch.size) * resp_counts))[j_batch.response_row]
        n_cot = sum(len(ex["ids"]) - ex["cut"] >= 12 for ex in judge_examples)
        n_quiz = sum(len(ex["ids"]) - ex["cut"] < 12 for ex in judge_examples)
        self.has_cot_judge = n_cot > 0
        self.last_cot_nll = 0.0
        self.has_quiz_judge = n_quiz > 0
        self.last_quiz_nll = 0.0
        starts = (j_batch.counts[1::2].cumsum(0) - j_batch.counts[1::2])[self._j_row]
        offsets = torch.arange(len(self._j_row), device=self.device) - starts
        counts = resp_counts[self._j_row]
        self._j_cot_weight = torch.where((counts >= 12) & (offsets >= 4),
                                         1.0 / (max(1, n_cot) * (counts - 4).clamp_min(1)), 0.0)
        self._j_quiz_weight = torch.where(counts < 12,
                                          1.0 / (max(1, n_quiz) * counts.clamp_min(1)), 0.0)
        self._a_row_offset = len(j_rows)

    @torch.no_grad()
    def _anchor_kl_tensors(
        self,
        model: nn.Module,
        h: torch.Tensor,
        row_offset: int,
        *,
        advance_dec_ema: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        a_rows = self.anchor_local_row + row_offset
        new_lp_chunks: list[torch.Tensor] = []
        for r_c, p_c in zip(a_rows.split(self.lm_chunk), self.anchor_local_pos.split(self.lm_chunk), strict=True):
            new_lp_chunks.append(head_logits(model, h[r_c, p_c]).float().log_softmax(dim=-1))
        cur_logp = torch.cat(new_lp_chunks, dim=0)

        if advance_dec_ema > 0.0 and self.num_decision_pos > 0:
            ema = float(max(0.0, min(1.0, advance_dec_ema)))
            if ema >= 1.0:
                blended = cur_logp
            else:
                log_1m = math.log(max(1e-12, 1.0 - ema))
                log_e = math.log(max(1e-12, ema))
                blended = torch.logaddexp(self.base_logp + log_1m, cur_logp + log_e).log_softmax(dim=-1)
            # Lock continuation positions 100% to untouched Step-0 Base; smoothly advance proximal decision window!
            self.base_logp = torch.where(self.is_decision_pos[:, None], blended, self.step0_logp)

        kl_pos = (self.base_logp.exp() * (self.base_logp - cur_logp)).sum(dim=-1).clamp_min(0.0).to(torch.float64)
        step0_pos = (self.step0_logp.exp() * (self.step0_logp - cur_logp)).sum(dim=-1).clamp_min(0.0).to(torch.float64)
        dec_f = self.is_decision_pos.to(torch.float64)

        overall_mean = kl_pos.mean()
        cont_mean = (kl_pos * (1.0 - dec_f)).sum() / max(1, self.num_cont_pos)
        dec_mean = (kl_pos * dec_f).sum() / max(1, self.num_decision_pos) if self.num_decision_pos > 0 else overall_mean
        kl_p95 = torch.quantile(kl_pos, 0.95)
        kl_max_pos = kl_pos.max()
        step0_mean = step0_pos.mean()
        cont_step0_mean = (step0_pos * (1.0 - dec_f)).sum() / max(1, self.num_cont_pos)
        dec_step0_mean = (
            (step0_pos * dec_f).sum() / max(1, self.num_decision_pos) if self.num_decision_pos > 0 else step0_mean
        )

        eff_kl = torch.maximum(
            torch.maximum(overall_mean, dec_mean),
            torch.maximum(0.35 * kl_p95, 0.05 * kl_max_pos),
        )
        return eff_kl, cont_mean, dec_mean, kl_p95, kl_max_pos, step0_mean, cont_step0_mean, dec_step0_mean

    @torch.no_grad()
    def eval_model(self, model: nn.Module) -> tuple[float, float]:
        """Single forward pass returning (judge_nll_fp64, eff_base_kl_fp64)."""
        assert self._combined_ids is not None and self._combined_valid is not None
        assert self._j_row is not None and self._j_pos is not None and self._j_target is not None
        assert self._j_weight is not None

        h = hidden_forward(model, self._combined_ids, self._combined_valid)

        # 1. Disjoint example-balanced Judge response NLL in exact FP64 (every bank example gets equal 1/N weight)
        j_total = h.new_zeros((), dtype=torch.float64)
        j_cot_total = torch.zeros_like(j_total)
        j_quiz_total = torch.zeros_like(j_total)
        for r_c, p_c, t_c, w_c, wc_c, wq_c in zip(
            self._j_row.split(self.lm_chunk),
            self._j_pos.split(self.lm_chunk),
            self._j_target.split(self.lm_chunk),
            self._j_weight.split(self.lm_chunk),
            self._j_cot_weight.split(self.lm_chunk),
            self._j_quiz_weight.split(self.lm_chunk),
            strict=True,
        ):
            logits = head_logits(model, h[r_c, p_c]).float()
            nll_tok = F.cross_entropy(logits, t_c, reduction="none").to(torch.float64)
            j_total = j_total + (nll_tok * w_c).sum()
            j_cot_total = j_cot_total + (nll_tok * wc_c).sum()
            j_quiz_total = j_quiz_total + (nll_tok * wq_c).sum()

        # 2. Decision-Aware Multi-Domain Quantile Base-KL + permanent Step-0 Continuation KL
        (
            eff_kl, cont_mean, dec_mean, kl_p95, kl_max_pos,
            step0_mean, cont_step0_mean, dec_step0_mean,
        ) = self._anchor_kl_tensors(model, h, self._a_row_offset)

        vals = torch.stack((
            j_total,
            eff_kl,
            cont_mean,
            dec_mean,
            kl_p95,
            kl_max_pos,
            step0_mean,
            cont_step0_mean,
            dec_step0_mean,
            j_cot_total,
            j_quiz_total,
        )).tolist()  # Single GPU->CPU sync!
        self.last_cont_kl = float(vals[2])
        self.last_decision_kl = float(vals[3])
        self.last_kl_p95 = float(vals[4])
        self.last_kl_max_pos = float(vals[5])
        self.last_step0_kl = float(vals[6])
        self.last_cont_step0_kl = float(vals[7])
        self.last_dec_step0_kl = float(vals[8])
        self.last_cot_nll = float(vals[9])
        self.last_quiz_nll = float(vals[10])
        return float(vals[0]), float(vals[1])

    @torch.no_grad()
    def anchor_kl_only(self, model: nn.Module, *, advance_dec_ema: float = 0.0) -> float:
        a_ids, a_valid, _ = padded(self.anchor_rows, self.pad_id, self.device)
        h = hidden_forward(model, a_ids, a_valid)
        (
            eff_kl, cont_mean, dec_mean, kl_p95, kl_max_pos,
            step0_mean, cont_step0_mean, dec_step0_mean,
        ) = self._anchor_kl_tensors(model, h, 0, advance_dec_ema=advance_dec_ema)
        vals = torch.stack((
            eff_kl, cont_mean, dec_mean, kl_p95, kl_max_pos, step0_mean, cont_step0_mean, dec_step0_mean
        )).tolist()
        self.last_cont_kl = float(vals[1])
        self.last_decision_kl = float(vals[2])
        self.last_kl_p95 = float(vals[3])
        self.last_kl_max_pos = float(vals[4])
        self.last_step0_kl = float(vals[5])
        self.last_cont_step0_kl = float(vals[6])
        self.last_dec_step0_kl = float(vals[7])
        return float(vals[0])


@dataclass
class StepTrace:
    conf_before: torch.Tensor
    norm_prev: torch.Tensor
    signal_prev: torch.Tensor
    factors_by_matrix: dict[int, tuple[torch.Tensor, torch.Tensor]] = field(default_factory=dict)
    exp_factors_by_matrix: dict[int, tuple[torch.Tensor, torch.Tensor]] = field(default_factory=dict)
    desc_factors_by_matrix: dict[int, tuple[torch.Tensor, torch.Tensor]] = field(default_factory=dict)
    cot_factors_by_matrix: dict[int, tuple[torch.Tensor, torch.Tensor]] = field(default_factory=dict)
    snap_factors_by_matrix: dict[int, tuple[torch.Tensor, torch.Tensor]] = field(default_factory=dict)
    situation: torch.Tensor | None = None

    @property
    def norm_exp_prev(self) -> torch.Tensor:
        return self.norm_prev[:, 0]

    @property
    def norm_desc_prev(self) -> torch.Tensor:
        return self.norm_prev[:, 1]

    @property
    def norm_cot_prev(self) -> torch.Tensor:
        return self.norm_prev[:, 1]

    @property
    def norm_snap_prev(self) -> torch.Tensor:
        return self.norm_prev[:, 2]


class FusedFactorBank:
    """In-memory chunk factor store with single-pass associative matrix replay (zero disk I/O).

    Supports `norm_only=True` for exact bitwise-identical install-norm tracking during standalone re-rollouts.
    """

    def __init__(
        self,
        weights,
        *,
        norm_only: bool = False,
        fallback_start: dict[int, torch.Tensor] | None = None,
        dual_clutch: bool = False,
        tri_clutch: bool = False,
    ):
        self.weights = weights
        self.use_mmap = weights.master_buffer is not None
        self.norm_only = bool(norm_only)
        self.dual_clutch = dual_clutch
        self.tri_clutch = tri_clutch
        if dual_clutch and tri_clutch:
            raise ValueError("Select one factor-bank clutch architecture")
        if tri_clutch:
            self._factor_fields = ("exp_factors_by_matrix", "cot_factors_by_matrix", "snap_factors_by_matrix")
        elif dual_clutch:
            self._factor_fields = ("exp_factors_by_matrix", "desc_factors_by_matrix")
        else:
            self._factor_fields = ("factors_by_matrix",)
        self.fallback_start = fallback_start
        self.chunk_start: dict[int, torch.Tensor] = {}
        self.steps: list[StepTrace] = []
        self.has_any_active: bool = False
        self._cur_factors = {}
        self._cur_rms = {}

    def clear(self):
        self.chunk_start.clear()
        self.steps.clear()
        self.has_any_active = False
        self._cur_factors.clear()
        self._cur_rms.clear()

    @property
    def resident_bytes(self) -> int:
        b = sum(t.numel() * t.element_size() for t in self.chunk_start.values())
        for st in self.steps:
            for name in self._factor_fields:
                for l_t, r_t in getattr(st, name).values():
                    b += (l_t.numel() + r_t.numel()) * l_t.element_size()
        return b

    def begin_step(self, num_matrices: int, device: torch.device):
        self._cur_factors = {name: {} for name in self._factor_fields}
        self._cur_rms = {name: torch.zeros(num_matrices, device=device, dtype=torch.float32) for name in self._factor_fields}

    def observe_install(self, m_idx: int, work_before: torch.Tensor, left, right):
        if self.tri_clutch:
            pairs = left
        elif self.dual_clutch:
            pairs = (left, right)
        else:
            pairs = ((left, right),)
        if all(pair is None for pair in pairs):
            return
        start = self.fallback_start if self.norm_only else self.chunk_start
        if start is not None and m_idx not in start:
            src = self.weights.matrices[m_idx].master if self.use_mmap else work_before
            start[m_idx] = src.clone()
        self.has_any_active = True
        for pair, name in zip(pairs, self._factor_fields, strict=True):
            if pair is None:
                continue
            l_det, r_det = (x.detach() for x in pair)
            if not self.norm_only:
                l_det, r_det = l_det.clone(), r_det.clone()
                self._cur_factors[name][m_idx] = (l_det, r_det)
            power = ((l_det.T @ l_det) * (r_det @ r_det.T)).sum().clamp_min(0.0) / work_before.numel()
            self._cur_rms[name][m_idx] = power.sqrt()

    @staticmethod
    def _standardize_rms(raw: torch.Tensor) -> torch.Tensor:
        std = raw.std(correction=0)
        return torch.where(std > 1e-20, (raw - raw.mean()) / std.clamp_min(1e-20), torch.zeros_like(raw))

    def end_step(self, conf_before, norm_prev, signal_prev, situation=None) -> torch.Tensor:
        if not self.norm_only:
            self.steps.append(StepTrace(conf_before, norm_prev, signal_prev, situation=situation, **self._cur_factors))
        norms = [self._standardize_rms(self._cur_rms[name]) for name in self._factor_fields]
        self._cur_rms.clear()
        self._cur_factors.clear()
        return norms[0] if len(norms) == 1 else torch.stack(norms, dim=1)

    @torch.no_grad()
    def snapshot_end_masters(self) -> dict[int, torch.Tensor]:
        """Clone current master tensors for all matrices touched in this chunk."""
        return {m_idx: self.weights.matrices[m_idx].master.clone() for m_idx in self.chunk_start}

    @torch.no_grad()
    def restore_masters(self, master_dict: dict[int, torch.Tensor]):
        """Restore both master and native parameter weights cleanly for mmap and in-memory modes."""
        w = self.weights
        for m_idx, src in master_dict.items():
            m = w.matrices[m_idx]
            if self.use_mmap:
                work = w._master_work(m.master)
                work.copy_(src)
                m.parameter.copy_(m.native(work))
                m.master.copy_(work)
                m.release_pages()
            else:
                m.master.copy_(src)
                m.parameter.copy_(m.native(m.master))

    @torch.no_grad()
    def apply_gears(self, gears_steps: torch.Tensor, *, commit_master: bool):
        """Single-pass associative update: W_end = W_start + sum_t (L_t * gear_{t,m}) @ R_t."""
        if self.tri_clutch:
            return self.apply_gears_tri(*gears_steps.unbind(-1), commit_master=commit_master)
        if self.dual_clutch:
            return self.apply_gears_dual(*gears_steps.unbind(-1), commit_master=commit_master)
        self._apply_channels((gears_steps,), commit_master)

    @torch.no_grad()
    def apply_gears_dual(self, gears_exp_steps: torch.Tensor, gears_desc_steps: torch.Tensor, *, commit_master: bool):
        self._apply_channels((gears_exp_steps, gears_desc_steps), commit_master)

    @torch.no_grad()
    def apply_gears_tri(self, gears_exp, gears_cot, gears_snap, *, commit_master: bool):
        self._apply_channels((gears_exp, gears_cot, gears_snap), commit_master)

    def _apply_channels(self, gear_channels, commit_master):
        for m_idx, start_master in self.chunk_start.items():
            lefts, rights = [], []
            for t, st in enumerate(self.steps):
                for name, gears in zip(self._factor_fields, gear_channels, strict=True):
                    pair = getattr(st, name).get(m_idx)
                    if pair is not None:
                        lefts.append(pair[0] * gears[t, m_idx])
                        rights.append(pair[1])
            self._apply_matrix(m_idx, start_master, lefts, rights, commit_master)

    def _apply_matrix(self, m_idx, start_master, lefts, rights, commit_master):
        w = self.weights
        m = w.matrices[m_idx]
        if not lefts:
            if commit_master:
                work = w._master_work(m.master)
                work.copy_(start_master)
                m.parameter.copy_(m.native(work))
                if w.master_buffer is not None:
                    m.master.copy_(work)
                m.release_pages()
            else:
                m.parameter.copy_(m.native(start_master))
            return

        cat_l = torch.cat(lefts, dim=1) if len(lefts) > 1 else lefts[0]
        cat_r = torch.cat(rights, dim=0) if len(rights) > 1 else rights[0]
        if self.use_mmap:
            work = w._master_work(m.master)
            work.copy_(start_master)
            work.addmm_(cat_l, cat_r)
            m.parameter.copy_(m.native(work))
            if commit_master:
                m.master.copy_(work)
            m.release_pages()
        elif commit_master:
            torch.addmm(start_master, cat_l, cat_r, out=m.master)
            m.parameter.copy_(m.native(m.master))
        else:
            work = torch.addmm(start_master, cat_l, cat_r)
            m.parameter.copy_(m.native(work))


class RankAdam:
    """Antithetic centered-rank OpenAI-ES optimizer with coupled L2 decay."""

    def __init__(self, net: nn.Module):
        self.theta = nn.utils.parameters_to_vector(net.parameters()).detach().clone()
        self.m = torch.zeros_like(self.theta)
        self.v = torch.zeros_like(self.theta)
        self.t = 0

    @torch.no_grad()
    def step(self, rewards: list[float], noise: torch.Tensor, sigma: float, lr: float, weight_decay: float = 0.002):
        r = torch.tensor(rewards, dtype=self.theta.dtype, device=self.theta.device)
        if not torch.isfinite(r).all():
            raise ValueError("Non-finite ES candidate reward")
        ranks = (r[:, None] > r).sum(1) + ((r[:, None] == r).sum(1) - 1) * 0.5
        ranks = ranks / max(1, len(r) - 1) - 0.5
        direction = (ranks[::2] - ranks[1::2]) @ noise / (len(r) * sigma)
        direction = direction - weight_decay * self.theta
        self.t += 1
        self.m.lerp_(direction, 0.1)
        self.v.mul_(0.999).addcmul_(direction, direction, value=0.001)
        m_hat = self.m / (1.0 - 0.9 ** self.t)
        v_hat = self.v / (1.0 - 0.999 ** self.t)
        self.theta.add_(lr * m_hat / (v_hat.sqrt() + 1e-8))

    def state_dict(self) -> dict:
        return dict(theta=self.theta.clone(), m=self.m.clone(), v=self.v.clone(), t=self.t)

    def load_state_dict(self, state: dict):
        self.theta.copy_(state["theta"])
        self.m.copy_(state["m"])
        self.v.copy_(state["v"])
        self.t = int(state["t"])


class CoevEngine:
    """Orchestrates chunked SOMA updates + CentipedeGanglion Antithetic ES + exact on-policy re-rollout."""

    def __init__(
        self,
        soma,
        stream_data: dict,
        tokenizer=None,
        *,
        pop_pairs: int = 8,
        judge_size: int = 29,
        sigma: float = 0.08,
        lr: float = 0.025,
        kl_weight: float = 0.35,
        kl_target: float = 0.020,
        kl_max: float = 0.030,
        outer_kl_max: float = 0.040,
        kl_adapt_rate: float = 0.08,
        gear_reg: float = 0.005,
        dec_anchor_ema: float = 0.035,
        strict_rerollout: bool = False,
        coev_arch: str = "v2",
        anti_cowardice_gate: bool | None = None,
        cot_guard_weight: float | None = None,
    ):
        if soma.variant != UNIFIED_VARIANT:
            raise ValueError(f"CoevEngine requires Soma variant '{UNIFIED_VARIANT}', got '{soma.variant}'")
        self.soma = soma
        self.coev_arch = soma.cfg.get("coev_arch", coev_arch)
        if self.coev_arch not in ("v2", "v31", "v32", "v33") or (coev_arch != "v2" and coev_arch != self.coev_arch):
            raise ValueError(f"Incompatible co-evolution architectures: engine={coev_arch}, soma={self.coev_arch}")
        soma.coev_arch = soma.weights.coev_arch = self.coev_arch
        self.dual_clutch = self.coev_arch == "v31"
        self.tri_clutch = self.coev_arch in ("v32", "v33")
        self.self_balancing = self.coev_arch == "v33"
        self.clutches = {
            "v2": (),
            "v31": ("exp", "desc"),
            "v32": ("exp", "cot", "snap"),
            "v33": ("exp", "cot", "snap"),
        }[self.coev_arch]
        self.anti_cowardice_gate = bool(self.clutches) if anti_cowardice_gate is None else anti_cowardice_gate
        if cot_guard_weight is None:
            cot_guard_weight = 0.50 if self.coev_arch == "v32" else 0.0
        if not math.isfinite(cot_guard_weight) or cot_guard_weight < 0.0:
            raise ValueError("CoT guard weight must be finite and non-negative")
        self.cot_guard_weight = float(cot_guard_weight)
        self.ema_quiz_rate: float = 0.0
        self.ema_cot_rate: float = 0.0
        self.ema_quiz_spread: float = 3e-3
        self.ema_cot_spread: float = 3e-3
        self.ema_gain_spread: float = 3e-3
        self.spread_calibrated: bool = False
        self.device = soma.device
        topo = soma.weights.topology
        assert topo is not None
        self.topology = topo
        self.parent_idx = torch.tensor(topo.parent_anchor, device=self.device, dtype=torch.long)
        if self.clutches:
            self.static = build_ganglion_static_v31(topo, self.device)
            self.metameric_maps = build_metameric_maps(topo, self.device)
            net_cls = SelfBalancingTriGanglion if self.self_balancing else (TriClutchGanglion if self.tri_clutch else DualClutchGanglion)
            self.net = net_cls().to(self.device)
        else:
            self.static = build_ganglion_static(topo, self.device)
            self.net = CentipedeGanglion().to(self.device)
        self.es = RankAdam(self.net)
        self.es_rng = torch.Generator(device=self.device).manual_seed(soma.cfg["seed"] + 777)

        self.sampler = JudgeSampler(stream_data)
        self.evaluator = FusedChunkEvaluator(
            soma.model,
            soma.pad,
            self.device,
            lm_chunk=soma.cfg["lm_chunk"],
            tokenizer=tokenizer,
            holdout_examples=stream_data.get("holdout"),
        )
        self.state = self.net.initial_state(len(soma.weights.matrices), self.device)
        self.pop_pairs = pop_pairs
        self.judge_size = judge_size
        self.sigma = sigma
        self.lr = lr
        self.kl_weight_init = float(kl_weight)
        self.kl_weight = float(kl_weight)
        self.kl_target = float(kl_target)
        self.kl_max = float(kl_max)
        self.outer_kl_max = float(outer_kl_max)
        self.kl_adapt_rate = float(kl_adapt_rate)
        self.gear_reg = float(gear_reg)
        self.dec_anchor_ema = float(dec_anchor_ema)
        self.strict_rerollout = bool(strict_rerollout)
        self.chunk = 0
        self.last_base_kl = 0.0
        self.ratcheted_steps: set[int] = set()

        # Cumulative forward-pass & data budget counters
        self.soma_steps_run: int = 0
        self.es_eval_forwards: int = 0
        self.rerollout_chunks: int = 0
        self.proj_chunks: int = 0
        self.judge_examples_total: int = 0

        self._sync_soma_action_scale()

        # Static masks for clean segment telemetry
        depth = self.static[:, 0]
        roles = topo.matrix_role
        self._groups = {
            "early": depth < -1.0 / 3.0,
            "mid": depth.abs() <= 1.0 / 3.0,
            "late": depth > 1.0 / 3.0,
            "anchor": torch.tensor([r in ("o_proj", "down_proj") for r in roles], device=self.device),
            "attn_in": torch.tensor([r in ("q_proj", "k_proj", "v_proj") for r in roles], device=self.device),
            "mlp_in": torch.tensor([r in ("gate_proj", "up_proj") for r in roles], device=self.device),
        }

    def _sync_soma_action_scale(self) -> float:
        # Keep SOMA's inner LOO wave solver in its calibrated [1.0, 4.0] sweet spot (never strangling at 22.86x);
        # tighten inner action penalty ONLY if permanent Step-0 continuation KL exceeds 50% of outer_kl_max!
        cont_s0 = getattr(self.evaluator, "last_cont_step0_kl", 0.0)
        if self.outer_kl_max > 0.0 and cont_s0 > 0.5 * self.outer_kl_max:
            scale = min(4.0, max(1.0, cont_s0 / max(0.5 * self.outer_kl_max, 1e-6)))
        else:
            scale = 1.0
        self.soma.set_action_scale(scale)
        return scale

    def _effective_kl(self, eval_kl: float) -> float:
        # Guard ONLY permanent Step-0 general continuation manifold (cont_step0_kl: PPL, fluency, openness),
        # freeing decision_kl to grow across validated milestone ratchets without late saturation!
        if self.outer_kl_max > 0.0 and self.evaluator.last_cont_step0_kl > self.outer_kl_max:
            step0_breach = self.evaluator.last_cont_step0_kl - self.outer_kl_max
            return max(eval_kl, self.kl_max + step0_breach)
        return eval_kl

    @torch.no_grad()
    def _eval_model(self) -> tuple[float, float]:
        self.es_eval_forwards += 1
        j_nll, eval_kl = self.evaluator.eval_model(self.soma.model)
        return j_nll, self._effective_kl(eval_kl)

    @torch.no_grad()
    def _anchor_kl_only(self, *, advance_dec_ema: float = 0.0) -> float:
        self.es_eval_forwards += 1
        eval_kl = self.evaluator.anchor_kl_only(self.soma.model, advance_dec_ema=advance_dec_ema)
        return self._effective_kl(eval_kl)

    def _make_signal(self, step_rec: dict, base_kl: float) -> torch.Tensor:
        gain = sum(
            c * (pair[0][1] - pair[1][1]) / 2.0
            for c, pair in zip(step_rec["coefficients"], step_rec["trial_means"], strict=True)
        )
        kl_list = step_rec["kl"]
        mean_kl = sum(kl_list) / max(1, len(kl_list))
        pain = min(4.0, max(0.0, base_kl / max(self.kl_target, 1e-4)))
        snr = step_rec["snr"]
        scaled_snr = min(4.0, max(0.0, snr / 2.0)) if self.clutches else min(4.0, max(0.0, snr)) / 2.0
        signal = [
            max(-2.0, min(2.0, 10.0 * gain)),
            min(4.0, max(0.0, 5.0 * mean_kl)),
            scaled_snr,
            max(-1.0, min(1.0, step_rec["vec_align"])),
            pain,
        ]
        if self.clutches:
            co = step_rec["coefficients"]
            signal.extend((abs(co[3]) / max(sum(map(abs, co)), 1e-12),
                           min(1.0, max(0.0, step_rec["eta_opt"]))))
        if self.self_balancing:
            w_q, _ = self.pareto_weights()
            signal.append(2.0 * (w_q - 0.5))
        return torch.tensor(signal, device=self.device, dtype=torch.float32)

    def pareto_weights(self) -> tuple[float, float]:
        """Self-balancing Primal-Dual Softmax Lagrange weights `(w_quiz, w_cot)` with healthy-growth deadzone."""
        if not self.self_balancing:
            return 0.5, 0.5
        r_q = self.ema_quiz_rate
        r_c = self.ema_cot_rate
        u_q = 4.0 * max(0.0, -r_q) + 0.8 * max(0.0, r_c - r_q - 0.15)
        u_c = 4.0 * max(0.0, -r_c) + 0.8 * max(0.0, r_q - r_c - 0.15)
        diff = max(-6.0, min(6.0, u_q - u_c))
        w_q = max(0.25, min(0.75, 1.0 / (1.0 + math.exp(-diff))))
        return w_q, 1.0 - w_q

    def _control_inputs(self, state):
        if self.clutches:
            gears = torch.stack([state[f"gear_{c}"] for c in self.clutches], dim=-1)
            norms = torch.stack([state[f"prev_norm_{c}"] for c in self.clutches], dim=-1)
            return gears, norms
        return state["gear"].clone(), state["prev_norm"].clone()

    def _advance_control(self, conf, gear, skip, h, norm, signal, situation=None):
        if self.clutches:
            live = (situation,) if self.tri_clutch else ()
            *gears, skip, h = self.net(self.static, conf, *gear.unbind(-1), h, *norm.unbind(-1),
                                       signal, *live, self.metameric_maps)
            return torch.stack(gears, dim=-1), skip, h
        return self.net(self.static, conf, gear, skip, h, norm, signal)

    def _store_gears(self, state, gear):
        if self.clutches:
            state.update((f"gear_{c}", g) for c, g in zip(self.clutches, gear.unbind(-1), strict=True))
        else:
            state["gear"] = gear

    def _end_state(self, gear, skip, h, norm, signal, situation=None):
        if self.clutches:
            state = {}
            self._store_gears(state, gear)
            state.update(skip_mix=skip, h=h)
            state.update((f"prev_norm_{c}", n) for c, n in zip(self.clutches, norm.unbind(-1), strict=True))
            state["prev_signal"] = signal
            if self.tri_clutch:
                state["prev_situation"] = situation
            return state
        return dict(gear=gear, skip_mix=skip, h=h, prev_norm=norm, prev_signal=signal)

    def _set_soma_control(self, gear, skip):
        if self.tri_clutch:
            self.soma.set_tri_ganglion_control(*gear.unbind(-1), skip)
        elif self.dual_clutch:
            self.soma.set_dual_ganglion_control(gear[:, 0], gear[:, 1], skip)
        else:
            self.soma.set_ganglion_control(gear, skip)

    @torch.no_grad()
    def _execute_rollout(
        self,
        theta_vec: torch.Tensor,
        init_state: dict[str, torch.Tensor],
        pairs: list[tuple[list[dict], list[dict]]],
        *,
        bank_obs: FusedFactorBank | None = None,
        gear_scale: float = 1.0,
        gear_exp_scale: float | None = None,
        gear_desc_scale: float | None = None,
        fallback_start: dict[int, torch.Tensor] | None = None,
    ) -> tuple[list[dict], torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """Execute an exact on-policy SOMA rollout with identical install-norm observation."""
        s = self.soma
        w = s.weights
        nn.utils.vector_to_parameters(theta_vec, self.net.parameters())

        obs = (
            bank_obs
            if bank_obs is not None
            else FusedFactorBank(w, norm_only=True, fallback_start=fallback_start,
                                 dual_clutch=self.dual_clutch, tri_clutch=self.tri_clutch)
        )
        step_records: list[dict] = []
        applied_gears: list[torch.Tensor] = []
        applied_skips: list[torch.Tensor] = []

        gear, norm_prev = self._control_inputs(init_state)
        if self.dual_clutch and (gear_exp_scale is not None or gear_desc_scale is not None):
            gear_scale = gear.new_tensor((gear_scale if gear_exp_scale is None else gear_exp_scale,
                                          gear_scale if gear_desc_scale is None else gear_desc_scale))
        skip = init_state["skip_mix"].clone()
        h = init_state["h"].clone()
        sig_prev = init_state["prev_signal"].clone()
        situation = None
        previous_hook = s.step_situation_hook
        previous_observer = w.install_observer

        def advance(live=None):
            nonlocal gear, skip, h, situation
            situation = live
            gear, skip, h = self._advance_control(conf_before, gear, skip, h, norm_prev, sig_prev, live)
            eff_gear = gear * gear_scale
            applied_gears.append(eff_gear)
            applied_skips.append(skip)
            self._set_soma_control(eff_gear, skip)
            if live is not None and previous_hook is not None:
                previous_hook(live)

        w.install_observer = obs.observe_install
        if self.tri_clutch:
            s.step_situation_hook = advance
        try:
            for prop_rows, ver_rows in pairs:
                conf_before = w.confidence[self.parent_idx].clone()
                if not self.tri_clutch:
                    advance()

                obs.begin_step(len(w.matrices), self.device)
                rec = s.update([r["example"] for r in prop_rows], [r["example"] for r in ver_rows])
                self.soma_steps_run += 1
                norm_next = obs.end_step(conf_before, norm_prev, sig_prev, situation)
                sig_next = self._make_signal(rec, self.last_base_kl)

                norm_prev = norm_next
                sig_prev = sig_next
                step_records.append(dict(
                    propose_ids=[r["example"]["id"] for r in prop_rows],
                    verify_ids=[r["example"]["id"] for r in ver_rows],
                    propose_banks=[r["name"] for r in prop_rows],
                    verify_banks=[r["name"] for r in ver_rows],
                    **rec,
                ))
        finally:
            w.install_observer = previous_observer
            s.step_situation_hook = previous_hook

        gears_stack = torch.stack(applied_gears, dim=0)
        skips_stack = torch.stack(applied_skips, dim=0)
        end_state = self._end_state(applied_gears[-1].clone(), skip, h, norm_prev, sig_prev, situation)
        return step_records, gears_stack, skips_stack, end_state

    @torch.no_grad()
    def unroll_ganglion(
        self,
        theta_vec: torch.Tensor,
        init_state: dict[str, torch.Tensor],
        traces: list[StepTrace],
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        nn.utils.vector_to_parameters(theta_vec, self.net.parameters())
        gear, norm_prev = self._control_inputs(init_state)
        skip = init_state["skip_mix"].clone()
        h = init_state["h"].clone()
        gears_out = []
        skips_out = []
        for st in traces:
            gear, skip, h = self._advance_control(st.conf_before, gear, skip, h, st.norm_prev, st.signal_prev, st.situation)
            gears_out.append(gear)
            skips_out.append(skip)
        end_state = self._end_state(gear, skip, h, norm_prev, init_state["prev_signal"], traces[-1].situation)
        return torch.stack(gears_out, dim=0), torch.stack(skips_out, dim=0), end_state

    @torch.no_grad()
    def _find_projection_scale(self, bank: FusedFactorBank, gears_steps: torch.Tensor) -> float:
        for alpha_proj in (0.5, 0.25, 0.10, 0.0):
            bank.apply_gears(gears_steps * alpha_proj, commit_master=False)
            _, cand_kl = self._eval_model()
            if cand_kl <= self.kl_max or alpha_proj == 0.0:
                return float(alpha_proj)
        return 0.0

    @torch.no_grad()
    def run_chunk(
        self,
        pairs: list[tuple[list[dict], list[dict]]],
    ) -> tuple[list[dict], dict]:
        s = self.soma
        w = s.weights
        self.chunk += 1
        act_scale_used = self._sync_soma_action_scale()

        excluded = {r["example"]["id"] for prop, ver in pairs for r in (prop + ver)}
        excluded_prompts = {_prompt_key(r["example"]) for prop, ver in pairs for r in (prop + ver)}
        judge_examples = self.sampler.sample(self.chunk, self.judge_size, excluded, excluded_prompts)
        self.judge_examples_total += len(judge_examples)
        self.evaluator.prepare_chunk(judge_examples)
        baseline_j_nll, start_base_kl = self._eval_model()
        baseline_cot_nll = self.evaluator.last_cot_nll if self.tri_clutch and self.evaluator.has_cot_judge else None
        baseline_quiz_nll = self.evaluator.last_quiz_nll if self.self_balancing and self.evaluator.has_quiz_judge else None
        w_quiz_used, w_cot_used = self.pareto_weights()
        s_quiz_used = max(1e-6, self.ema_quiz_spread)
        s_cot_used = max(1e-6, self.ema_cot_spread)
        s_ref_used = max(1e-6, self.ema_gain_spread)
        self.last_base_kl = start_base_kl

        init_state = {k: v.clone() for k, v in self.state.items()}
        parent_theta = self.es.theta.clone()
        parent_es_state = self.es.state_dict()
        soma_start_meta = snapshot_soma_meta(s) if self.strict_rerollout else None

        bank = FusedFactorBank(w, dual_clutch=self.dual_clutch, tri_clutch=self.tri_clutch)
        parent_step_records, gears_parent, skips_parent, parent_end_state = self._execute_rollout(
            parent_theta,
            init_state,
            pairs,
            bank_obs=bank,
            gear_scale=1.0,
        )

        def eval_with_cot():
            j_nll, b_kl = self._eval_model()
            c_nll = self.evaluator.last_cot_nll if baseline_cot_nll is not None else 0.0
            q_nll = self.evaluator.last_quiz_nll if baseline_quiz_nll is not None else 0.0
            return j_nll, b_kl, c_nll, q_nll

        def cot_gain(cot_nll):
            return baseline_cot_nll - cot_nll if baseline_cot_nll is not None else 0.0

        def quiz_gain(quiz_nll):
            return baseline_quiz_nll - quiz_nll if baseline_quiz_nll is not None else 0.0

        def calc_reward(j_nll, b_kl, cot_nll, g_hist, quiz_nll=0.0):
            if not all(map(math.isfinite, (j_nll, b_kl, cot_nll, quiz_nll))):
                raise ValueError("Non-finite candidate Judge NLL or Base-KL")
            gain = baseline_j_nll - j_nll
            eff_gain = gain
            if self.self_balancing:
                if baseline_quiz_nll is not None and baseline_cot_nll is not None:
                    dq = quiz_gain(quiz_nll) * (s_ref_used / s_quiz_used)
                    dc = cot_gain(cot_nll) * (s_ref_used / s_cot_used)
                    hinge_q = max(0.0, -dq - 0.25 * s_ref_used)
                    hinge_c = max(0.0, -dc - 0.25 * s_ref_used)
                    eff_gain = w_quiz_used * dq + w_cot_used * dc - 1.35 * (
                        w_quiz_used * hinge_q + w_cot_used * hinge_c
                    )
                elif baseline_cot_nll is not None:
                    dc = cot_gain(cot_nll)
                    eff_gain = gain - 0.5 * max(0.0, -dc)
                elif baseline_quiz_nll is not None:
                    dq = quiz_gain(quiz_nll)
                    eff_gain = gain - 0.5 * max(0.0, -dq)
                if self.cot_guard_weight > 0.0:
                    eff_gain -= self.cot_guard_weight * max(0.0, -cot_gain(cot_nll))
                exp, cot, snap = g_hist.unbind(-1)
                reg_exp = (F.relu(exp - 1.15).square() + 0.35 * F.relu(0.80 - exp).square()).mean().item()
                reg_cot = (F.relu(cot - 1.25).square() + 0.35 * F.relu(0.75 - cot).square()).mean().item()
                reg_snap = (F.relu(snap - 1.25).square() + 0.35 * F.relu(0.75 - snap).square()).mean().item()
                reg = (reg_exp + reg_cot + reg_snap) / 3.0
            elif self.tri_clutch:
                eff_gain -= self.cot_guard_weight * max(0.0, -cot_gain(cot_nll))
                exp, cot, snap = g_hist.unbind(-1)
                reg_exp = (F.relu(exp - 1.15).square() + 0.35 * F.relu(0.80 - exp).square()).mean().item()
                reg_cot = (F.relu(cot - 1.20).square() + 0.35 * F.relu(0.80 - cot).square()).mean().item()
                reg_snap = (F.relu(snap - 1.20).square() + 0.15 * F.relu(0.30 - snap).square()).mean().item()
                reg = (reg_exp + reg_cot + reg_snap) / 3.0
            elif self.dual_clutch:
                exp, desc = g_hist.unbind(-1)
                reg_exp = F.relu(exp - 1.0).square().mean().item()
                reg_desc = (F.relu(desc - 1.15).square() + 0.35 * F.relu(0.85 - desc).square()).mean().item()
                reg = 0.5 * (reg_exp + reg_desc)
            else:
                reg = F.relu(g_hist - 1.0).square().mean().item()
            excess = max(0.0, b_kl - self.kl_max) if self.kl_max > 0.0 else 0.0
            kl_step_cost = max(0.0, b_kl - start_base_kl)
            rew = eff_gain - self.kl_weight * kl_step_cost - 12.0 * excess - self.gear_reg * reg
            if not math.isfinite(rew):
                raise ValueError("Non-finite chunk fitness")
            return rew, gain, eff_gain

        parent_j_nll, parent_b_kl, parent_cot_nll, parent_quiz_nll = eval_with_cot()
        parent_proj_scale = 1.0
        chunk_rerolled = False
        chunk_projected = False

        def reroll(theta, scale):
            bank.restore_masters(bank.chunk_start)
            restore_soma_meta(s, soma_start_meta)
            scales = dict(gear_exp_scale=scale, gear_desc_scale=scale) if self.dual_clutch else dict(gear_scale=scale)
            return self._execute_rollout(theta, init_state, pairs, fallback_start=bank.chunk_start, **scales)

        # If parent itself breaches the KL barrier, project back inside the Pinsker trust region
        if bank.has_any_active and self.kl_max > 0.0 and parent_b_kl > self.kl_max:
            chunk_projected = True
            p_scale = self._find_projection_scale(bank, gears_parent)
            if self.strict_rerollout:
                assert soma_start_meta is not None
                chunk_rerolled = True
                parent_step_records, gears_parent, skips_parent, parent_end_state = reroll(parent_theta, p_scale)
                parent_j_nll, parent_b_kl, parent_cot_nll, parent_quiz_nll = eval_with_cot()
                if p_scale > 0.0 and parent_b_kl > self.kl_max:
                    p_scale = 0.0
                    parent_step_records, gears_parent, skips_parent, parent_end_state = reroll(parent_theta, p_scale)
                    parent_j_nll, parent_b_kl, parent_cot_nll, parent_quiz_nll = eval_with_cot()
            else:
                gears_parent = gears_parent * p_scale
                bank.apply_gears(gears_parent, commit_master=True)
                parent_j_nll, parent_b_kl, parent_cot_nll, parent_quiz_nll = eval_with_cot()
                if p_scale > 0.0 and parent_b_kl > self.kl_max:
                    p_scale = 0.0
                    gears_parent = torch.zeros_like(gears_parent)
                    bank.apply_gears(gears_parent, commit_master=True)
                    parent_j_nll, parent_b_kl, parent_cot_nll, parent_quiz_nll = eval_with_cot()
                if len(gears_parent):
                    self._store_gears(parent_end_state, gears_parent[-1].clone())
            parent_proj_scale = p_scale

        parent_rew, parent_gain, parent_eff_gain = calc_reward(
            parent_j_nll, parent_b_kl, parent_cot_nll, gears_parent, parent_quiz_nll
        )
        parent_cont_step0_kl = self.evaluator.last_cont_step0_kl

        def judge_candidate(reward, gain, eff_gain, kl):
            kl_ok = self.kl_max <= 0.0 or kl <= self.kl_max + 1e-5
            if reward < parent_rew or not kl_ok:
                return False, False
            kl_rescue = self.kl_max > 0.0 and parent_b_kl > self.kl_max and kl_ok
            if kl_rescue or not self.anti_cowardice_gate or (gain > 0.0 and eff_gain > 0.0):
                return True, False
            return False, eff_gain > parent_eff_gain

        observation_keys = tuple(k for k in init_state if k.startswith("prev_"))
        transient_damped = False
        parent_end_masters = bank.snapshot_end_masters() if self.strict_rerollout else None
        soma_parent_end_meta = snapshot_soma_meta(s) if self.strict_rerollout else None

        noise = torch.randn((self.pop_pairs, len(parent_theta)), device=self.device, generator=self.es_rng)
        proj_scale = parent_proj_scale
        replay_nll_err = 0.0
        replay_kl_err = 0.0

        pop_quiz_gains: list[float] = []
        pop_cot_gains: list[float] = []
        if not bank.has_any_active:
            pop_rewards = []
            for eps in noise:
                for sign in (1.0, -1.0):
                    g_c, s_c, _ = self.unroll_ganglion(parent_theta + sign * self.sigma * eps, init_state, bank.steps)
                    r_c, _, _ = calc_reward(parent_j_nll, parent_b_kl, parent_cot_nll, g_c, parent_quiz_nll)
                    pop_rewards.append(r_c)
            self.es.step(pop_rewards, noise, self.sigma, self.lr)
            g_new, s_new, new_end = self.unroll_ganglion(self.es.theta, init_state, bank.steps)
            for key in observation_keys:
                new_end[key] = parent_end_state[key]
            new_b_kl, new_cot_nll, new_quiz_nll = parent_b_kl, parent_cot_nll, parent_quiz_nll
            new_rew, new_gain, new_eff_gain = calc_reward(parent_j_nll, new_b_kl, new_cot_nll, g_new, new_quiz_nll)
            # Zero host weight movement across all chunk steps provides zero validation signal; always roll back ES.
            accepted, transient_damped = False, False
            if accepted:
                self.state = new_end
                if len(g_new):
                    self._set_soma_control(g_new[-1], s_new[-1])
                nn.utils.vector_to_parameters(self.es.theta, self.net.parameters())
                chosen_gears = g_new
                chosen_skips = s_new
                committed_kl = new_b_kl
                committed_gain = new_gain
                step_records = parent_step_records
            else:
                self.es.load_state_dict(parent_es_state)
                nn.utils.vector_to_parameters(self.es.theta, self.net.parameters())
                if len(gears_parent):
                    self._set_soma_control(gears_parent[-1], skips_parent[-1])
                self.state = parent_end_state
                chosen_gears = gears_parent
                chosen_skips = skips_parent
                committed_kl = parent_b_kl
                committed_gain = parent_gain
                step_records = parent_step_records
            gains_spread = 0.0
            kls_spread = 0.0
        else:
            pop_rewards = []
            pop_gains = []
            pop_kls = []
            for eps in noise:
                for sign in (1.0, -1.0):
                    cand_theta = parent_theta + sign * self.sigma * eps
                    g_c, s_c, _ = self.unroll_ganglion(cand_theta, init_state, bank.steps)
                    bank.apply_gears(g_c, commit_master=False)
                    j_c, kl_c, cot_c, quiz_c = eval_with_cot()
                    r_c, gn_c, _ = calc_reward(j_c, kl_c, cot_c, g_c, quiz_c)
                    pop_rewards.append(r_c)
                    pop_gains.append(gn_c)
                    pop_kls.append(kl_c)
                    if baseline_quiz_nll is not None:
                        pop_quiz_gains.append(quiz_gain(quiz_c))
                    if baseline_cot_nll is not None:
                        pop_cot_gains.append(cot_gain(cot_c))

            self.es.step(pop_rewards, noise, self.sigma, self.lr)
            theta_new = self.es.theta.clone()
            g_screen, s_screen, screen_end = self.unroll_ganglion(theta_new, init_state, bank.steps)
            bank.apply_gears(g_screen, commit_master=False)
            screen_j_nll, screen_b_kl, new_cot_nll, new_quiz_nll = eval_with_cot()
            screen_rew, screen_gain, new_eff_gain = calc_reward(
                screen_j_nll, screen_b_kl, new_cot_nll, g_screen, new_quiz_nll
            )

            accepted = False
            new_rew = screen_rew
            new_gain = screen_gain
            new_b_kl = screen_b_kl

            if self.strict_rerollout:
                assert soma_start_meta is not None and parent_end_masters is not None and soma_parent_end_meta is not None
                if screen_rew >= parent_rew:
                    # Exact on-policy winning-candidate re-rollout from chunk_start + soma_start_meta
                    chunk_rerolled = True
                    new_step_records, chosen_new_gears, chosen_new_skips, new_end_state = reroll(theta_new, 1.0)
                    new_j_nll, new_b_kl, new_cot_nll, new_quiz_nll = eval_with_cot()
                    replay_nll_err = abs(new_j_nll - screen_j_nll)
                    replay_kl_err = abs(new_b_kl - screen_b_kl)
                    new_proj_scale = 1.0

                    if self.kl_max > 0.0 and new_b_kl > self.kl_max:
                        chunk_projected = True
                        n_scale = self._find_projection_scale(bank, g_screen)
                        new_step_records, chosen_new_gears, chosen_new_skips, new_end_state = reroll(theta_new, n_scale)
                        new_j_nll, new_b_kl, new_cot_nll, new_quiz_nll = eval_with_cot()
                        if n_scale > 0.0 and new_b_kl > self.kl_max:
                            n_scale = 0.0
                            new_step_records, chosen_new_gears, chosen_new_skips, new_end_state = reroll(theta_new, n_scale)
                            new_j_nll, new_b_kl, new_cot_nll, new_quiz_nll = eval_with_cot()
                        new_proj_scale = n_scale

                    new_rew, new_gain, new_eff_gain = calc_reward(
                        new_j_nll, new_b_kl, new_cot_nll, chosen_new_gears, new_quiz_nll
                    )
                    accepted, transient_damped = judge_candidate(new_rew, new_gain, new_eff_gain, new_b_kl)
                    if accepted or transient_damped:
                        if transient_damped:
                            for key in observation_keys:
                                parent_end_state[key] = new_end_state[key].clone()
                        self.state = new_end_state
                        chosen_gears = chosen_new_gears
                        chosen_skips = chosen_new_skips
                        committed_kl = new_b_kl
                        committed_gain = new_gain
                        proj_scale = new_proj_scale
                        step_records = new_step_records
                        nn.utils.vector_to_parameters(self.es.theta, self.net.parameters())

                if not (accepted or transient_damped):
                    # Full ES rollback + exact parent master & SOMA internal state restoration
                    self.es.load_state_dict(parent_es_state)
                    nn.utils.vector_to_parameters(self.es.theta, self.net.parameters())
                    for m_idx, start_t in bank.chunk_start.items():
                        if m_idx not in parent_end_masters:
                            parent_end_masters[m_idx] = start_t
                    bank.restore_masters(parent_end_masters)
                    restore_soma_meta(s, soma_parent_end_meta)
                    self.state = parent_end_state
                    chosen_gears = gears_parent
                    chosen_skips = skips_parent
                    committed_kl = parent_b_kl
                    committed_gain = parent_gain
                    proj_scale = parent_proj_scale
                    step_records = parent_step_records
            else:
                # Fast single-pass associative WaveField/FusedFactorBank commit (~15ms, saves 40s re-rollout & 3.8GB clone)
                cand_gears = g_screen
                cand_skips = s_screen
                cand_j_nll = screen_j_nll
                cand_b_kl = screen_b_kl
                cand_rew = screen_rew
                cand_gain = screen_gain
                cand_proj_scale = 1.0
                if self.kl_max > 0.0 and cand_b_kl > self.kl_max:
                    chunk_projected = True
                    n_scale = self._find_projection_scale(bank, g_screen)
                    cand_gears = g_screen * n_scale
                    bank.apply_gears(cand_gears, commit_master=False)
                    cand_j_nll, cand_b_kl, new_cot_nll, new_quiz_nll = eval_with_cot()
                    if n_scale > 0.0 and cand_b_kl > self.kl_max:
                        n_scale = 0.0
                        cand_gears = torch.zeros_like(g_screen)
                        bank.apply_gears(cand_gears, commit_master=False)
                        cand_j_nll, cand_b_kl, new_cot_nll, new_quiz_nll = eval_with_cot()
                    cand_proj_scale = n_scale
                    cand_rew, cand_gain, new_eff_gain = calc_reward(
                        cand_j_nll, cand_b_kl, new_cot_nll, cand_gears, new_quiz_nll
                    )

                new_rew, new_gain, new_b_kl = cand_rew, cand_gain, cand_b_kl
                accepted, transient_damped = judge_candidate(new_rew, new_gain, new_eff_gain, new_b_kl)
                if accepted or transient_damped:
                    bank.apply_gears(cand_gears, commit_master=True)
                    if len(cand_gears):
                        self._store_gears(screen_end, cand_gears[-1].clone())
                        self._set_soma_control(cand_gears[-1], cand_skips[-1])
                    for key in observation_keys:
                        screen_end[key] = parent_end_state[key].clone()
                    self.state = screen_end
                    chosen_gears = cand_gears
                    chosen_skips = cand_skips
                    committed_kl = new_b_kl
                    committed_gain = new_gain
                    proj_scale = cand_proj_scale
                    step_records = parent_step_records
                    nn.utils.vector_to_parameters(self.es.theta, self.net.parameters())
                else:
                    self.es.load_state_dict(parent_es_state)
                    nn.utils.vector_to_parameters(self.es.theta, self.net.parameters())
                    if self.clutches:
                        # Screening edited native weights only. The FP32 masters still hold the exact parent.
                        for m_idx in bank.chunk_start:
                            matrix = w.matrices[m_idx]
                            work = w._master_work(matrix.master)
                            if w.master_buffer is not None:
                                work.copy_(matrix.master)
                            matrix.parameter.copy_(matrix.native(work))
                            matrix.release_pages()
                    else:
                        bank.apply_gears(gears_parent, commit_master=True)
                    if len(gears_parent):
                        self._set_soma_control(gears_parent[-1], skips_parent[-1])
                    self.state = parent_end_state
                    chosen_gears = gears_parent
                    chosen_skips = skips_parent
                    committed_kl = parent_b_kl
                    committed_gain = parent_gain
                    proj_scale = parent_proj_scale
                    step_records = parent_step_records

            gains_spread = max(pop_gains) - min(pop_gains)
            kls_spread = max(pop_kls) - min(pop_kls)

        if transient_damped:
            # Keep the candidate's host update and the parent's controller trajectory for the next chunk.
            self.es.load_state_dict(parent_es_state)
            nn.utils.vector_to_parameters(self.es.theta, self.net.parameters())
            self.state = parent_end_state
            self._set_soma_control(gears_parent[-1], skips_parent[-1])

        if chunk_rerolled:
            self.rerollout_chunks += 1
        if chunk_projected:
            self.proj_chunks += 1

        # Post-commit re-measurement + rolling proximal decision window (eliminates frozen-wall reverse selection!)
        active_commit = bool(gains_spread > 0.0 or parent_j_nll != baseline_j_nll)
        decision_guard_kl = self.evaluator.last_cont_step0_kl
        if self.clutches and not (accepted or transient_damped):
            decision_guard_kl = parent_cont_step0_kl
        can_advance_dec = (
            active_commit
            and self.dec_anchor_ema > 0.0
            and (self.kl_max <= 0.0 or committed_kl <= self.kl_max + 1e-5)
            and (self.outer_kl_max <= 0.0 or decision_guard_kl <= self.outer_kl_max * 0.85)
        )
        post_commit_kl = self._anchor_kl_only(advance_dec_ema=self.dec_anchor_ema if can_advance_dec else 0.0)
        self.last_base_kl = post_commit_kl
        comm_cot_gain = cot_gain(new_cot_nll if accepted or transient_damped else parent_cot_nll)
        comm_quiz_gain = quiz_gain(new_quiz_nll if accepted or transient_damped else parent_quiz_nll)
        if self.self_balancing:
            first_cal = not self.spread_calibrated
            updated_any = False
            if active_commit and len(pop_gains) >= 2:
                m_g = sum(pop_gains) / len(pop_gains)
                std_g = math.sqrt(sum((x - m_g) ** 2 for x in pop_gains) / len(pop_gains))
                if std_g > 1e-8:
                    val_g = max(1e-6, std_g)
                    self.ema_gain_spread = val_g if first_cal else (0.85 * self.ema_gain_spread + 0.15 * val_g)
                    updated_any = True
            if len(pop_quiz_gains) >= 2:
                m_q = sum(pop_quiz_gains) / len(pop_quiz_gains)
                std_q = math.sqrt(sum((x - m_q) ** 2 for x in pop_quiz_gains) / len(pop_quiz_gains))
                if std_q > 1e-8:
                    val_q = max(1e-6, std_q)
                    self.ema_quiz_spread = val_q if first_cal else (0.85 * self.ema_quiz_spread + 0.15 * val_q)
                    updated_any = True
            if len(pop_cot_gains) >= 2:
                m_c = sum(pop_cot_gains) / len(pop_cot_gains)
                std_c = math.sqrt(sum((x - m_c) ** 2 for x in pop_cot_gains) / len(pop_cot_gains))
                if std_c > 1e-8:
                    val_c = max(1e-6, std_c)
                    self.ema_cot_spread = val_c if first_cal else (0.85 * self.ema_cot_spread + 0.15 * val_c)
                    updated_any = True
            if updated_any:
                self.spread_calibrated = True
            if active_commit:
                if baseline_quiz_nll is not None:
                    zq = max(-3.0, min(3.0, comm_quiz_gain / max(1e-6, self.ema_quiz_spread)))
                    self.ema_quiz_rate = 0.95 * self.ema_quiz_rate + 0.05 * zq
                if baseline_cot_nll is not None:
                    zc = max(-3.0, min(3.0, comm_cot_gain / max(1e-6, self.ema_cot_spread)))
                    self.ema_cot_rate = 0.95 * self.ema_cot_rate + 0.05 * zc
        self.state["prev_signal"] = self.state["prev_signal"].clone()
        self.state["prev_signal"][4] = min(4.0, max(0.0, post_commit_kl / max(self.kl_target, 1e-4)))
        if self.self_balancing:
            w_q_next, _ = self.pareto_weights()
            self.state["prev_signal"][7] = 2.0 * (w_q_next - 0.5)

        kl_w_used = self.kl_weight
        if self.kl_target > 0.0:
            rel_err = max(-2.0, min(2.0, (post_commit_kl - self.kl_target) / self.kl_target))
            self.kl_weight = max(0.05, min(2.50, self.kl_weight * math.exp(self.kl_adapt_rate * rel_err)))
        act_scale_next = self._sync_soma_action_scale()

        def _group_mean(vec: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
            return vec[mask].mean() if bool(mask.any()) else vec.mean()

        summary_gears = chosen_gears[..., -1] if self.clutches else chosen_gears
        mean_g = summary_gears.mean(dim=0)
        mean_s = chosen_skips.mean(dim=0)
        group_keys = tuple(self._groups.keys())
        stats = [
            *(_group_mean(mean_g, self._groups[k]) for k in group_keys),
            *(_group_mean(mean_s, self._groups[k]) for k in group_keys),
            summary_gears.min(),
            summary_gears.max(),
        ]
        for idx, _ in enumerate(self.clutches[:-1]):
            channel = chosen_gears[..., idx]
            mean_channel = channel.mean(dim=0)
            stats.extend(_group_mean(mean_channel, self._groups[k]) for k in group_keys)
            stats.extend((channel.min(), channel.max()))
        stat_vec = torch.stack(stats).tolist()
        n_gk = len(group_keys)
        res_bytes = bank.resident_bytes
        bank.clear()

        chunk_summary = dict(
            event="chunk",
            chunk=self.chunk,
            step=s.step,
            chunk_len=len(pairs),
            active_update_run=bool(gains_spread > 0.0 or parent_j_nll != baseline_j_nll),
            judge_nll_start=baseline_j_nll,
            judge_gain_parent=parent_gain,
            judge_gain_new=new_gain,
            judge_gain_committed=committed_gain,
            base_anchor_kl=committed_kl,
            post_commit_kl=float(post_commit_kl),
            cont_kl=float(self.evaluator.last_cont_kl),
            decision_kl=float(self.evaluator.last_decision_kl),
            kl_p95=float(self.evaluator.last_kl_p95),
            kl_max_pos=float(self.evaluator.last_kl_max_pos),
            step0_kl=float(self.evaluator.last_step0_kl),
            cont_step0_kl=float(self.evaluator.last_cont_step0_kl),
            dec_step0_kl=float(self.evaluator.last_dec_step0_kl),
            replay_nll_err=float(replay_nll_err),
            replay_kl_err=float(replay_kl_err),
            proj_scale=float(proj_scale),
            kl_weight=kl_w_used,
            kl_weight_next=self.kl_weight,
            action_scale=act_scale_used,
            action_scale_next=act_scale_next,
            reward_parent=parent_rew,
            reward_new=new_rew,
            reward_spread=max(pop_rewards) - min(pop_rewards),
            judge_nll_spread=gains_spread,
            anchor_kl_spread=kls_spread,
            accepted_new=bool(accepted),
            mean_gear={k: float(stat_vec[i]) for i, k in enumerate(group_keys)},
            mean_skip={k: float(stat_vec[n_gk + i]) for i, k in enumerate(group_keys)},
            min_gear=float(stat_vec[2 * n_gk]),
            max_gear=float(stat_vec[2 * n_gk + 1]),
            resident_factor_bytes=res_bytes,
            soma_steps_run=int(self.soma_steps_run),
            es_eval_forwards=int(self.es_eval_forwards),
            rerollout_chunks=int(self.rerollout_chunks),
            proj_chunks=int(self.proj_chunks),
            judge_examples_total=int(self.judge_examples_total),
        )
        if self.clutches:
            offset = 2 * n_gk + 2
            for c in self.clutches[:-1]:
                chunk_summary[f"mean_gear_{c}"] = dict(zip(group_keys, stat_vec[offset:offset+n_gk], strict=True))
                chunk_summary[f"min_gear_{c}"], chunk_summary[f"max_gear_{c}"] = stat_vec[offset+n_gk:offset+n_gk+2]
                offset += n_gk + 2
            for stat in ("mean", "min", "max"):
                chunk_summary[f"{stat}_gear_{self.clutches[-1]}"] = chunk_summary[f"{stat}_gear"]
            chunk_summary["transient_damped"] = bool(transient_damped)
        if self.tri_clutch:
            chunk_summary["cot_gain_committed"] = comm_cot_gain
        if self.self_balancing:
            w_q_next, _ = self.pareto_weights()
            chunk_summary.update(
                quiz_gain_committed=comm_quiz_gain,
                w_quiz=w_quiz_used,
                w_quiz_next=w_q_next,
                ema_quiz_rate=self.ema_quiz_rate,
                ema_cot_rate=self.ema_cot_rate,
            )
        return step_records, chunk_summary

    def state_dict(self) -> dict:
        ref_ratcheted = not torch.equal(self.evaluator.base_logp, self.evaluator.step0_logp)
        payload = dict(
            net=self.net.state_dict(),
            es=self.es.state_dict(),
            es_rng=self.es_rng.get_state(),
            state={k: v.clone() for k, v in self.state.items()},
            chunk=self.chunk,
            kl_weight=self.kl_weight,
            kl_max=self.kl_max,
            outer_kl_max=self.outer_kl_max,
            last_base_kl=self.last_base_kl,
            last_cont_step0_kl=float(self.evaluator.last_cont_step0_kl),
            last_dec_step0_kl=float(self.evaluator.last_dec_step0_kl),
            last_step0_kl=float(self.evaluator.last_step0_kl),
            ratcheted_steps=sorted(self.ratcheted_steps),
            soma_steps_run=self.soma_steps_run,
            es_eval_forwards=self.es_eval_forwards,
            rerollout_chunks=self.rerollout_chunks,
            proj_chunks=self.proj_chunks,
            judge_examples_total=self.judge_examples_total,
            evaluator_base_logp=(self.evaluator.base_logp.detach().cpu().clone() if ref_ratcheted else None),
        )
        if self.clutches:
            payload.update(coev_arch=self.coev_arch, anti_cowardice_gate=self.anti_cowardice_gate)
        elif self.anti_cowardice_gate:
            payload["anti_cowardice_gate"] = True
        if self.tri_clutch or self.cot_guard_weight != 0.0:
            payload["cot_guard_weight"] = self.cot_guard_weight
        if self.self_balancing:
            payload.update(
                ema_quiz_rate=self.ema_quiz_rate,
                ema_cot_rate=self.ema_cot_rate,
                ema_quiz_spread=self.ema_quiz_spread,
                ema_cot_spread=self.ema_cot_spread,
                ema_gain_spread=self.ema_gain_spread,
                spread_calibrated=self.spread_calibrated,
            )
        return payload

    def load_state_dict(self, payload: dict):
        if payload.get("coev_arch", "v2") != self.coev_arch:
            raise ValueError("Checkpoint co-evolution architecture differs from the engine")
        if payload["state"].keys() != self.state.keys():
            raise ValueError("Checkpoint controller clutch state differs from the engine")
        self.anti_cowardice_gate = payload.get("anti_cowardice_gate", bool(self.clutches))
        if self.tri_clutch or "cot_guard_weight" in payload:
            self.cot_guard_weight = float(payload["cot_guard_weight"])
        if self.self_balancing:
            self.ema_quiz_rate = float(payload["ema_quiz_rate"])
            self.ema_cot_rate = float(payload["ema_cot_rate"])
            self.ema_quiz_spread = float(payload["ema_quiz_spread"])
            self.ema_cot_spread = float(payload["ema_cot_spread"])
            self.ema_gain_spread = float(payload["ema_gain_spread"])
            self.spread_calibrated = bool(payload["spread_calibrated"])
        self.net.load_state_dict(payload["net"])
        self.es.load_state_dict(payload["es"])
        nn.utils.vector_to_parameters(self.es.theta, self.net.parameters())
        self.es_rng.set_state(payload["es_rng"])
        for k, v in payload["state"].items():
            self.state[k].copy_(v)
        self.chunk = int(payload["chunk"])
        self.kl_weight = float(payload["kl_weight"])
        if "kl_max" in payload:
            self.kl_max = float(payload["kl_max"])
        if "outer_kl_max" in payload:
            self.outer_kl_max = float(payload["outer_kl_max"])
        self.last_base_kl = float(payload["last_base_kl"])
        self.evaluator.last_cont_step0_kl = float(payload.get("last_cont_step0_kl", 0.0))
        self.evaluator.last_dec_step0_kl = float(payload.get("last_dec_step0_kl", 0.0))
        self.evaluator.last_step0_kl = float(payload.get("last_step0_kl", 0.0))
        self.ratcheted_steps = {int(x) for x in payload.get("ratcheted_steps", ())}
        self.soma_steps_run = int(payload.get("soma_steps_run", 0))
        self.es_eval_forwards = int(payload.get("es_eval_forwards", 0))
        self.rerollout_chunks = int(payload.get("rerollout_chunks", 0))
        self.proj_chunks = int(payload.get("proj_chunks", 0))
        self.judge_examples_total = int(payload.get("judge_examples_total", 0))
        if payload.get("evaluator_base_logp") is not None:
            self.evaluator.base_logp.copy_(payload["evaluator_base_logp"].to(self.device))
        elif self.clutches:
            self.evaluator.base_logp.copy_(self.evaluator.step0_logp)
        self._sync_soma_action_scale()


class TestTimeReflex:
    """Two-stage rocket Stage 2: transient test-time weight flexing using learned (I_d + \u0394B_\u2113) + CentipedeGanglion.

    Strictly leaves base model parameters and SOMA master weights 100% bitwise untouched on exit.
    """

    def __init__(self, soma, ganglion: CentipedeGanglion | DualClutchGanglion | TriClutchGanglion | None = None):
        if soma.variant != UNIFIED_VARIANT:
            raise ValueError("TestTimeReflex requires unified Soma instance")
        self.soma = soma
        if ganglion is None:
            controllers = {
                "v2": CentipedeGanglion,
                "v31": DualClutchGanglion,
                "v32": TriClutchGanglion,
                "v33": SelfBalancingTriGanglion,
            }
            ganglion = controllers[soma.coev_arch]().to(soma.device)
        self.ganglion = ganglion
        self.tri_clutch = isinstance(ganglion, TriClutchGanglion)
        expected_bdim = 8 if soma.coev_arch == "v33" else 7
        if self.tri_clutch != (soma.coev_arch in ("v32", "v33")) or (
            isinstance(ganglion, _MetamericGanglion) and ganglion.BROADCAST_DIM != expected_bdim
        ):
            raise ValueError("Test-time reflex clutch architecture differs from SOMA")
        if isinstance(ganglion, _MetamericGanglion):
            self.static = build_ganglion_static_v31(soma.weights.topology, soma.device)
            self.metameric_maps = build_metameric_maps(soma.weights.topology, soma.device)
        else:
            self.static = build_ganglion_static(soma.weights.topology, soma.device)
        self.parent_idx = torch.tensor(soma.weights.topology.parent_anchor, device=soma.device, dtype=torch.long)

    @contextmanager
    def _transient_hooks(self, base_factors: list, amplitudes: torch.Tensor):
        w = self.soma.weights
        active = {"scales": amplitudes}

        def make_hook(m_idx: int, m_obj, cand):
            def hook(_mod, args, kwargs, output):
                s_vec = active["scales"]
                if s_vec is None or cand is None:
                    return None
                amp = (m_obj.scale * s_vec[m_idx]).to(torch.float32)
                x = args[0] if args else kwargs["input"]
                dt = torch.bfloat16 if x.is_cuda else torch.float32
                if self.tri_clutch:
                    result = output.float()
                    for factor, scale in zip(cand, amp.unbind(), strict=True):
                        if factor is not None:
                            delta = (x.to(dt) @ factor.v.T.to(dt)) @ factor.u.T.to(dt)
                            result = torch.addcmul(result, delta.float(), scale)
                    return result.to(output.dtype)
                delta = (x.to(dt) @ cand.v.T.to(dt)) @ cand.u.T.to(dt)
                return torch.addcmul(output.float(), delta.float(), amp).to(output.dtype)
            return hook

        with ExitStack() as stack:
            targets = [
                mod for _, mod in self.soma.model.named_modules()
                if isinstance(mod, nn.Linear) and mod is not self.soma.model.get_output_embeddings()
            ]
            param_to_mod = {id(mod.weight): mod for mod in targets}
            for idx, (m_obj, cand) in enumerate(zip(w.matrices, base_factors, strict=True)):
                mod = param_to_mod[id(m_obj.parameter)]
                stack.callback(mod.register_forward_hook(make_hook(idx, m_obj, cand), with_kwargs=True).remove)
            try:
                yield active
            finally:
                active["scales"] = None

    @contextmanager
    def modulated_context(self, base_factors: list, scales: torch.Tensor):
        """Run generation or scoring under transient reflex modulation with 0.0 permanent weight mutation on exit."""
        with self._transient_hooks(base_factors, scales):
            yield self.soma.model

    @torch.no_grad()
    def solve(
        self,
        prompt_example: dict,
        verifier_fn: Callable[[nn.Module], float],
        *,
        generate_fn: Callable[[nn.Module], object] | None = None,
        budget: int = 6,
        alpha: float = 0.0025,
        seed: int = 42,
    ) -> dict:
        s = self.soma
        w = s.weights
        batch = batch_for([prompt_example], s.pad, s.device, s.cfg["lm_chunk"])
        cap = LayerInputCapture(unified=True)
        with cap.record(s.model, w.topology, batch):
            orig = forward(s.model, batch, weights=w, keep_reference=False, capture_error=True)
        nll_scale = orig.nll[:, 1].clamp_min(0.5)[batch.response_row, None]
        e_rel = orig.token_top_error / nll_scale
        w.token_inputs.clear()

        rng = torch.Generator(device=s.device).manual_seed(seed)
        plan, _, _ = s.knob_filter.plan(w.samples, w.difficulty, s.cfg["waves"], rng)
        gate = plan.aperture[3].sqrt()
        state = self.ganglion.initial_state(len(w.matrices), s.device)
        conf = w.confidence[self.parent_idx].clone()
        situation = compute_batch_situation(batch, orig) if self.tri_clutch else None

        def advance(signal):
            if self.tri_clutch:
                exp, cot, snap, skip, h = self.ganglion(
                    self.static, conf, state["gear_exp"], state["gear_cot"], state["gear_snap"], state["h"],
                    state["prev_norm_exp"], state["prev_norm_cot"], state["prev_norm_snap"],
                    signal, situation, self.metameric_maps,
                )
                state.update(gear_exp=exp, gear_cot=cot, gear_snap=snap, skip_mix=skip, h=h)
                return torch.stack((cot, snap), dim=-1), skip
            if isinstance(self.ganglion, DualClutchGanglion):
                exp, desc, skip, h = self.ganglion(
                    self.static, conf, state["gear_exp"], state["gear_desc"], state["h"],
                    state["prev_norm_exp"], state["prev_norm_desc"], signal, self.metameric_maps,
                )
                state.update(gear_exp=exp, gear_desc=desc, skip_mix=skip, h=h)
                return desc, skip
            gear, skip, h = self.ganglion(
                self.static, conf, state["gear"], state["skip_mix"], state["h"], state["prev_norm"], signal
            )
            state.update(gear=gear, skip_mix=skip, h=h)
            return gear, skip

        gear, skip = advance(state["prev_signal"])
        if self.tri_clutch:
            _, cot, snap = w.unified_descent_tri(batch, cap, e_rel, gate, step=1)
            base_factors = list(zip(cot, snap, strict=True))
        else:
            base_factors = w.unified_descent(batch, cap, e_rel, gate, skip, step=1, rank=8)
        cap.clear()

        clean_score = float(verifier_fn(s.model))
        best_score = clean_score
        best_scales = torch.zeros_like(gear)

        with self._transient_hooks(base_factors, best_scales) as active:
            for step_i in range(budget):
                if step_i == 0:
                    cand_scales = alpha * gear
                else:
                    eps = torch.randn(gear.shape, dtype=gear.dtype, device=s.device, generator=rng)
                    cand_scales = best_scales + (0.5 * alpha) * gear * eps
                active["scales"] = cand_scales
                val = float(verifier_fn(s.model))
                gain = val - best_score
                sig = torch.tensor([max(-2.0, min(2.0, 10.0 * gain)), 0.0, 0.5, 0.5, 0.0], device=s.device)
                if isinstance(self.ganglion, _MetamericGanglion):
                    # The reflex trials only the standalone descent wave at full step scale.
                    sig = torch.cat((sig, sig.new_ones(2)))
                    if self.ganglion.BROADCAST_DIM > 7:
                        sig = torch.cat((sig, sig.new_zeros(self.ganglion.BROADCAST_DIM - 7)))
                gear, skip = advance(sig)
                if val > best_score:
                    best_score = val
                    best_scales = cand_scales.clone()
            active["scales"] = None

        best_output = None
        if generate_fn is not None:
            with self.modulated_context(base_factors, best_scales):
                best_output = generate_fn(s.model)

        return dict(
            clean_score=clean_score,
            best_score=best_score,
            gain=best_score - clean_score,
            best_scales=best_scales,
            base_factors=base_factors,
            output=best_output,
        )
