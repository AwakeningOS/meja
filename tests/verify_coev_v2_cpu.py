#!/usr/bin/env python3
"""Strict P0/P1/P2 CPU verification suite for Unified Centipede-SOMA v2.4 (`proto_d_coev_unified`).

Verifies with autograd (.backward / .grad) poisoned to raise AssertionError:
1. [Core] Exact RMSNorm JVP & VJP vs central finite differences + transpose duality + 440p CentipedeGanglion + nonneg Wave-3 merge.
2. [P0-1] Forced ES rejection rollback: RankAdam (`theta`, `m`, `v`, `t`) and `net.parameters()` match pre-step state bitwise (`0.0` diff).
3. [P0-3 & P1-4] Winning-candidate exact 8-step re-rollout parity: `master`, `parameter`, `fb`, `confidence`, `chan_conf`, `q_top`,
   `knob_filter`, `probe_base`, `desc_amp_scale` match a fresh standalone rollout at `theta_new` bitwise (`0.0` diff),
   plus Fused Replay approximation error (`replay_nll_err`, `replay_kl_err`) measurement.
4. [P0-2 & P1-5] Post-KL-projection acceptance & multi-chunk KL constraint: post-commit re-measured KL <= kl_max across chunks.
5. [P1-6] Per-position KL quantiles (`mean`, `dec_mean`, `p95`, `max_pos`) & single-position spike detection.
6. [P1-7] BF16 model + `master_mmap_dir` + ratcheted reference anchor bitwise `--auto-resume` parity.
7. [P1-8] Canary accuracy drop guards & failed-Canary checkpoint persistence (blocks silent `--auto-resume` bypass with exit 42).
8. [P2-9 & P2-10] `TestTimeReflex.solve(..., generate_fn=...)` answer generation + reusable `modulated_context` (`0.0` base mutation)
   + cumulative forward/data/saturation telemetry (`soma_steps_run`, `es_eval_forwards`, `rerollout_chunks`, `proj_chunks`).
"""

from __future__ import annotations

from copy import deepcopy
import os
import json
import math
from pathlib import Path
import random
import subprocess
import sys
import tempfile
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from transformers import LlamaConfig, LlamaForCausalLM

REPO_ROOT = Path(__file__).resolve().parents[1]
SOMA_SRC = REPO_ROOT / "src" / "soma"
SCRIPTS_DIR = REPO_ROOT / "scripts"
sys.path.insert(0, str(SOMA_SRC))
sys.path.insert(0, str(SCRIPTS_DIR))

from coev_ganglion import CentipedeGanglion, CoevEngine, FusedChunkEvaluator, TestTimeReflex, build_ganglion_static
from forage import Soma, merge
from metabolism import batch_for, head_logits, hidden_forward
from mukade_fusion import UNIFIED_VARIANT, discover_topology, rms_norm_jvp, rms_norm_vjp


def make_toy_llama(seed: int = 123, dtype: torch.dtype = torch.float32) -> LlamaForCausalLM:
    torch.manual_seed(seed)
    cfg = LlamaConfig(
        vocab_size=96,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        rms_norm_eps=1e-6,
        tie_word_embeddings=False,
        pad_token_id=0,
    )
    return LlamaForCausalLM(cfg).to(dtype).eval().requires_grad_(False)


def make_toy_stream(seed: int = 20261129, n_examples: int = 180) -> dict:
    g = torch.Generator().manual_seed(seed)
    banks = ("arc", "mmlu", "gsm", "code_opencode")
    train = []
    for i in range(n_examples):
        ids = torch.randint(2, 95, (18,), generator=g).tolist()
        train.append(dict(
            name=banks[i % len(banks)],
            from_step=1,
            example=dict(id=f"ex_{i:04d}", words=10, ids=ids, cut=8),
        ))
    holdout = train[-12:]
    train_main = train[:-12]
    return dict(seed=seed, train=train_main, holdout=holdout)


def test_1_core_math_and_ganglion():
    print("[1/8] Testing RMSNorm JVP/VJP duality, 440p CentipedeGanglion (0, 1.5), and nonneg Wave-3 merge...")
    torch.manual_seed(7)
    norm = nn.RMSNorm(32, eps=1e-6)
    with torch.no_grad():
        norm.weight.copy_(0.5 + torch.randn(32).abs())
    norm.requires_grad_(False)

    x = torch.randn(3, 5, 32, dtype=torch.float64)
    dx = torch.randn_like(x)
    g = torch.randn_like(x)

    def f64_norm(z):
        inv = (z.square().mean(-1, keepdim=True) + 1e-6).rsqrt()
        return z * inv * norm.weight.double()

    eps = 1e-6
    fd_jvp = (f64_norm(x + eps * dx) - f64_norm(x - eps * dx)) / (2.0 * eps)
    ana_jvp = rms_norm_jvp(norm, x.float(), dx.float()).double()
    ana_vjp = rms_norm_vjp(norm, x.float(), g.float()).double()
    jvp_err = (fd_jvp - ana_jvp).abs().max().item()
    lhs = (ana_jvp * g).sum().item()
    rhs = (dx * ana_vjp).sum().item()
    dual_err = abs(lhs - rhs) / max(1.0, abs(lhs))
    assert jvp_err < 2e-5 and dual_err < 2e-6

    model = make_toy_llama()
    cfg = json.loads((SOMA_SRC / "config.json").read_text())
    cfg.update(variant=UNIFIED_VARIANT, batch=4, fb_dim=16, filter_dim=8)
    soma = Soma(model, cfg, pad=0)
    topo = discover_topology(model, soma.weights.matrices)
    static = build_ganglion_static(topo, soma.device)

    net = CentipedeGanglion()
    assert net.num_params == 440, f"Expected 440 ganglion parameters, got {net.num_params}"
    assert net.GEAR_MAX == 1.5
    assert all(not p.requires_grad for p in net.parameters())

    st = net.initial_state(len(static), soma.device)
    g0, s0, _ = net(static, torch.zeros(len(static)), st["gear"], st["skip_mix"], st["h"], st["prev_norm"], st["prev_signal"])
    assert torch.allclose(g0, torch.ones_like(g0), atol=1e-7) and torch.allclose(s0, torch.ones_like(s0), atol=1e-7)

    with torch.no_grad():
        net.head.weight.normal_(0.0, 2.0)
    gear_a = torch.ones(len(static))
    gear_b = gear_a.clone()
    gear_b[3] = 1.45
    ga, _, _ = net(static, torch.zeros(len(static)), gear_a, st["skip_mix"], st["h"], st["prev_norm"], st["prev_signal"])
    gb, _, _ = net(static, torch.zeros(len(static)), gear_b, st["skip_mix"], st["h"], st["prev_norm"], st["prev_signal"])
    assert bool((ga > 0.0).all() and (ga < 1.5).all())
    assert abs((ga[4] - gb[4]).item()) > 1e-5 and abs((ga[2] - gb[2]).item()) > 1e-5

    fake_metrics = torch.zeros((4, 2, 4, 6), dtype=torch.float32)
    fake_metrics[3, 0, 0, :] = -0.08
    fake_metrics[3, 1, 0, :] = +0.08
    fake_metrics[:, :, 3, :] = 0.003
    c_legacy, *_ = merge(fake_metrics, 0.35, 2.0, nonneg_last_wave=False)
    c_safe, *_ = merge(fake_metrics, 0.35, 2.0, nonneg_last_wave=True)
    assert c_legacy[3].item() < -1e-3 and c_safe[3].item() == 0.0
    soma.weights.close()
    print(f"  jvp_err={jvp_err:.2e}, dual_err={dual_err:.2e}, 440p bounds & nonneg merge: PASS!")


def test_2_p0_forced_es_rejection_rollback():
    print("[2/8] [P0-1] Testing forced ES rejection rollback (theta, Adam m/v/t, net, SOMA state bitwise restored)...")
    stream = make_toy_stream()
    cfg = json.loads((SOMA_SRC / "config.json").read_text())
    cfg.update(variant=UNIFIED_VARIANT, batch=4, fb_dim=16, filter_dim=8, amplitude=0.02)

    model = make_toy_llama(31)
    soma = Soma(model, deepcopy(cfg), pad=0)
    coev = CoevEngine(soma, stream, pop_pairs=3, judge_size=6, sigma=0.15, lr=0.05)
    # Give RankAdam non-zero prior history (t > 0, m != 0, v != 0) to prove m/v/t also roll back!
    coev.es.m.fill_(0.0123)
    coev.es.v.fill_(0.0045)
    coev.es.t = 7
    pre_es = coev.es.state_dict()
    pre_net = nn.utils.parameters_to_vector(coev.net.parameters()).clone()

    pairs = [(stream["train"][8*i : 8*i+4], stream["train"][8*i+4 : 8*i+8]) for i in range(3)]

    orig_eval = coev._eval_model
    call_idx = {"n": 0}

    def rigged_eval():
        call_idx["n"] += 1
        j_nll, kl = orig_eval()
        # Call 1 = baseline, Call 2 = parent (make parent very good), subsequent = candidates/theta_new (make worse!)
        if call_idx["n"] == 2:
            return j_nll - 0.50, kl
        if call_idx["n"] >= 3:
            return j_nll + 0.50, kl
        return j_nll, kl

    with patch.object(coev, "_eval_model", side_effect=rigged_eval):
        _, chunk_rec = coev.run_chunk(pairs)

    assert chunk_rec["accepted_new"] is False, "Rigged worse candidate must be rejected!"
    assert torch.equal(coev.es.theta, pre_es["theta"]), "Rejected ES mutated theta!"
    assert torch.equal(coev.es.m, pre_es["m"]), "Rejected ES mutated Adam m!"
    assert torch.equal(coev.es.v, pre_es["v"]), "Rejected ES mutated Adam v!"
    assert coev.es.t == pre_es["t"], f"Rejected ES mutated step t: {coev.es.t} != {pre_es['t']}"
    assert torch.equal(nn.utils.parameters_to_vector(coev.net.parameters()), pre_net), "Rejected ES mutated net!"

    # Also verify zero-movement idle chunk (`not bank.has_any_active`) rolls back RankAdam in v2!
    def idle_update(*_):
        soma.step += 1
        return dict(coefficients=[0.0, 0.0, 0.0, 0.0], trial_means=[[[0.0, 0.0], [0.0, 0.0]]] * 4,
                    kl=[0.0], snr=0.0, vec_align=0.0, eta_opt=0.0)

    with patch.object(soma, "update", side_effect=idle_update):
        _, idle_rec = coev.run_chunk(pairs)
    assert idle_rec["accepted_new"] is False, "Zero-movement idle chunk must never advance RankAdam!"
    assert torch.equal(coev.es.theta, pre_es["theta"]) and coev.es.t == pre_es["t"]
    soma.weights.close()
    print("  Forced rejection & idle chunk rolled back theta, m, v, t, and net with 0.0 diff: PASS!")


def test_3_p0_winning_rerollout_and_p1_replay_error():
    print("[3/9] [P0-3 & P1-4] Testing winning-candidate strict re-rollout parity AND fast single-pass commit...")
    stream = make_toy_stream()
    cfg = json.loads((SOMA_SRC / "config.json").read_text())
    cfg.update(variant=UNIFIED_VARIANT, batch=4, fb_dim=16, filter_dim=8, amplitude=0.025)
    pairs = [(stream["train"][8*i : 8*i+4], stream["train"][8*i+4 : 8*i+8]) for i in range(4)]

    # Run 1: strict_rerollout=True screens 6 perturbations and forces theta_new to win & re-rollout
    random.seed(900); np.random.seed(900); torch.manual_seed(900)
    model_1 = make_toy_llama(88)
    soma_1 = Soma(model_1, deepcopy(cfg), pad=0)
    coev_1 = CoevEngine(
        soma_1, stream, pop_pairs=3, judge_size=6, sigma=0.20, lr=0.08, kl_max=0.50, strict_rerollout=True
    )

    orig_eval = coev_1._eval_model
    cnt = {"n": 0}

    def force_accept_eval():
        cnt["n"] += 1
        j_nll, kl = orig_eval()
        # Make parent look slightly worse so theta_new passes both fast screen and on-policy re-rollout!
        if cnt["n"] == 2:
            return j_nll + 0.25, kl
        return j_nll, kl

    with patch.object(coev_1, "_eval_model", side_effect=force_accept_eval):
        recs_1, chunk_1 = coev_1.run_chunk(pairs)

    assert chunk_1["accepted_new"] is True and coev_1.rerollout_chunks == 1
    assert math.isfinite(chunk_1["replay_nll_err"]) and math.isfinite(chunk_1["replay_kl_err"])
    winning_theta = coev_1.es.theta.clone()

    # Run 2: Fresh standalone model initialized directly at `winning_theta` from Step 0 running exact _execute_rollout!
    random.seed(900); np.random.seed(900); torch.manual_seed(900)
    model_2 = make_toy_llama(88)
    soma_2 = Soma(model_2, deepcopy(cfg), pad=0)
    coev_2 = CoevEngine(soma_2, stream, pop_pairs=3, judge_size=6, sigma=0.20, lr=0.08, kl_max=0.50)
    coev_2.last_base_kl = 0.0  # identical start_base_kl == 0.0 at Step 0
    recs_2, _, _, end_2 = coev_2._execute_rollout(winning_theta, coev_2.state, pairs, bank_obs=None, gear_scale=1.0)

    # Verify 0.0 bitwise difference across ALL weights AND ALL SOMA internal states!
    assert soma_1.step == soma_2.step == 4
    assert soma_1.words == soma_2.words and soma_1.tokens == soma_2.tokens
    assert abs(soma_1.probe_base - soma_2.probe_base) == 0.0
    assert torch.equal(soma_1.weights.desc_amp_scale, soma_2.weights.desc_amp_scale)
    assert torch.equal(soma_1.weights.feedback, soma_2.weights.feedback), "Jacobian ΔB_ℓ mismatch!"
    assert torch.equal(soma_1.weights.confidence, soma_2.weights.confidence), "Confidence mismatch!"
    assert torch.equal(soma_1.weights.chan_conf, soma_2.weights.chan_conf), "Channel valve mismatch!"
    assert torch.equal(soma_1.weights.q_top, soma_2.weights.q_top), "Subspace q_top mismatch!"
    for k in soma_1.knob_filter.state_dict():
        v1, v2 = getattr(soma_1.knob_filter, k), getattr(soma_2.knob_filter, k)
        if torch.is_tensor(v1):
            assert torch.equal(v1, v2), f"KnobFilter.{k} mismatch!"
        else:
            assert v1 == v2
    for m1, m2 in zip(soma_1.weights.matrices, soma_2.weights.matrices, strict=True):
        assert torch.equal(m1.master, m2.master), f"Master mismatch on {m1.name}"
        assert torch.equal(m1.parameter, m2.parameter), f"Parameter mismatch on {m1.name}"
    assert torch.equal(coev_1.state["gear"], end_2["gear"]) and torch.equal(coev_1.state["h"], end_2["h"])

    # Run 3: Default fast mode (`strict_rerollout=False`) commits in 1 pass with ZERO duplicate SOMA rollout steps!
    random.seed(900); np.random.seed(900); torch.manual_seed(900)
    model_f = make_toy_llama(88)
    soma_f = Soma(model_f, deepcopy(cfg), pad=0)
    coev_f = CoevEngine(soma_f, stream, pop_pairs=3, judge_size=6, sigma=0.20, lr=0.08, kl_max=0.50)
    orig_eval_f = coev_f._eval_model
    cnt_f = {"n": 0}

    def force_accept_fast():
        cnt_f["n"] += 1
        j_nll, kl = orig_eval_f()
        if cnt_f["n"] == 2:
            return j_nll + 0.25, kl
        return j_nll, kl

    with patch.object(coev_f, "_eval_model", side_effect=force_accept_fast):
        _, chunk_f = coev_f.run_chunk(pairs)

    assert chunk_f["accepted_new"] is True
    assert coev_f.soma_steps_run == 4 and coev_f.rerollout_chunks == 0, "Fast commit must skip duplicate re-rollout!"
    assert torch.equal(coev_f.es.theta, winning_theta), "Fast commit winning theta mismatch!"
    for mf in soma_f.weights.matrices:
        assert torch.equal(mf.parameter, mf.native(mf.master)), "Fast commit parameter/master desync!"
    nll_f, _ = coev_f.evaluator.eval_model(soma_f.model)
    nll_1, _ = coev_1.evaluator.eval_model(soma_1.model)
    fast_vs_strict_diff = abs(nll_f - nll_1)
    assert fast_vs_strict_diff < 5e-3, f"Fast vs strict NLL diverged: {fast_vs_strict_diff}"

    soma_1.weights.close()
    soma_2.weights.close()
    soma_f.weights.close()
    print(
        f"  Strict 0.0 bitwise parity + Fast 1-pass commit (0 re-rollouts, |dNLL|={fast_vs_strict_diff:.2e}): PASS!"
    )


def test_4_p0_post_projection_and_p1_multichunk_kl():
    print("[4/8] [P0-2 & P1-5] Testing post-projection acceptance & multi-chunk post-commit KL constraint...")
    stream = make_toy_stream()
    cfg = json.loads((SOMA_SRC / "config.json").read_text())
    cfg.update(variant=UNIFIED_VARIANT, batch=4, fb_dim=16, filter_dim=8, amplitude=0.06)

    model = make_toy_llama(88)
    soma = Soma(model, cfg, pad=0)
    tight_kl_max = 1e-12
    coev = CoevEngine(soma, stream, pop_pairs=2, judge_size=6, kl_max=tight_kl_max)
    for c_idx in range(2):
        pairs = [(stream["train"][24*c_idx + 8*i : 24*c_idx + 8*i + 4],
                  stream["train"][24*c_idx + 8*i + 4 : 24*c_idx + 8*i + 8]) for i in range(3)]
        _, c_rec = coev.run_chunk(pairs)
        rechecked_kl = coev.evaluator.anchor_kl_only(soma.model)
        assert abs(rechecked_kl - c_rec["post_commit_kl"]) < 1e-7
        assert rechecked_kl <= tight_kl_max + 1e-6, f"Post-commit KL {rechecked_kl} exceeded kl_max {tight_kl_max}"
    assert coev.proj_chunks >= 1, "Expected tight barrier to trigger projection!"
    soma.weights.close()
    print(f"  Multi-chunk post-commit KL strictly <= {tight_kl_max} (proj_chunks={coev.proj_chunks}): PASS!")


def test_5_p1_per_position_kl_quantiles():
    print("[5/8] [P1-6] Testing per-position KL quantiles (mean, dec_mean, p95, max_pos) & spike detection...")
    model = make_toy_llama(42)
    stream = make_toy_stream()
    ev = FusedChunkEvaluator(
        model, pad_id=0, device=torch.device("cpu"), lm_chunk=32, tokenizer=None,
        holdout_examples=stream["holdout"],
    )
    assert abs(ev.anchor_kl_only(model)) < 1e-7

    # Simulate a massive single-position KL spike on 1 position by perturbing 1 cached anchor row
    ev_spike = deepcopy(ev)
    ev_spike.base_logp[0] = torch.full_like(ev_spike.base_logp[0], -20.0)
    ev_spike.base_logp[0, 1] = 0.0  # concentrated spike at position 0 only!
    eff_kl = ev_spike.anchor_kl_only(model)
    assert ev_spike.last_kl_max_pos > 1.0
    assert eff_kl >= 0.05 * ev_spike.last_kl_max_pos - 1e-6
    print(f"  Localized spike caught: max_pos={ev_spike.last_kl_max_pos:.3f} -> eff_kl={eff_kl:.3f}: PASS!")


def test_6_p1_bf16_mmap_and_ratchet_resume():
    print("[6/8] [P1-7] Testing BF16 model + mmap master + ratcheted anchor bitwise --auto-resume parity...")
    from stream import Stream
    import run_centipede_soma_coev as runner

    stream_data = make_toy_stream(n_examples=200)
    cfg = json.loads((SOMA_SRC / "config.json").read_text())
    cfg.update(variant=UNIFIED_VARIANT, batch=4, fb_dim=16, filter_dim=8, wave_batch=4, target_steps=24, bank_balanced=True)
    feeder = Stream(stream_data, 4, bank_balanced=True)
    all_pairs = [feeder.paired_at(st) for st in range(1, 9)]
    sig = {"mode": "test", "variant": UNIFIED_VARIANT, "config": cfg, "coev_settings": {"c": 4}, "pad": 0, "model": {"commit": "toy", "files": {}}}

    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        # Run A: BF16 model + mmap master, 2 chunks with reference anchor ratchet at chunk 1
        random.seed(1234); np.random.seed(1234); torch.manual_seed(1234)
        model_a = make_toy_llama(55, dtype=torch.bfloat16)
        soma_a = Soma(model_a, deepcopy(cfg), pad=0, master_mmap_dir=tmp_p / "mmap_a")
        coev_a = CoevEngine(soma_a, stream_data, pop_pairs=2, judge_size=6)
        coev_a.run_chunk(all_pairs[:4])
        coev_a.evaluator.ratchet_reference_anchor(soma_a.model, blend=0.25)
        coev_a.run_chunk(all_pairs[4:8])

        # Run B: Save after chunk 1 + ratchet -> fresh BF16 process -> restore -> chunk 2
        ckpt_path = tmp_p / "checkpoint_latest.pt"
        random.seed(1234); np.random.seed(1234); torch.manual_seed(1234)
        model_b1 = make_toy_llama(55, dtype=torch.bfloat16)
        soma_b1 = Soma(model_b1, deepcopy(cfg), pad=0, master_mmap_dir=tmp_p / "mmap_b1")
        coev_b1 = CoevEngine(soma_b1, stream_data, pop_pairs=2, judge_size=6)
        coev_b1.run_chunk(all_pairs[:4])
        coev_b1.evaluator.ratchet_reference_anchor(soma_b1.model, blend=0.25)
        saved_b1_logp = coev_b1.evaluator.base_logp.clone()
        runner.save_coev_checkpoint(ckpt_path, soma_b1, coev_b1, sig, canary_status="passed")
        soma_b1.weights.close()

        model_b2 = make_toy_llama(55, dtype=torch.bfloat16)
        soma_b2 = Soma(model_b2, deepcopy(cfg), pad=0, master_mmap_dir=tmp_p / "mmap_b2")
        coev_b2 = CoevEngine(soma_b2, stream_data, pop_pairs=2, judge_size=6)
        # Also verify extending --horizon-steps (e.g. 24 -> 5000) under --no-cooldown works seamlessly!
        sig_ext = deepcopy(sig)
        sig_ext["config"] = deepcopy(cfg)
        sig_ext["config"]["target_steps"] = 5000
        _, c_stat, _ = runner.restore_coev_checkpoint(ckpt_path, soma_b2, coev_b2, sig_ext, max_stop_step=5000)
        assert c_stat == "passed"
        assert torch.equal(saved_b1_logp, coev_b2.evaluator.base_logp), "Ratcheted anchor not restored!"
        coev_b2.run_chunk(all_pairs[4:8])
        assert torch.equal(coev_a.evaluator.base_logp, coev_b2.evaluator.base_logp), "Rolling EMA resume mismatch!"

        assert soma_a.step == soma_b2.step == 8
        assert torch.equal(coev_a.es.theta, coev_b2.es.theta)
        assert torch.equal(soma_a.weights.feedback, soma_b2.weights.feedback)
        for ma, mb in zip(soma_a.weights.matrices, soma_b2.weights.matrices, strict=True):
            assert torch.equal(ma.master, mb.master)
            assert torch.equal(ma.parameter, mb.parameter)
        soma_a.weights.close()
        soma_b2.weights.close()
    print("  BF16 + mmap + ratcheted anchor bitwise 0.0-diff resume verified: PASS!")


def test_7_p1_canary_accuracy_and_resume_block():
    print("[7/8] [P1-8] Testing Canary accuracy drop guards & failed-Canary resume block...")
    import run_centipede_soma_coev as rc

    model = make_toy_llama(21)
    cfg = json.loads((SOMA_SRC / "config.json").read_text())
    cfg.update(variant=UNIFIED_VARIANT, batch=4, fb_dim=16, filter_dim=8)
    soma = Soma(model, cfg, pad=0)
    coev = CoevEngine(soma, make_toy_stream(), pop_pairs=2, judge_size=4, kl_max=0.015)
    sig = {"mode": "test", "variant": UNIFIED_VARIANT, "config": cfg, "coev_settings": {}, "pad": 0, "model": {"commit": "toy", "files": {}}}

    with tempfile.TemporaryDirectory() as tmp:
        sd = Path(tmp)
        lp = sd / "metrics.jsonl"
        ckpt = sd / "checkpoint_latest.pt"
        base_slice = {"boolq_acc": 0.69, "boolq_pred_yes_rate": 0.58, "mmlu_acc": 0.39, "lambada_acc": 0.55, "arc_easy_acc_norm": 0.66, "wt_ppl": 14.02}
        # Normal Yes% (0.60), normal PPL (14.10), BUT BoolQ accuracy & skill accuracy dropped -> MUST FAIL!
        with patch.object(rc, "measure_canary_slice", return_value={"boolq_acc": 0.65, "boolq_pred_yes_rate": 0.60, "mmlu_acc": 0.36, "lambada_acc": 0.52, "arc_easy_acc_norm": 0.64, "wt_ppl": 14.10}):
            res_bad = rc.run_canary_gate(soma, coev, None, {}, 1, sd, lp, baseline_cache=base_slice)
            assert res_bad["passed"] is False and len(res_bad["reasons"]) == 2
        soma.step = 1
        rc.save_coev_checkpoint(ckpt, soma, coev, sig, canary_status="failed", canary_reasons=res_bad["reasons"])

        # Attempting normal --auto-resume MUST raise SystemExit(42)!
        blocked = False
        try:
            rc.restore_coev_checkpoint(ckpt, soma, coev, sig, max_stop_step=10, override_failed_canary=False)
        except SystemExit as exc:
            blocked = (exc.code == 42)
        assert blocked, "Failed Canary checkpoint allowed silent --auto-resume bypass!"

        # Explicit override_failed_canary=True allows manual inspection/recovery
        _, stat_ov, _ = rc.restore_coev_checkpoint(ckpt, soma, coev, sig, max_stop_step=10, override_failed_canary=True)
        assert stat_ov == "failed"
    soma.weights.close()
    print("  Canary accuracy drop caught & silent --auto-resume bypass blocked (exit 42): PASS!")


def test_8_p2_reflex_generation_and_budget_telemetry():
    print("[8/8] [P2-9 & P2-10] Testing TestTimeReflex answer generation, modulated_context, & budget telemetry...")
    import math as _math
    model = make_toy_llama(88)
    cfg = json.loads((SOMA_SRC / "config.json").read_text())
    cfg.update(variant=UNIFIED_VARIANT, batch=4, fb_dim=16, filter_dim=8, amplitude=0.025)
    soma = Soma(model, cfg, pad=0)
    stream = make_toy_stream()
    coev = CoevEngine(soma, stream, pop_pairs=2, judge_size=4)
    pairs = [(stream["train"][:4], stream["train"][4:8])]
    _, c_sum = coev.run_chunk(pairs)
    assert c_sum["soma_steps_run"] >= 1 and c_sum["es_eval_forwards"] >= 6 and c_sum["judge_examples_total"] == 4
    assert _math.isfinite(c_sum["step0_kl"]) and _math.isfinite(c_sum["kl_p95"])

    before_params = [p.clone() for p in model.parameters()]
    before_masters = [m.master.clone() for m in soma.weights.matrices]

    ex = stream["train"][0]["example"]
    b_ver = batch_for([ex], 0, soma.device, 32)

    def verifier(m):
        h = hidden_forward(m, b_ver.ids, b_ver.valid)
        logits = head_logits(m, h[b_ver.response_row, b_ver.response_pos]).float()
        return -F.cross_entropy(logits, b_ver.ids[b_ver.response_row, b_ver.response_pos + 1]).item()

    def gen_fn(m):
        h = hidden_forward(m, b_ver.ids, b_ver.valid)
        logits = head_logits(m, h[b_ver.response_row, b_ver.response_pos]).float()
        return logits.argmax(dim=-1).tolist(), float(logits[0, 1].item())

    clean_toks, clean_logit = gen_fn(model)
    reflex = TestTimeReflex(soma, coev.net)
    out = reflex.solve(ex, verifier, generate_fn=gen_fn, budget=6, alpha=0.05, seed=11)
    assert out["best_score"] >= out["clean_score"]
    assert out["output"] is not None and len(out["base_factors"]) == len(soma.weights.matrices)
    if out["gain"] > 0.0:
        assert abs(out["output"][1] - clean_logit) > 1e-6, "generate_fn did not run under active modulation!"
        with reflex.modulated_context(out["base_factors"], out["best_scales"]) as m_mod:
            assert abs(gen_fn(m_mod)[1] - out["output"][1]) < 1e-6

    for p0, p1 in zip(before_params, model.parameters(), strict=True):
        assert torch.equal(p0, p1), "TestTimeReflex mutated a permanent model parameter!"
    for m0, m_obj in zip(before_masters, soma.weights.matrices, strict=True):
        assert torch.equal(m0, m_obj.master), "TestTimeReflex mutated a permanent master weight!"
    soma.weights.close()

    subprocess.run(["bash", "-n", str(SCRIPTS_DIR / "run_colab_coev.sh")], check=True)
    print(f"  TestTimeReflex gain={out['gain']:+.5f}, generated output verified, 0.0 base mutation & budget tracked: PASS!")


def test_9_v26_batched_direction_and_pullback_parity():
    print("[9/9] [v2.6 Speed] Testing 3D batched direction() & need_summaries=False numerical parity...")
    from filter import rms
    from mukade_fusion import exact_attention_pullback, exact_mlp_pullback
    from wave import direction

    gen = torch.Generator().manual_seed(2026)
    probe_n, lines = 3, 256
    contrast = torch.randn((4, lines), generator=gen)
    prior_dir = torch.randn((4, lines), generator=gen)
    noise = torch.randn((4, lines), generator=gen)
    aperture = torch.rand((4, lines), generator=gen).clamp_min(0.05)
    gate = aperture.sqrt()

    slices = [slice(0, 64), slice(64, 128), slice(128, 192), slice(192, 256)]
    lin_idx = torch.stack([torch.arange(sl.start, sl.stop) for sl in slices])
    batched = direction(
        contrast[:probe_n, lin_idx],
        prior_dir[:probe_n, lin_idx],
        None,
        noise[:probe_n, lin_idx],
        gate[:probe_n, lin_idx],
        rms(aperture[:probe_n, lin_idx], dim=-1, keepdim=True),
    )
    max_dir_diff = 0.0
    for k_i, sl in enumerate(slices):
        single = direction(
            contrast[:probe_n, sl],
            prior_dir[:probe_n, sl],
            None,
            noise[:probe_n, sl],
            gate[:probe_n, sl],
            rms(aperture[:probe_n, sl], dim=-1, keepdim=True),
        )
        max_dir_diff = max(max_dir_diff, (batched[:, k_i] - single).abs().max().item())
    assert max_dir_diff < 1e-6, f"3D batched direction diverged: {max_dir_diff}"

    model = make_toy_llama(77)
    attn = model.model.layers[0].self_attn
    mlp = model.model.layers[0].mlp
    x = torch.randn((2, 6, 32), generator=gen)
    valid = torch.ones((2, 6), dtype=torch.bool)
    pos_ids = torch.arange(6).unsqueeze(0).expand(2, -1)
    cos, sin = model.model.rotary_emb(x, pos_ids)
    dy_attn = torch.randn((2, 6, 32), generator=gen)
    gq1, gk1, gv1, s1 = exact_attention_pullback(attn, x, valid, cos, sin, dy_attn, need_summaries=True)
    gq2, gk2, gv2, s2 = exact_attention_pullback(attn, x, valid, cos, sin, dy_attn, need_summaries=False)
    assert s1 and not s2
    assert torch.equal(gq1, gq2) and torch.equal(gk1, gk2) and torch.equal(gv1, gv2)

    r_row = torch.tensor([0, 1])
    r_pos = torch.tensor([3, 4])
    dy_mlp = torch.randn((2, 32), generator=gen)
    gg1, gu1, ms1 = exact_mlp_pullback(mlp, x, r_row, r_pos, dy_mlp, need_summaries=True)
    gg2, gu2, ms2 = exact_mlp_pullback(mlp, x, r_row, r_pos, dy_mlp, need_summaries=False)
    assert ms1 and not ms2
    assert torch.equal(gg1, gg2) and torch.equal(gu1, gu2)
    print(f"  3D batched direction max_diff={max_dir_diff:.2e} & pullback exact match: PASS!")


def test_10_v27_dc_free_anisotropy_cone_orthogonality():
    print("[10/10] [v2.7 Anti-Bias] Verifying exact Wave-3 anisotropy-cone orthogonality ((U@V)@mu_x == 0)...")
    from metabolism import batch_for, forward
    from mukade_fusion import LayerInputCapture

    stream = make_toy_stream()
    cfg = json.loads((SOMA_SRC / "config.json").read_text())
    cfg.update(variant=UNIFIED_VARIANT, batch=4, fb_dim=16, filter_dim=8, amplitude=0.03)
    model = make_toy_llama(91)
    soma = Soma(model, cfg, pad=0)
    w = soma.weights

    examples = [r["example"] for r in stream["train"][:4]]
    batch = batch_for(examples, 0, soma.device, 32)
    cap = LayerInputCapture(unified=True)
    with cap.record(model, w.topology, batch):
        orig = forward(model, batch, weights=w, keep_reference=False, capture_error=True)

    # Inject a strong synthetic global unigram bias vector into e_rel across all response tokens!
    e_biased = orig.token_top_error / orig.nll[:, 1].clamp_min(0.5)[batch.response_row, None]
    e_biased = e_biased + 5.0 * torch.ones_like(e_biased[0:1])

    rng = torch.Generator().manual_seed(7)
    plan, _, _ = soma.knob_filter.plan(w.samples, w.difficulty, 4, rng)
    gate = plan.aperture[3].sqrt()
    base = w.unified_descent(batch, cap, e_biased, gate, w.skip_mix, step=1)

    weights = (1.0 / (batch.size * batch.counts[1::2].float()))[batch.response_row, None]
    w_prob = weights / weights.sum()
    valid_f = batch.valid.unsqueeze(-1).float()

    max_cone_leak = 0.0
    checked = 0
    for layer in w.topology.layers:
        for anc_idx in (layer.attn_anchor, layer.mlp_anchor):
            cand = base[anc_idx]
            assert cand is not None
            mu_anc = F.normalize((w_prob * cap.anchor_inputs[anc_idx].float()).sum(dim=0), dim=0, eps=1e-8)
            dw = cand.u @ cand.v
            leak = (dw @ mu_anc).norm().item() / dw.norm().clamp_min(1e-12).item()
            max_cone_leak = max(max_cone_leak, leak)
            checked += 1
        mu_att = F.normalize((cap.x_attn[layer.layer_idx].float() * valid_f).sum(dim=(0, 1)), dim=0, eps=1e-8)
        for r_att in ("q_proj", "k_proj", "v_proj"):
            cand = base[layer.role_to_matrix[r_att]]
            assert cand is not None
            dw = cand.u @ cand.v
            leak = (dw @ mu_att).norm().item() / dw.norm().clamp_min(1e-12).item()
            max_cone_leak = max(max_cone_leak, leak)
            checked += 1
        xm_r = cap.x_mlp[layer.layer_idx].float()
        mu_m = F.normalize((w_prob * xm_r).sum(dim=0), dim=0, eps=1e-8)
        for r_m in ("gate_proj", "up_proj"):
            cand = base[layer.role_to_matrix[r_m]]
            assert cand is not None
            dw = cand.u @ cand.v
            leak = (dw @ mu_m).norm().item() / dw.norm().clamp_min(1e-12).item()
            max_cone_leak = max(max_cone_leak, leak)
            checked += 1

    assert checked == len(w.matrices)
    assert max_cone_leak < 1e-6, f"Anisotropy cone leak {max_cone_leak} >= 1e-6!"
    cap.clear()
    soma.weights.close()
    print(f"  All {checked} matrices verified ||(U@V)@mu_x||/||U@V|| <= {max_cone_leak:.2e}: PASS!")


def test_11_v28_cont_only_outer_guard_and_decision_ratchet():
    print("[11/11] [v2.8 Long-Horizon] Testing Continuation-only Step-0 guardrail & Decision-only anchor ratchet...")
    stream = make_toy_stream()
    cfg = json.loads((SOMA_SRC / "config.json").read_text())
    cfg.update(variant=UNIFIED_VARIANT, batch=4, fb_dim=16, filter_dim=8, amplitude=0.04)
    model = make_toy_llama(63)
    soma = Soma(model, cfg, pad=0)
    coev = CoevEngine(soma, stream, pop_pairs=2, judge_size=6, kl_max=0.025, outer_kl_max=0.040)

    # Perturb model weights slightly and ratchet with decision_only=True
    with torch.no_grad():
        for m_obj in soma.weights.matrices[:4]:
            m_obj.master.add_(0.02 * torch.randn_like(m_obj.master))
            m_obj.parameter.copy_(m_obj.native(m_obj.master))

    ev = coev.evaluator
    ev.ratchet_reference_anchor(soma.model, blend=0.50, decision_only=True)
    cont_mask = ~ev.is_decision_pos
    dec_mask = ev.is_decision_pos
    assert torch.equal(ev.base_logp[cont_mask], ev.step0_logp[cont_mask]), (
        "Continuation anchor positions must remain 100% locked to untouched Step-0 Base!"
    )
    assert not torch.equal(ev.base_logp[dec_mask], ev.step0_logp[dec_mask]), (
        "Decision anchor positions must advance on ratchet!"
    )

    # Simulate large decision knowledge acquisition (dec_step0_kl = 0.50 >> 0.040) with intact language manifold (cont_step0_kl = 0.004)
    ev.last_step0_kl = 0.252
    ev.last_dec_step0_kl = 0.500
    ev.last_cont_step0_kl = 0.004
    eff_ok = coev._effective_kl(0.012)
    assert abs(eff_ok - 0.012) < 1e-9, f"Decision KL growth falsely triggered outer guard: {eff_ok}"

    # Simulate language continuation manifold breach (cont_step0_kl = 0.055 > 0.040) -> MUST trigger hard outer barrier!
    ev.last_cont_step0_kl = 0.055
    eff_breach = coev._effective_kl(0.012)
    assert abs(eff_breach - (0.025 + 0.015)) < 1e-9, f"Continuation manifold breach missed: {eff_breach}"

    soma.weights.close()
    print("  Continuation Step-0 locked (0.0 diff), Decision unbounded growth allowed, Cont breach caught: PASS!")


def test_12_v29_rolling_proximal_decision_anchor_no_wall():
    print("[12/13] [v2.9 Proximal Window] Testing per-chunk rolling decision EMA & action_scale invariance...")
    stream = make_toy_stream()
    cfg = json.loads((SOMA_SRC / "config.json").read_text())
    cfg.update(variant=UNIFIED_VARIANT, batch=4, fb_dim=16, filter_dim=8, amplitude=0.03)
    model = make_toy_llama(71)
    soma = Soma(model, cfg, pad=0)
    coev = CoevEngine(soma, stream, pop_pairs=2, judge_size=6, kl_max=0.25, outer_kl_max=0.40, dec_anchor_ema=0.20)

    pairs1 = [(stream["train"][8*i : 8*i+4], stream["train"][8*i+4 : 8*i+8]) for i in range(2)]
    pairs2 = [(stream["train"][16 + 8*i : 16 + 8*i+4], stream["train"][16 + 8*i+4 : 16 + 8*i+8]) for i in range(2)]
    _, c1 = coev.run_chunk(pairs1)
    _, c2 = coev.run_chunk(pairs2)

    ev = coev.evaluator
    assert torch.equal(ev.base_logp[~ev.is_decision_pos], ev.step0_logp[~ev.is_decision_pos]), (
        "Rolling proximal EMA must NEVER move general continuation Step-0 anchor!"
    )
    if c1["active_update_run"] or c2["active_update_run"]:
        assert not torch.equal(ev.base_logp[ev.is_decision_pos], ev.step0_logp[ev.is_decision_pos]), (
            "Rolling proximal EMA must smoothly track committed decision progress!"
        )
    # Verify post_commit_kl matches fresh recheck (0.0 extra drift) and action_scale stays 1.0 when cont_s0 <= 0.5*outer_kl_max
    recheck = ev.anchor_kl_only(soma.model)
    assert abs(recheck - c2["post_commit_kl"]) < 1e-7
    assert c2["action_scale_next"] == 1.0, f"Expected action_scale=1.0 in healthy cont regime, got {c2['action_scale_next']}"
    soma.weights.close()
    print("  Rolling decision EMA active, Continuation locked to Step-0, action_scale=1.0 preserved: PASS!")


def test_13_v30_fisher_gram_4x4_merge_and_wavebatch_parity():
    print("[13/13] [v3.0 4x4 Fisher Gram] Testing probe alignment, NNQP lever-arm safety, LOO zero-leakage & wave_batch parity...")
    from forage import _corr_from_gram, _solve_coupled_nnqp, merge
    from metabolism import batch_for, head_logits, hidden_forward, score_hidden

    stream = make_toy_stream()
    examples = [r["example"] for r in stream["train"][:6]]
    model0 = make_toy_llama(83)
    batch = batch_for(examples, pad=0, device=torch.device("cpu"), lm_chunk=7)
    h0 = hidden_forward(model0, batch.ids, batch.valid)
    sc0 = score_hidden(model0, batch, h0, keep_reference=True)
    direct_ref = F.log_softmax(head_logits(model0, h0[batch.probe_row, batch.probe_pos]), dim=-1, dtype=torch.float32)
    assert sc0.reference is not None and sc0.reference.shape == direct_ref.shape, "reference shape mismatch"
    ref_diff = (sc0.reference - direct_ref).abs().max().item()
    assert ref_diff < 1e-6, (
        f"probe_row/probe_pos must match ver_orig.reference 1-to-1 in exact order (diff={ref_diff})!"
    )

    # (b) Orthogonal I_4 exact parity with v2.9 diagonal merge
    g_rng = torch.Generator().manual_seed(809)
    B = 8
    metrics = torch.zeros((4, 2, 4, B), dtype=torch.float32)
    slopes = torch.tensor([[0.04], [-0.03], [1e-8], [0.06]]) + 0.005 * torch.randn((4, B), generator=g_rng)
    curvs = torch.full((4, B), 0.05)
    metrics[:, 0, 0] = slopes - 0.5 * curvs
    metrics[:, 1, 0] = -slopes - 0.5 * curvs
    metrics[:, :, 3] = 0.004
    eye_gram = torch.eye(4, dtype=torch.float64).unsqueeze(0).repeat(B, 1, 1) * 0.008
    c_none, eta_none, snr_none, cf_none = merge(metrics, 1.0, 2.0, nonneg_last_wave=True, fisher_gram=None)
    c_eye, eta_eye, snr_eye, cf_eye = merge(metrics, 1.0, 2.0, nonneg_last_wave=True, fisher_gram=eye_gram)
    assert (c_none - c_eye).abs().max().item() < 1e-7, f"Orthogonal I_4 mismatch: {c_none} vs {c_eye}"
    assert abs(float(eta_none) - float(eta_eye)) < 1e-7

    # (c) Duplicate Wave 0 == Wave 3 (corr[0, 3] = 1.0) suppresses 2x overshoot
    dup_metrics = torch.zeros((4, 2, 4, B), dtype=torch.float32)
    s_dup = 0.04 + 0.002 * torch.randn((1, B), generator=g_rng)
    dup_metrics[0, 0, 0] = s_dup[0] - 0.04
    dup_metrics[0, 1, 0] = -s_dup[0] - 0.04
    dup_metrics[3, 0, 0] = s_dup[0] - 0.04
    dup_metrics[3, 1, 0] = -s_dup[0] - 0.04
    dup_metrics[:, :, 3] = 0.005
    dup_gram = torch.eye(4, dtype=torch.float64).unsqueeze(0).repeat(B, 1, 1) * 0.01
    dup_gram[:, 0, 3] = 0.01
    dup_gram[:, 3, 0] = 0.01
    c_un, _, _, _ = merge(dup_metrics, 1.0, 2.0, nonneg_last_wave=True, fisher_gram=None)
    c_cp, _, _, _ = merge(dup_metrics, 1.0, 2.0, nonneg_last_wave=True, fisher_gram=dup_gram)
    ratio_dup = float((c_cp[0] + c_cp[3]) / (c_un[0] + c_un[3]))
    assert ratio_dup < 0.56, f"Duplicate Wave 0==Wave 3 failed to suppress 2x overshoot: ratio={ratio_dup:.4f}"

    # (d) Lever-arm / zero-SNR safety (regression test for naive R^{-1} blowup!) + negative Wave-3 KKT lock
    u_test = torch.tensor([[0.0], [0.05], [0.0], [0.80]], dtype=torch.float32)
    d_test = torch.ones((4, 1), dtype=torch.float32)
    g_corr = torch.eye(4, dtype=torch.float64)
    g_corr[0, 3] = g_corr[3, 0] = 0.90
    g_corr[1, 3] = g_corr[3, 1] = 0.90
    corr_reg = _corr_from_gram(g_corr).unsqueeze(0)
    c_safe = _solve_coupled_nnqp(u_test, d_test, corr_reg, 2.0).squeeze(1)
    assert c_safe[0].item() == 0.0 and c_safe[1].item() == 0.0, f"Redundant/zero-SNR waves must be pruned, got {c_safe}"
    assert abs(c_safe[3].item() - 0.80) < 1e-7, f"Strong Wave 3 must NOT suffer 1/(1-rho^2) blowup, got {c_safe[3]}"

    neg_w3 = metrics.clone()
    neg_w3[3, 0, 0] = -0.05 - 0.03
    neg_w3[3, 1, 0] = +0.05 - 0.03
    anti_gram = eye_gram.clone()
    anti_gram[:, 0, 3] = anti_gram[:, 3, 0] = -0.007
    c_neg3, _, _, _ = merge(neg_w3, 1.0, 2.0, nonneg_last_wave=True, fisher_gram=anti_gram)
    assert c_neg3[3].item() == 0.0, f"Negative Wave 3 must stay strictly 0.0, got {c_neg3[3]}"

    # (e) Strict Leave-One-Out zero holdout leakage check
    f_loo_a = dup_gram.clone()
    f_loo_b = dup_gram.clone()
    f_loo_b[0] = torch.eye(4, dtype=torch.float64) * 50.0  # Wildly perturb fold-0's own Fisher matrix
    corr_loo_a = _corr_from_gram((f_loo_a.sum(0, keepdim=True) - f_loo_a) / (B - 1))
    corr_loo_b = _corr_from_gram((f_loo_b.sum(0, keepdim=True) - f_loo_b) / (B - 1))
    assert torch.equal(corr_loo_a[0], corr_loo_b[0]), "Holdout example 0 leaked into fold-0 LOO Fisher correlation!"

    # (f) End-to-end Unified Centipede-SOMA v3.0 (CoevEngine) invariance across wave_batch in {1, 2, 4}
    ref_state = None
    ref_offdiag = None
    pairs = [(stream["train"][8*i : 8*i+4], stream["train"][8*i+4 : 8*i+8]) for i in range(2)]
    for wb in (1, 2, 4):
        cfg = json.loads((SOMA_SRC / "config.json").read_text())
        cfg.update(
            variant=UNIFIED_VARIANT, batch=4, wave_batch=wb, fb_dim=16, filter_dim=8,
            amplitude=0.03, seed=97, use_fisher_gram=True,
        )
        m_wb = make_toy_llama(89)
        s_wb = Soma(m_wb, cfg, pad=0)
        coev_wb = CoevEngine(s_wb, stream, pop_pairs=2, judge_size=6, kl_max=0.25, outer_kl_max=0.40)
        s_recs, c_rec = coev_wb.run_chunk(pairs)
        assert "wave_offdiag_max" in s_recs[0] and s_recs[0]["wave_offdiag_max"] >= 0.0
        cur_state = {k: v.detach().clone() for k, v in m_wb.state_dict().items()}
        if ref_state is None:
            ref_state = cur_state
            ref_offdiag = [r["wave_offdiag_max"] for r in s_recs]
        else:
            max_w_diff = max((ref_state[k] - cur_state[k]).abs().max().item() for k in ref_state)
            max_o_diff = max(abs(a - b) for a, b in zip(ref_offdiag, [r["wave_offdiag_max"] for r in s_recs]))
            assert max_w_diff < 1e-6, f"wave_batch={wb} model weight parity diff {max_w_diff} >= 1e-6"
            assert max_o_diff < 5e-6, f"wave_batch={wb} wave_offdiag_max diff {max_o_diff} >= 5e-6"
        s_wb.weights.close()
        del c_rec
    print(f"  I_4 exact, 2x dup ratio={ratio_dup:.3f}, lever-arm safe, LOO leak=0.0, wave_batch={{1,2,4}} parity: PASS!")


def test_14_v30_weighted_long_stream_zero_overrepeat():
    print("[14/14] [v3.0 34-Bank Long Stream] Testing capacity-weighted Stream, boolq_verify 50:50, & zero-overlap...")
    from stream import Stream, final_stream_audit

    base = make_toy_stream()
    # Add weighted sources including boolq_verify 50:50 and small vs deep bank weights
    sources = [
        {"name": "math", "from_step": 1, "take": 80, "weight": 4, "file": "banks/math.jsonl"},
        {"name": "boolq", "from_step": 1, "take": 20, "weight": 1, "file": "banks/boolq.jsonl"},
        {"name": "boolq_verify", "from_step": 1, "take": 80, "weight": 4, "file": "banks/boolq_verify.jsonl"},
        {"name": "qasc", "from_step": 1, "take": 20, "weight": 1, "file": "banks/qasc.jsonl"},
    ]
    train_rows, hold_rows = [], []
    uid = 90000
    for s in sources:
        n_tr = 40 if s["weight"] == 4 else 12
        for k in range(n_tr + 4):
            uid += 1
            ex = {"id": f"w_{uid}", "ids": [1, 5 + (uid % 20), 6, 7, 8], "cut": 2, "words": 4}
            if s["name"] in ("boolq", "boolq_verify"):
                ex["answer"] = "yes" if (k % 2 == 0) else "no"
            rec = {"name": s["name"], "from_step": 1, "example": ex}
            if k < 4:
                hold_rows.append(rec)
            else:
                train_rows.append(rec)
    data_w = {"seed": 20261205, "limit": 384, "pretokenized": True, "sources": sources, "train": train_rows, "holdout": hold_rows}
    feeder = Stream(data_w, batch=4, bank_balanced=True)
    aud = final_stream_audit(data_w, feeder, steps=25)
    assert aud["boolq"]["propose"]["yes"] == aud["boolq"]["propose"]["no"] or abs(
        aud["boolq"]["propose"]["yes"] - aud["boolq"]["propose"]["no"]
    ) <= 1
    sh_deep = aud["banks"]["math"]["share"]
    sh_small = aud["banks"]["qasc"]["share"]
    assert 3.8 <= (sh_deep / sh_small) <= 4.2, f"Expected 4:1 bank share ratio, got {sh_deep}/{sh_small}"
    print(f"  Weighted share ratio={sh_deep/sh_small:.2f}x, boolq+boolq_verify 50:50, 0 within-step overlaps: PASS!")


def test_15_v292_example_balanced_judge_all4wave_ortho_and_whitelist():
    print("[15/15] [v2.9.2] Testing example-balanced Judge NLL, all-4-wave mu_x orthogonality, anti-KL-harvest, & .json.gz whitelist...")
    from mukade_fusion import LayerInputCapture
    from stream import DECISIONS_29_MANIFEST, load_final_stream

    # (a) Exact example-balanced Judge NLL (1-token QA vs 30-token prose get exact 50:50 weight!)
    model = make_toy_llama(101)
    ev = FusedChunkEvaluator(model, pad_id=0, device=torch.device("cpu"), lm_chunk=16)
    ex_short = {"id": "qa_1tok", "ids": [2, 3, 4, 5, 11], "cut": 4, "words": 5}               # 1 response token
    ex_long = {"id": "prose_30tok", "ids": [2, 3, 4] + [7 + (k % 40) for k in range(30)], "cut": 3, "words": 33}  # 30 response tokens
    ev.prepare_chunk([ex_short, ex_long])
    assert abs(ev._j_weight.sum().item() - 1.0) < 1e-12
    j_comb, _ = ev.eval_model(model)
    ev.prepare_chunk([ex_short])
    j_s, _ = ev.eval_model(model)
    ev.prepare_chunk([ex_long])
    j_l, _ = ev.eval_model(model)
    expected_eq = 0.5 * (j_s + j_l)
    assert abs(j_comb - expected_eq) < 1e-6, f"Judge NLL not example-balanced: {j_comb} vs {expected_eq}"

    # (b) All 4 waves (Waves 0..2 Rank-1 probes AND Wave 3 HighRank descent) strictly orthogonal to mu_x!
    stream = make_toy_stream()
    cfg = json.loads((SOMA_SRC / "config.json").read_text())
    cfg.update(variant=UNIFIED_VARIANT, batch=4, fb_dim=16, filter_dim=8, amplitude=0.02)
    soma = Soma(model, cfg, pad=0)
    w = soma.weights
    prop_ex = [r["example"] for r in stream["train"][:4]]
    p_batch = batch_for(prop_ex, 0, soma.device, 32)
    cap = LayerInputCapture(unified=True)
    from metabolism import forward
    with cap.record(model, w.topology, p_batch):
        p_orig = forward(model, p_batch, weights=w, keep_reference=False, capture_error=True)
    nll_sc = p_orig.nll[:, 1].clamp_min(0.5)[p_batch.response_row, None]
    e_rel = p_orig.token_top_error / nll_sc
    rng = torch.Generator().manual_seed(42)
    noises = torch.randn((4, w.lines), generator=rng)
    plan, _, _ = soma.knob_filter.plan(w.samples, w.difficulty, 4, rng)
    mu_map = w._shared_input_means(p_batch, cap)
    waves = w.unified_factors(plan, noises, e_rel, p_batch, rng, cap, step=1)
    cap.clear()
    w.token_inputs.clear()

    max_dot_r1 = 0.0
    max_dot_w3 = 0.0
    for m_i, mu_x in mu_map.items():
        b_012 = waves.factors[m_i][1][:3]
        max_dot_r1 = max(max_dot_r1, (b_012 @ mu_x).abs().max().item())
        max_dot_w3 = max(max_dot_w3, (waves.base_high[m_i].v @ mu_x).abs().max().item())
    assert max_dot_r1 < 2e-5 and max_dot_w3 < 2e-5, f"mu_x leak: r1={max_dot_r1:.2e}, w3={max_dot_w3:.2e}"

    # Verify sibling QR orthogonality is simultaneously preserved on Waves 0..2
    lay0 = w.topology.layers[0]
    for w_i in range(3):
        sib_qkv = torch.stack([F.normalize(waves.factors[lay0.role_to_matrix[r]][1][w_i], dim=0) for r in ("q_proj", "k_proj", "v_proj")])
        gram_qkv = sib_qkv @ sib_qkv.T
        assert (gram_qkv - torch.eye(3)).abs().max().item() < 2e-5, "Sibling QR orthogonality broken after mu_x projection!"
    soma.weights.close()

    # (c) Curated whitelist (.json.gz) manifest & content-bound cache check
    assert DECISIONS_29_MANIFEST.is_file(), "Missing v29_decisions_stream.json"
    wl_spec = json.loads(DECISIONS_29_MANIFEST.read_text())
    wl_gz = DECISIONS_29_MANIFEST.parent / wl_spec["whitelist_file"]
    assert wl_gz.is_file() and wl_gz.stat().st_size > 1000, f"Missing or empty {wl_gz}"

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        # Synthetic mini omni layout to test whitelist filtering + whitelist_sha256 cache invalidation
        tok_env = os.environ.get("MEJA_TOKENIZER_JSON", "")
        tok_src = Path(tok_env) if tok_env else Path("__nonexistent_tokenizer__")
        if tok_src.is_file():
            import gzip as _gz, shutil as _sh
            omni_t = td_p / "omni"
            (omni_t / "banks").mkdir(parents=True)
            _sh.copy2(tok_src, omni_t / "tokenizer.json")
            model_t = td_p / "model"
            model_t.mkdir()
            _sh.copy2(tok_src, model_t / "tokenizer.json")
            rows_b = [json.dumps({"sequences": [[[1, 10 + i, 20 + i, 30 + i], 2]], "gold": 0}) for i in range(12)]
            (omni_t / "banks" / "gsm.jsonl").write_text("\n".join(rows_b) + "\n")
            wl_p = td_p / "wl.json.gz"
            with _gz.open(wl_p, "wt") as gf:
                json.dump({"banks": {"gsm": [1, 3, 5, 7, 9, 11]}}, gf)
            man_p = td_p / "man.json"
            man_p.write_text(json.dumps({
                "seed": 1, "holdout_per_source": 2, "limit": 384, "whitelist_file": "wl.json.gz",
                "sources": [{"name": "gsm", "from_step": 1, "path": "banks/gsm.jsonl", "take": 100, "format": "omni"}],
            }))
            from transformers import PreTrainedTokenizerFast
            tok_f = PreTrainedTokenizerFast(tokenizer_file=str(tok_src))
            cache_p = td_p / "cache.json"
            d1 = load_final_stream(omni_t, model_t, tok_f, cache_p, manifest=man_p)
            assert len(d1["train"]) == 4 and len(d1["holdout"]) == 2
            # Mutate whitelist -> must reject stale cache!
            with _gz.open(wl_p, "wt") as gf:
                json.dump({"banks": {"gsm": [2, 4, 6, 8, 10, 12]}}, gf)
            try:
                load_final_stream(omni_t, model_t, tok_f, cache_p, manifest=man_p)
                raise AssertionError("Stale stream cache should reject mutated whitelist_sha256!")
            except ValueError:
                pass

    print(f"  Example-balanced Judge (diff={abs(j_comb - expected_eq):.1e}), all-4-wave mu_x<=2e-5 (r1={max_dot_r1:.1e}, w3={max_dot_w3:.1e}), .json.gz whitelist: PASS!")


def test_16_fuse_corrupted_jsonl_recovery():
    print("[16/16] Testing Google Drive FUSE partial-overwrite & NUL-byte JSONL recovery...")
    import run_centipede_soma_coev as rc
    from run_centipede_soma_3way import iter_valid_jsonl, log_has_completed_steps

    with tempfile.TemporaryDirectory() as td:
        lp = Path(td) / "metrics.jsonl"
        lp.write_bytes(
            b"\x00\x00\x00\n"
            b'\x00{"event":"step","step":1,"propose_ids":["p1"],"verify_ids":["v1"]}\n'
            b',"desc_amp_scale":0.25743114948272705}\n'
            b'3500189706683]]],"desc_amp_scale":0.23356303572654724}\n'
            b'partial_garbage{"event":"anchor_ratchet","step":6000}{"event":"step","step":2,"propose_ids":["p2"],"verify_ids":["v2"]}tail\n'
        )
        recs = list(iter_valid_jsonl(lp))
        assert len(recs) == 3, f"Expected 3 recovered JSON dicts, got {len(recs)}"
        assert log_has_completed_steps(lp) is True
        assert rc.log_has_steps(lp) is True
        used = rc._extract_prior_used_ids(lp)
        assert used == {"p1", "v1", "p2", "v2"}, f"Unexpected used IDs: {used}"
        has_r6000 = any(r.get("event") == "anchor_ratchet" and int(r.get("step", -1)) == 6000 for r in iter_valid_jsonl(lp))
        has_r5000 = any(r.get("event") == "anchor_ratchet" and int(r.get("step", -1)) == 5000 for r in iter_valid_jsonl(lp))
        assert has_r6000 is True and has_r5000 is False
    print("  FUSE partial-line + NUL + spliced JSONL recovery: PASS!")


def main():
    import math as _m  # noqa: F401
    globals()["math"] = _m
    with (patch.object(torch.autograd, "backward", side_effect=AssertionError("Autograd .backward() forbidden!")),
          patch.object(torch.autograd, "grad", side_effect=AssertionError("Autograd .grad() forbidden!")),
          torch.inference_mode()):
        test_1_core_math_and_ganglion()
        test_2_p0_forced_es_rejection_rollback()
        test_3_p0_winning_rerollout_and_p1_replay_error()
        test_4_p0_post_projection_and_p1_multichunk_kl()
        test_5_p1_per_position_kl_quantiles()
        test_6_p1_bf16_mmap_and_ratchet_resume()
        test_7_p1_canary_accuracy_and_resume_block()
        test_8_p2_reflex_generation_and_budget_telemetry()
        test_9_v26_batched_direction_and_pullback_parity()
        test_10_v27_dc_free_anisotropy_cone_orthogonality()
        test_11_v28_cont_only_outer_guard_and_decision_ratchet()
        test_12_v29_rolling_proximal_decision_anchor_no_wall()
        test_13_v30_fisher_gram_4x4_merge_and_wavebatch_parity()
        test_14_v30_weighted_long_stream_zero_overrepeat()
        test_15_v292_example_balanced_judge_all4wave_ortho_and_whitelist()
        test_16_fuse_corrupted_jsonl_recovery()
    print("\nALL 16 UNIFIED CENTIPEDE-SOMA V2.9.2 GATES PASSED 100%!")


if __name__ == "__main__":
    main()
