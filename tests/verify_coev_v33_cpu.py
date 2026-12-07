#!/usr/bin/env python3
"""Offline CPU verification of Self-Balancing MeJA v3.3 (Schema 33): Primal-Dual Pareto Tri-Clutch."""

from contextlib import contextmanager
from dataclasses import replace
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn
import torch.nn.functional as F

from verify_coev_v2_cpu import REPO_ROOT, SOMA_SRC, make_toy_llama, make_toy_stream
from verify_coev_v31_cpu import assert_identical, run_toy_checkpoint
from verify_coev_v32_cpu import capture, expect_value_error, open_feedback, patterned_stream, sparse_waves
import coev_ganglion as ganglion
import mukade_fusion as fusion
import run_centipede_soma_coev as runner
from coev_ganglion import CoevEngine, SelfBalancingTriGanglion, TestTimeReflex
from forage import Soma, compute_batch_situation
from metabolism import batch_for, head_logits, hidden_forward


@contextmanager
def engine(stream=None, *, arch="v33", **options):
    cfg = json.loads((SOMA_SRC / "config.json").read_text())
    cfg.update(coev_arch=arch, variant=fusion.UNIFIED_VARIANT, batch=4, fb_dim=16, filter_dim=8, amplitude=0.025)
    soma = Soma(make_toy_llama(88), cfg, 0)
    try:
        yield CoevEngine(soma, stream or patterned_stream(), coev_arch=arch, pop_pairs=3, judge_size=6, **options)
    finally:
        soma.weights.close()


def condition_on_pareto_and_situation(net: SelfBalancingTriGanglion):
    """Wire hidden unit 0 to live situation[0] and hidden unit 1 to broadcast[7] (pareto_tilt)."""
    net.u.weight.zero_()
    net.u.bias.zero_()
    sit0_idx = net.STATIC_DIM + net.LOCAL_DIM + net.BROADCAST_DIM
    tilt_idx = net.STATIC_DIM + net.LOCAL_DIM + 7
    net.u.weight[0, sit0_idx] = 1.0
    net.u.weight[1, tilt_idx] = 1.0
    net.v.weight.zero_()
    net.v.bias.fill_(1.0)
    net.head.weight.zero_()
    net.head.bias.zero_()
    net.head.weight[:, 0].copy_(torch.tensor([0.3, -0.7, 0.8]))
    net.head.weight[:, 1].copy_(torch.tensor([0.2, -0.9, 0.9]))


def test_self_balancing_controller():
    with engine() as eng:
        net = eng.net
        assert isinstance(net, SelfBalancingTriGanglion) and net.BROADCAST_DIM == 8 and net.num_params == 2009
        assert [sum(p.numel() for p in layer.parameters()) for layer in net.children()] == [784, 784, 390, 51]
        assert all(not p.requires_grad for p in net.parameters())
        assert eng.self_balancing and eng.tri_clutch and eng.cot_guard_weight == 0.0

        segments = [(i, r) for r in reversed(fusion.ROLES) for i in (2, 0, 1)]
        layers, roles = zip(*segments)
        anchors = tuple(i for i, r in enumerate(roles) if r in fusion.ANCHOR_ROLES)
        topo = replace(eng.topology, layers=(0, 1, 2), matrix_layer=layers, matrix_role=roles, anchor_indices=anchors)
        maps = ganglion.build_metameric_maps(topo, eng.device)
        static = ganglion.build_ganglion_static_v31(topo, eng.device)
        n = len(segments)
        state = net.initial_state(n, eng.device)
        assert state["prev_signal"].shape == (8,) and state["prev_signal"].count_nonzero() == 0
        assert state["prev_situation"].shape == (6,) and state["prev_situation"].count_nonzero() == 0

        exp, cot, snap = torch.linspace(0.3, 1.4, n), torch.linspace(1.6, 0.2, n), torch.linspace(0.1, 1.5, n)
        conf, norm = torch.linspace(-1, 2, n), torch.linspace(-9, 9, n)
        signal, situation = torch.arange(8).float() * 0.1, torch.arange(6).float() * 0.2
        inputs = []
        with net.u.register_forward_pre_hook(lambda _mod, args: inputs.append(args[0])):
            *neutral, h = net(static, conf, exp, cot, snap, state["h"], norm, -norm, 2 * norm, signal, situation, maps)
        assert_identical(neutral, [torch.ones(n)] * 4)
        assert h.shape == (n, 6)
        (x,) = inputs
        assert x.shape == (n, 48)
        assert_identical(x[:, 19:27], signal.expand(n, -1))
        assert_identical(x[:, 27:33], situation.expand(n, -1))

        condition_on_pareto_and_situation(net)
        ones = state["gear_exp"]
        sig_neg = torch.tensor([0.0] * 7 + [-0.6])
        sig_pos = torch.tensor([0.0] * 7 + [0.6])
        sit_quiz = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        sit_cot = torch.tensor([-1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        out_neg = net(static, conf, ones, ones, ones, state["h"], norm, norm, norm, sig_neg, sit_quiz, maps)[:3]
        out_pos = net(static, conf, ones, ones, ones, state["h"], norm, norm, norm, sig_pos, sit_quiz, maps)[:3]
        out_cot = net(static, conf, ones, ones, ones, state["h"], norm, norm, norm, sig_pos, sit_cot, maps)[:3]
        # Raising pareto_tilt (+0.6 -> quiz lagging) increases snap and decreases cot under conditioned weights
        assert torch.all(out_pos[2] > out_neg[2]) and torch.all(out_pos[1] < out_neg[1])
        assert all(not torch.equal(a, b) for a, b in zip(out_pos, out_cot, strict=True))
    print("Controller: 2,009 parameters, 8D Pareto-proprioceptive broadcast, neutral init, and live tilt+situation sensitivity.")


def test_dual_mode_judge_zero_extra_forwards():
    with engine() as eng:
        e, model = eng.evaluator, eng.soma.model
        e.lm_chunk = 5
        lengths = [3, 7, 11, 12, 20, 28]
        examples = []
        for i, n in enumerate(lengths):
            cut = 3 + i
            examples.append(dict(ids=torch.randint(2, 94, (cut + n,)).tolist(), cut=cut))
        e.prepare_chunk(examples)
        assert e.has_quiz_judge and e.has_cot_judge
        exp_cot = [1.0 / (3 * (n - 4)) if n >= 12 and k >= 4 else 0.0 for n in lengths for k in range(n)]
        exp_quiz = [1.0 / (3 * n) if n < 12 else 0.0 for n in lengths for _ in range(n)]
        assert_identical(e._j_cot_weight, torch.tensor(exp_cot, dtype=torch.float64))
        assert_identical(e._j_quiz_weight, torch.tensor(exp_quiz, dtype=torch.float64))

        full_scores, quiz_scores, body_scores = [], [], []
        for ex, n in zip(examples, lengths, strict=True):
            batch = batch_for([ex], 0, eng.device, e.lm_chunk)
            hidden = hidden_forward(model, batch.ids, batch.valid)
            logits = head_logits(model, hidden[batch.response_row, batch.response_pos])
            targets = batch.ids[batch.response_row, batch.response_pos + 1]
            nll = F.cross_entropy(logits.float(), targets, reduction="none").double()
            full_scores.append(nll.mean())
            if n < 12:
                quiz_scores.append(nll.mean())
            else:
                body_scores.append(nll[4:].mean())

        with (
            patch.object(ganglion, "hidden_forward", wraps=hidden_forward) as body,
            patch.object(ganglion, "head_logits", wraps=head_logits) as head,
        ):
            j, _ = e.eval_model(model)
            assert body.call_count == 1
            assert head.call_count == math.ceil(sum(lengths) / 5) + math.ceil(len(e.anchor_local_row) / 5)
        assert abs(j - torch.stack(full_scores).mean().item()) < 1e-6
        assert abs(e.last_quiz_nll - torch.stack(quiz_scores).mean().item()) < 1e-6
        assert abs(e.last_cot_nll - torch.stack(body_scores).mean().item()) < 1e-6

        # Pure quiz draw -> has_quiz_judge=True, has_cot_judge=False
        e.prepare_chunk(examples[:3])
        assert e.has_quiz_judge and not e.has_cot_judge
        e.eval_model(model)
        assert e.last_cot_nll == 0.0 and e.last_quiz_nll > 0.0

        # Pure CoT draw -> has_quiz_judge=False, has_cot_judge=True
        e.prepare_chunk(examples[3:])
        assert not e.has_quiz_judge and e.has_cot_judge
        e.eval_model(model)
        assert e.last_quiz_nll == 0.0 and e.last_cot_nll > 0.0
    print("Judge: exact quiz (<12) and prefix-free CoT (>=12, offset>=4) NLL oracles in 1 forward pass (0 extra calls).")


def _run_synthetic_chunk(
    *,
    parent_gains=(0.01, 0.01, 0.01),
    candidate_gains=(0.10, 0.10, 0.10),
    target_gears=(1.05, 1.0, 1.0),
    rate_quiz=0.0,
    rate_cot=0.0,
    spread_quiz=0.003,
    spread_cot=0.003,
    spread_gain=0.003,
    strict=False,
):
    """Run one synthetic v33 chunk with controlled `(whole_gain, cot_gain, quiz_gain)` and target gears."""
    stream = patterned_stream()
    pairs = [(stream["train"][:4], stream["train"][4:8])]
    with engine(stream, strict_rerollout=strict, kl_max=0.03, gear_reg=0.1) as eng:
        eng.ema_quiz_rate = float(rate_quiz)
        eng.ema_cot_rate = float(rate_cot)
        eng.ema_quiz_spread = float(spread_quiz)
        eng.ema_cot_spread = float(spread_cot)
        eng.ema_gain_spread = float(spread_gain)
        eng.spread_calibrated = True
        w_q0, _ = eng.pareto_weights()
        eng.state["prev_signal"][7] = 2.0 * (w_q0 - 0.5)

        soma, es = eng.soma, eng.es
        w = soma.weights
        waves = sparse_waves(w)
        start = w.matrices[0].master[0, 0].item()
        es.m.fill_(0.001)
        es.v.fill_(0.003)
        es.t = 5
        old_es = es.state_dict()
        real_step = es.step

        def propose_theta(*args):
            real_step(*args)
            es.theta.copy_(old_es["theta"])
            maxima = (1.5, 1.65, 1.65)
            es.theta[-3:] = torch.tensor(
                [math.log(g / (mx - g)) - math.log(1.0 / (mx - 1.0)) for g, mx in zip(target_gears, maxima, strict=True)]
            )

        def fixed_step(*_):
            soma.step_situation_hook(w.gear.new_tensor([1.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
            w.install(waves, torch.tensor([1.0, 0.0, 0.0, 1.0]))
            soma.step += 1
            return dict(
                coefficients=[1.0, 0.0, 0.0, 1.0],
                trial_means=[[[0.0, 0.0], [0.0, 0.0]]] * 4,
                kl=[0.0],
                snr=0.0,
                vec_align=0.0,
                eta_opt=1.0,
            )

        def judge_host():
            delta = (w.matrices[0].parameter[0, 0].item() - start) / w.matrices[0].scale.item()
            whole, cot, quiz = candidate_gains
            if abs(delta) < 1e-5:
                whole, cot, quiz = (0.0, 0.0, 0.0)
            elif abs(delta - 1.0) < 1e-5:
                whole, cot, quiz = parent_gains
            eng.evaluator.last_cot_nll = 3.0 - cot
            eng.evaluator.last_quiz_nll = 2.0 - quiz
            return 5.0 - whole, 0.0

        with (
            patch.object(es, "step", side_effect=propose_theta),
            patch.object(soma, "update", side_effect=fixed_step),
            patch.object(eng, "_eval_model", side_effect=judge_host),
        ):
            _, summary = eng.run_chunk(pairs)
        return summary, eng.pareto_weights(), eng.state["prev_signal"].clone()


def test_primal_dual_symmetry_and_recovery():
    # 1. Neutral state: exact (0.5, 0.5) symmetry for BOTH modes and BOTH clutch deadzones (cot vs snap)
    s_cot_cannib, _, _ = _run_synthetic_chunk(
        candidate_gains=(0.04, -0.10, 0.18),
        target_gears=(1.05, 0.65, 1.35),
    )
    s_quiz_cannib, _, _ = _run_synthetic_chunk(
        candidate_gains=(0.04, 0.18, -0.10),
        target_gears=(1.05, 1.35, 0.65),
    )
    assert s_cot_cannib["w_quiz"] == 0.5 and s_quiz_cannib["w_quiz"] == 0.5
    assert not s_cot_cannib["accepted_new"] and not s_quiz_cannib["accepted_new"]
    assert s_cot_cannib["reward_new"] < 0.0
    # Swapping (cot_gain, quiz_gain) AND swapping (gear_cot, gear_snap) yields 100% identical reward!
    assert math.isclose(s_cot_cannib["reward_new"], s_quiz_cannib["reward_new"], rel_tol=1e-6, abs_tol=1e-7)

    # 2. Variance normalization + 0.25*sigma noise deadzone:
    # When quiz spread (0.008) is 8x CoT spread (0.001) and s_ref=0.004, +1 sigma quiz (+0.008) vs -1 sigma CoT (-0.001) is rejected!
    s_var_norm, _, _ = _run_synthetic_chunk(
        parent_gains=(0.001, 0.0002, 0.0016),
        candidate_gains=(0.002, -0.001, 0.008),
        spread_quiz=0.008,
        spread_cot=0.001,
        spread_gain=0.004,
    )
    assert not s_var_norm["accepted_new"]
    # dq = +0.004, dc = -0.004, hinge_c = 0.003 -> eff_gain = 0 - 1.35 * 0.5 * 0.003 = -0.002025 < 0
    assert math.isclose(s_var_norm["reward_new"], -0.002025, abs_tol=1e-7)

    # Meanwhile, tiny noise within [-0.25*sigma, 0] incurs ZERO hinge penalty (eliminates Jensen variance cowardice!)
    s_noise_free, _, _ = _run_synthetic_chunk(
        parent_gains=(0.0005, 0.0001, 0.0005),
        candidate_gains=(0.002, -0.0002, 0.008),  # -0.20 sigma CoT noise (< 0.25 sigma deadzone) + +1.0 sigma quiz
        spread_quiz=0.008,
        spread_cot=0.001,
        spread_gain=0.004,
    )
    assert s_noise_free["accepted_new"]
    # Pure linear: 0.5 * (+0.004) + 0.5 * (-0.0008) = +0.0016
    assert math.isclose(s_noise_free["reward_new"], 0.0016, abs_tol=1e-7)

    # 3. Anti-saturation under dual healthy advance: 100 chunks where raw quiz gain is 9x CoT gain (+0.55 sigma each)
    # MUST stay near 0.50 (never slamming into 0.25/0.20!)
    with engine() as eng_dual:
        eng_dual.ema_quiz_spread = 0.009
        eng_dual.ema_cot_spread = 0.001
        eng_dual.spread_calibrated = True
        for _ in range(100):
            eng_dual.ema_quiz_rate = 0.95 * eng_dual.ema_quiz_rate + 0.05 * (0.0050 / eng_dual.ema_quiz_spread)
            eng_dual.ema_cot_rate = 0.95 * eng_dual.ema_cot_rate + 0.05 * (0.00050 / eng_dual.ema_cot_spread)
        wq_dual, wc_dual = eng_dual.pareto_weights()
        assert 0.48 <= wq_dual <= 0.52 and 0.48 <= wc_dual <= 0.52

    # 4. Self-recovery when Quiz (MMLU) has lagged negative while CoT surged (the exact v3.2 @6k regime!)
    s_heal_quiz, (wq_after, wc_after), sig_after = _run_synthetic_chunk(
        parent_gains=(0.001, 0.002, -0.002),
        candidate_gains=(0.004, -0.0005, 0.004),  # Strong quiz repair (+1.33 sigma) with tiny CoT noise (-0.17 sigma)
        rate_quiz=-0.50,
        rate_cot=+0.50,
        spread_quiz=0.003,
        spread_cot=0.003,
        spread_gain=0.003,
        strict=True,
    )
    assert s_heal_quiz["w_quiz"] == 0.75 and s_heal_quiz["accepted_new"]
    assert math.isclose(sig_after[7].item(), 2.0 * (wq_after - 0.5), abs_tol=1e-6) and sig_after[7].item() >= 0.48

    # Meanwhile, further bleeding Quiz in that regime is severely rejected!
    s_bleed_quiz, _, _ = _run_synthetic_chunk(
        parent_gains=(0.001, 0.001, 0.001),
        candidate_gains=(0.004, 0.005, -0.002),
        rate_quiz=-0.50,
        rate_cot=+0.50,
        spread_quiz=0.003,
        spread_cot=0.003,
        spread_gain=0.003,
    )
    assert not s_bleed_quiz["accepted_new"] and s_bleed_quiz["reward_new"] < 0.0

    # 5. Mirror self-recovery when CoT (GSM8K) has lagged negative while Quiz surged (the exact v3.1 regime!)
    s_heal_cot, (wq_cot, wc_cot), sig_cot = _run_synthetic_chunk(
        parent_gains=(0.001, -0.002, 0.002),
        candidate_gains=(0.004, 0.004, -0.0005),
        rate_quiz=+0.50,
        rate_cot=-0.50,
        spread_quiz=0.003,
        spread_cot=0.003,
        spread_gain=0.003,
    )
    assert s_heal_cot["w_quiz"] == 0.25 and wc_cot == 0.75 and s_heal_cot["accepted_new"]
    assert sig_cot[7].item() <= -0.48
    print("Primal-Dual Pareto: neutral symmetry, 0.25-sigma noise immunity, 9x dual-advance anti-saturation, and MMLU/GSM8K rescue.")


def test_fast_vs_strict_rerollout_and_telemetry():
    stream = patterned_stream()
    pairs = [(stream["train"][i : i + 4], stream["train"][i + 4 : i + 8]) for i in range(0, 24, 8)]
    for strict in (False, True):
        with engine(stream, strict_rerollout=strict, kl_max=0.05, sigma=0.35) as eng:
            open_feedback(eng.soma.weights)
            condition_on_pareto_and_situation(eng.net)
            eng.es.theta.copy_(nn.utils.parameters_to_vector(eng.net.parameters()))
            _, summary = eng.run_chunk(pairs)
            for key in ("w_quiz", "w_quiz_next", "quiz_gain_committed", "cot_gain_committed", "ema_quiz_rate", "ema_cot_rate"):
                assert key in summary and math.isfinite(summary[key]), key
            assert 0.25 <= summary["w_quiz_next"] <= 0.75
            assert math.isclose(eng.state["prev_signal"][7].item(), 2.0 * (summary["w_quiz_next"] - 0.5), abs_tol=1e-6)
            assert eng.ema_quiz_spread > 0.0 and eng.ema_cot_spread > 0.0 and eng.ema_gain_spread > 0.0
    print("Engine rollout: fast FusedFactorBank and strict_rerollout both track live Pareto spreads and telemetry.")


def test_reflex_v33():
    with engine() as eng:
        s, w = eng.soma, eng.soma.weights
        open_feedback(w)
        condition_on_pareto_and_situation(eng.net)
        auto_reflex = TestTimeReflex(s)
        assert isinstance(auto_reflex.ganglion, SelfBalancingTriGanglion)
        reflex = TestTimeReflex(s, eng.net)
        ex = patterned_stream()["train"][8]["example"]
        batch = batch_for([ex], s.pad, s.device, 32)

        def native_logits(model):
            return model(input_ids=batch.ids, attention_mask=batch.valid, use_cache=False).logits.clone()

        base_logits = native_logits(s.model)
        native = {k: v.clone() for k, v in s.model.state_dict().items()}
        masters = [m.master.clone() for m in w.matrices]
        before_hooks = [len(m._forward_hooks) for m in s.model.modules()]
        seen = []

        def score(model):
            seen.append(native_logits(model))
            return float(len(seen))

        result = reflex.solve(ex, score, generate_fn=native_logits, budget=3, alpha=0.015)
        assert not torch.equal(seen[1], base_logits) and torch.equal(result["output"], seen[-1])
        assert result["best_scales"].shape == (len(w.matrices), 2)
        assert [len(m._forward_hooks) for m in s.model.modules()] == before_hooks
        assert_identical(native_logits(s.model), base_logits)
        assert_identical(s.model.state_dict(), native)
        assert_identical([m.master for m in w.matrices], masters)
    print("Reflex v3.3: 8D broadcast SelfBalancingTriGanglion solves transiently with zero host or master drift.")


def test_runner_and_colab_formatter():
    argv = ["--omni-dir", ".", "--save-dir", "."]
    for arch, guard, floor, schema in (
        ("v2", 0.0, 0.0, 20),
        ("v31", 0.0, 0.35, 31),
        ("v32", 0.50, 0.35, 32),
        ("v33", 0.0, 0.35, 33),
    ):
        args, cfg = runner.parse_args(argv + ["--coev-arch", arch])
        assert (args.cot_guard_weight, args.wave3_majority_floor, runner.COEV_SCHEMAS[arch]) == (guard, floor, schema)
        assert cfg.get("wave3_majority_floor", 0.0) == floor

    script = REPO_ROOT / "scripts" / "run_colab_coev.sh"
    subprocess.run(["bash", "-n", str(script)], check=True)
    func_block = "format_coev_progress() {" + script.read_text().split("format_coev_progress() {", 1)[1].split("\n  }\n", 1)[0] + "\n}\nformat_coev_progress"
    groups = {"anchor": 0.95, "attn_in": 1.02, "mlp_in": 0.98}
    event = dict(
        event="chunk",
        chunk=3,
        step=24,
        seconds_per_step=1.6,
        judge_gain_committed=0.004,
        post_commit_kl=0.012,
        accepted_new=True,
        mean_gear_exp=groups,
        mean_gear_cot=groups,
        mean_gear_snap=groups,
        transient_damped=False,
        w_quiz=0.64,
    )
    printed = subprocess.run(
        ["bash", "-c", "STEPS=12000 EVAL_EVERY=1000 VRAM_GB=40\n" + func_block],
        input=json.dumps(event),
        text=True,
        check=True,
        capture_output=True,
    ).stdout
    assert "g_exp(0.95,1.02,0.98) g_cot(0.95,1.02,0.98) g_snap(0.95,1.02,0.98) w_q=0.64" in printed
    print("Runner & Colab script: Schema 33 defaults (guard=0.0, floor=0.35), bash syntax OK, and live w_q telemetry.")


def test_resume_and_cross_schema_rejection():
    data = patterned_stream()
    with tempfile.TemporaryDirectory(dir=REPO_ROOT) as tmp:
        root = Path(tmp)
        base = root / "base"
        config = make_toy_llama(55).config
        config.num_hidden_layers = 3
        from transformers import LlamaForCausalLM

        LlamaForCausalLM(config).to(torch.bfloat16).save_pretrained(base)
        with patch.object(runner, "save_coev_checkpoint", wraps=runner.save_coev_checkpoint) as saves:
            full = run_toy_checkpoint(base, root / "full_v33", data, 6, arch="v33")
            full_native = {k: v.clone() for k, v in saves.call_args.args[1].model.state_dict().items()}
        split = root / "v33"
        part = run_toy_checkpoint(base, split, data, 4, arch="v33")
        assert part["coev_schema"] == runner.COEV_V33_CHECKPOINT_SCHEMA == 33
        assert part["coev"]["coev_arch"] == "v33"
        for k in ("ema_quiz_rate", "ema_cot_rate", "ema_quiz_spread", "ema_cot_spread", "ema_gain_spread", "spread_calibrated"):
            assert k in part["coev"], k
        assert part["coev"]["state"]["prev_signal"].shape == (8,)
        assert part["coev"]["state"]["prev_situation"].shape == (6,)

        with patch.object(runner, "save_coev_checkpoint", wraps=runner.save_coev_checkpoint) as saves:
            resumed = run_toy_checkpoint(base, split, data, 6, arch="v33")
            assert_identical(full_native, saves.call_args.args[1].model.state_dict(), "BF16 host v33")
        assert_identical(full, resumed, "schema 33 checkpoint")
        contract = json.loads((split / "RUN_CONTRACT.json").read_text())
        assert contract["mode"] == "centipede-soma-coev-v33"
        assert contract["coev_settings"]["coev_arch"] == "v33"
        assert "cot_guard_weight" not in contract["coev_settings"]

        schemas = {"v2": 20, "v31": 31, "v32": 32, "v33": 33}
        for arch in ("v2", "v31", "v32"):
            payload = run_toy_checkpoint(base, root / arch, data, 2, arch=arch)
            assert payload["coev_schema"] == schemas[arch]
        rejected_pairs = 0
        for source in schemas:
            for target in schemas:
                if source != target:
                    rejected_pairs += 1
                    ckpt = root / source / "checkpoint_latest.pt"
                    expect_value_error(
                        lambda ckpt=ckpt, target=target: runner.restore_coev_checkpoint(
                            ckpt,
                            None,
                            SimpleNamespace(coev_arch=target),
                            contract,
                            6,
                            allow_migration=True,
                            allow_stream_upgrade=True,
                        ),
                        "schema",
                    )
        assert rejected_pairs == 12

    with engine() as eng:
        base_digest = runner.coev_digest(eng.soma, eng)
        for field_name, new_val in (
            ("ema_quiz_rate", -0.35),
            ("ema_cot_rate", 0.42),
            ("ema_quiz_spread", 0.008),
            ("ema_cot_spread", 0.001),
            ("ema_gain_spread", 0.004),
            ("spread_calibrated", True),
        ):
            old_val = getattr(eng, field_name)
            setattr(eng, field_name, new_val)
            assert runner.coev_digest(eng.soma, eng) != base_digest, field_name
            setattr(eng, field_name, old_val)
        assert runner.coev_digest(eng.soma, eng) == base_digest
    print("Resume: Schema 33 bitwise --auto-resume parity, Pareto state digest integrity, and all 12 cross-schema rejections.")


def main():
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "" and os.environ.get("OMP_NUM_THREADS") == "1"
    torch.set_num_threads(1)
    checks = (
        test_self_balancing_controller,
        test_dual_mode_judge_zero_extra_forwards,
        test_primal_dual_symmetry_and_recovery,
        test_fast_vs_strict_rerollout_and_telemetry,
        test_reflex_v33,
        test_runner_and_colab_formatter,
        test_resume_and_cross_schema_rejection,
    )
    with (
        torch.inference_mode(),
        patch.object(torch.autograd, "backward", side_effect=AssertionError("Unexpected backward")),
        patch.object(torch.autograd, "grad", side_effect=AssertionError("Unexpected gradient")),
    ):
        for check in checks:
            check()
    print(f"ALL {len(checks)} MEJA V3.3 CPU GATES PASSED 100%!")


if __name__ == "__main__":
    main()
