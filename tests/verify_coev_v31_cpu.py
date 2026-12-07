#!/usr/bin/env python3
"""Offline CPU gates for the v3.1 co-evolution controller and its checkpoint contract."""

from contextlib import contextmanager, redirect_stdout
from dataclasses import replace
import io
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn
from torch.utils._python_dispatch import TorchDispatchMode
from transformers import LlamaForCausalLM

from verify_coev_v2_cpu import REPO_ROOT, SOMA_SRC, make_toy_llama, make_toy_stream
from coev_ganglion import (
    CoevEngine, DualClutchGanglion, FusedFactorBank, TestTimeReflex, build_ganglion_static_v31, build_metameric_maps,
)
from forage import Soma, merge
from mukade_fusion import ROLES, UNIFIED_VARIANT, rms_norm_jvp
from stream import Stream, digest
from wave import HighRank, Waves, Weights
import run_centipede_soma_coev as runner


@contextmanager
def toy_engine(stream, *, seed=88, **options):
    cfg = json.loads((SOMA_SRC / "config.json").read_text())
    cfg.update(coev_arch="v31", variant=UNIFIED_VARIANT, batch=4, fb_dim=16, filter_dim=8, amplitude=0.025)
    soma = Soma(make_toy_llama(seed), cfg, pad=0)
    try:
        yield CoevEngine(soma, stream, coev_arch="v31", pop_pairs=3, judge_size=6, **options)
    finally:
        soma.weights.close()


def assert_identical(a, b, path="state"):
    if torch.is_tensor(a):
        assert a.dtype == b.dtype and a.shape == b.shape, path
        a_bytes = a.contiguous().reshape(-1).view(torch.uint8)
        b_bytes = b.contiguous().reshape(-1).view(torch.uint8)
        assert torch.equal(a_bytes, b_bytes), path
    elif isinstance(a, dict):
        assert a.keys() == b.keys(), path
        for key in a:
            assert_identical(a[key], b[key], f"{path}.{key}")
    elif isinstance(a, (list, tuple)):
        for i, (left, right) in enumerate(zip(a, b, strict=True)):
            assert_identical(left, right, f"{path}[{i}]")
    else:
        assert a == b, path


def test_controller():
    with toy_engine(make_toy_stream()) as eng:
        net = eng.net
        assert isinstance(net, DualClutchGanglion) and net.num_params == 1498
        assert [sum(p.numel() for p in layer.parameters()) for layer in net.children()] == [576, 576, 312, 34]
        assert all(not p.requires_grad for p in net.parameters())
        # Reorder matrix IDs and exercise a middle layer and a one-layer host.
        for layer_count in (3, 1):
            segments = [(l, r) for r in reversed(ROLES) for l in reversed(range(layer_count))]
            layers, roles = zip(*segments)
            anchors = tuple(i for i, r in enumerate(roles) if r in ("o_proj", "down_proj"))
            topo = replace(eng.topology, layers=tuple(range(layer_count)), matrix_layer=layers,
                           matrix_role=roles, anchor_indices=anchors)
            maps = build_metameric_maps(topo, eng.device)
            prev, pv, nxt, nv, means = maps
            static = build_ganglion_static_v31(topo, eng.device)
            assert static.shape == (len(segments), 10) and prev.dtype == nxt.dtype == torch.long
            for i, (l, role) in enumerate(segments):
                depth = 2 * l / (layer_count - 1) - 1 if layer_count > 1 else 0.0
                expected = [depth, depth**2 - 1/3, float(i in anchors), *(float(r == role) for r in ROLES)]
                torch.testing.assert_close(static[i], torch.tensor(expected))
                assert pv[i] == (l > 0) and nv[i] == (l + 1 < layer_count)
                assert prev[i] == (segments.index((l-1, role)) if l else 0)
                assert nxt[i] == (segments.index((l+1, role)) if l+1 < layer_count else 0)
                assert_identical(means[i], torch.tensor([1/7 if ll == l else 0.0 for ll in layers]))
            state = net.initial_state(len(segments), eng.device)
            n = len(segments)
            exp, desc = torch.linspace(0.2, 1.4, n), torch.linspace(1.7, 0.3, n)
            conf, norm = torch.linspace(-2, 2, n), torch.linspace(-10, 10, n)
            captured = []
            with net.u.register_forward_pre_hook(lambda _, inputs: captured.append(inputs[0])):
                g_exp, g_desc, skip, h = net(static, conf, exp, desc, state["h"], norm, -norm,
                                             state["prev_signal"], maps)
            for gear in (g_exp, g_desc, skip):
                assert_identical(gear, torch.ones(n))
            assert h.shape == (n, 6)
            offsets = torch.stack((exp - 1, desc - 1), dim=1)
            expected_local = torch.stack((conf.clamp(0, 1), exp-1, desc-1, norm.clamp(-5, 5),
                                          (-norm).clamp(-5, 5), desc-1-(desc-1).mean()), dim=1)
            expected_neighbors = torch.cat((offsets[prev]*pv[:, None], offsets[nxt]*nv[:, None], means @ offsets), dim=1)
            assert_identical(captured[0][:, 10:16], expected_local)
            assert_identical(captured[0][:, 23:29], expected_neighbors)
        rec = dict(coefficients=[-1., 0., 0., 3.], trial_means=[[[0., 0.], [0., 0.]]] * 4,
                   kl=[2.], snr=14., vec_align=-2., eta_opt=1.5)
        assert_identical(eng._make_signal(rec, 10.), torch.tensor([0., 4., 4., -1., 4., .75, 1.]))
        rec.update(coefficients=[0.] * 4, eta_opt=-1.)
        assert_identical(eng._make_signal(rec, 0.)[-2:], torch.zeros(2))
        net.head.bias.copy_(torch.tensor([-1., 0.5]))
        before = [m.parameter.clone() for m in eng.soma.weights.matrices]
        scores = iter((0., 1.))
        example = make_toy_stream()["train"][0]["example"]
        result = TestTimeReflex(eng.soma, net).solve(example, lambda _: next(scores), budget=1, alpha=0.01)
        desc = net.GEAR_DESC_MAX * torch.sigmoid(net.head.bias[1] + net.BIAS_DESC)
        torch.testing.assert_close(result["best_scales"], (0.01 * desc).expand_as(result["best_scales"]))
        assert_identical(before, [m.parameter for m in eng.soma.weights.matrices])
    print("Controller: 1,498 parameters, both neutral outputs exactly 1.0, topology and broadcast verified.")


class CountAddmm(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.count = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func in (torch.ops.aten.addmm.default, torch.ops.aten.addmm.out, torch.ops.aten.addmm_.default):
            self.count += 1
        return func(*args, **(kwargs or {}))


def sparse_waves(weights):
    factors, descent = [], []
    for i, m in enumerate(weights.matrices):
        rows, cols = m.master.shape
        a, b = torch.zeros(4, rows), torch.zeros(4, cols)
        a[0, 0], b[0, 0] = 1., 1.
        factors.append((a, b))
        if i in (1, 2):
            u, v = torch.zeros(rows, 1), torch.zeros(1, cols)
            u[1, 0], v[0, 1] = 1., 1.
            descent.append(HighRank(u, v, torch.tensor(True), u.square().sum(1), v.square().sum(0)))
        else:
            descent.append(None)
    return Waves(factors, descent, torch.empty(3, 0, 0), True, base_high=descent,
                 has_rank1=tuple(i in (0, 1) for i in range(len(factors))))


def test_factor_bank():
    with toy_engine(make_toy_stream()) as eng:
        w = eng.soma.weights
        waves = sparse_waves(w)
        bank = FusedFactorBank(w, dual_clutch=True)
        norm = torch.zeros(len(w.matrices), 2)
        start = [m.master.clone() for m in w.matrices]
        w.gear.fill_(0.5)
        w.gear_desc.fill_(1.25)
        w.install_observer = bank.observe_install
        for t in range(2):
            bank.begin_step(len(start), eng.device)
            with CountAddmm() as calls:
                w.install(waves, torch.tensor([1.+t, 0., 0., 2.-t]))
            assert calls.count == 3
            exp_rms = torch.zeros(len(start))
            desc_rms = torch.zeros_like(exp_rms)
            for i in (0, 1):
                exp_rms[i] = w.matrices[i].scale * (1.+t) / start[i].numel()**0.5
            for i in (1, 2):
                desc_rms[i] = w.matrices[i].scale * (2.-t) / start[i].numel()**0.5
            prev = norm
            norm = bank.end_step(w.confidence.clone(), prev, torch.zeros(7))
            trace = bank.steps[-1]
            assert trace.exp_factors_by_matrix.keys() == {0, 1} and trace.desc_factors_by_matrix.keys() == {1, 2}
            assert_identical(trace.norm_exp_prev, prev[:, 0])
            assert_identical(trace.norm_desc_prev, prev[:, 1])
            for i, raw in enumerate((exp_rms, desc_rms)):
                torch.testing.assert_close(norm[:, i], (raw-raw.mean()) / raw.std(correction=0))
        w.install_observer = None
        parent = [m.master.clone() for m in w.matrices]
        for i, m in enumerate(w.matrices):
            expected = start[i].clone()
            if i in (0, 1):
                expected[0, 0] += m.scale * 3 * 0.5
            if i in (1, 2):
                expected[1, 1] += m.scale * 3 * 1.25
            torch.testing.assert_close(m.master, expected, atol=2e-8, rtol=1e-6)
        exp_steps = torch.tensor([0.7, 1.1])[:, None].expand(-1, len(start))
        desc_steps = torch.tensor([1.6, 0.2])[:, None].expand_as(exp_steps)
        for commit in (False, True):
            with CountAddmm() as calls:
                bank.apply_gears_dual(exp_steps, desc_steps, commit_master=commit)
            assert calls.count == 3
            for i, m in enumerate(w.matrices):
                expected = start[i].clone()
                if i in (0, 1):
                    expected[0, 0] += m.scale * (0.7 + 2 * 1.1)
                if i in (1, 2):
                    expected[1, 1] += m.scale * (2 * 1.6 + 0.2)
                torch.testing.assert_close(m.parameter, m.native(expected), atol=2e-8, rtol=1e-6)
                if commit:
                    assert_identical(m.parameter, m.native(m.master))
                else:
                    assert_identical(m.master, parent[i])
    print("Factor bank: separate norms and factors, sparse installs, one addmm per matrix in screening and commit.")


def test_replay_and_rerollout():
    stream = make_toy_stream()
    pairs = [(stream["train"][8*i:8*i+4], stream["train"][8*i+4:8*i+8]) for i in range(4)]
    strict_result = None
    for strict in (True, True, False):
        with toy_engine(stream, strict_rerollout=strict, kl_max=0.5, sigma=0.2, lr=0.08) as eng:
            eng.net.head.bias.copy_(torch.tensor([-0.45, 0.35]))
            eng.es.theta.copy_(nn.utils.parameters_to_vector(eng.net.parameters()))
            original_eval = eng._eval_model
            calls = 0

            def constructive_judge():
                nonlocal calls
                calls += 1
                nll, kl = original_eval()
                # Select the same ES winner on each run, then compare its unmodified judge NLL.
                return nll + {1: 0.5, 2: 0.25}.get(calls, 0.), kl

            with patch.object(eng, "_eval_model", side_effect=constructive_judge):
                records, summary = eng.run_chunk(pairs)
            assert summary["accepted_new"] and not summary["transient_damped"]
            assert summary["mean_gear"] == summary["mean_gear_desc"] != summary["mean_gear_exp"]
            assert summary["rerollout_chunks"] == int(strict)
            assert summary["soma_steps_run"] == len(pairs) * (1 + int(strict))
            assert all(torch.equal(m.parameter, m.native(m.master)) for m in eng.soma.weights.matrices)
            nll, _ = eng.evaluator.eval_model(eng.soma.model)
            if strict:
                result = (eng.soma.state({}), eng.state_dict(), records, summary, nll)
                if strict_result is None:
                    strict_result = result
                else:
                    assert_identical(strict_result, result, "strict rerollout")
            else:
                assert_identical(eng.es.theta, strict_result[1]["es"]["theta"])
                error = abs(nll - strict_result[-1])
                assert error < 5e-3, error
    print(f"Replay: unequal clutches, fast versus strict |dNLL|={error:.3g}, repeated strict run 0.0 diff.")


def test_decision_gate():
    stream = make_toy_stream()
    pairs = [(stream["train"][:4], stream["train"][4:8])]
    for strict in (False, True):
        with toy_engine(stream, strict_rerollout=strict, sigma=0.3, lr=0.5, kl_max=0.03) as eng:
            soma = eng.soma
            w = soma.weights
            waves = sparse_waves(w)
            m = w.matrices[0]
            es = eng.es
            es.m.fill_(0.001)
            es.v.fill_(0.003)
            es.t = 7
            original_es = es.state_dict()
            randn = torch.randn
            rollout = eng._execute_rollout
            parent = {}

            def exploration_noise(*args, **kwargs):
                noise = randn(*args, **kwargs)
                if kwargs.get("generator") is eng.es_rng:
                    # Perturb the exploration head bias only. RankAdam still ranks the actual host changes.
                    noise.zero_()
                    noise[:, -2] = 1.
                return noise

            def fixed_wave_step(*_):
                if scenario != "idle":
                    w.install(waves, torch.tensor([1., 0., 0., 1.]))
                soma.step += 1
                return dict(coefficients=[1., 0., 0., 1.], trial_means=[[[0., 0.], [0., 0.]]] * 4,
                            kl=[0.], snr=0., vec_align=0., eta_opt=1.)

            def observe_parent(*args, **kwargs):
                result = rollout(*args, **kwargs)
                if kwargs.get("bank_obs") is not None:
                    parent["state"] = {k: v.clone() for k, v in result[-1].items()}
                    parent["masters"] = [mat.master.clone() for mat in w.matrices]
                return result

            def judge_weights():
                delta = (m.parameter[0, 0].item() - start_weight) / m.scale.item()
                if scenario == "rescue":
                    # The parent and every projection breach the ceiling. Only an intermediate clutch rescues it.
                    return 4. + delta, 0.0 if 0.52 < delta < 0.995 else 0.25
                if scenario == "project":
                    parent_cost = 1.6 if abs(delta - 1.0) < 1e-4 else 0.0
                    return 4. - 2 * delta + parent_cost, 0.035 if delta > 1.01 else 0.
                if scenario == "reject":
                    return 4. - (1. if abs(delta - 1.0) < 1e-4 else 0.), 0.
                return 4. + delta, 0.

            with (patch.object(torch, "randn", side_effect=exploration_noise),
                  patch.object(soma, "update", side_effect=fixed_wave_step),
                  patch.object(eng, "_execute_rollout", side_effect=observe_parent),
                  patch.object(eng, "_eval_model", side_effect=judge_weights)):
                for scenario in ("rough", "rough", "rough", "reject", "idle", "rescue"):
                    start_weight = m.parameter[0, 0].item()
                    _, summary = eng.run_chunk(pairs)
                    if scenario == "rescue":
                        assert summary["accepted_new"] and not summary["transient_damped"]
                        assert summary["judge_gain_new"] < 0 and summary["base_anchor_kl"] <= eng.kl_max
                        assert not torch.equal(original_es["theta"], es.theta)
                        break
                    assert not summary["accepted_new"]
                    assert_identical(es.state_dict(), original_es, f"{scenario}.RankAdam")
                    assert_identical(nn.utils.parameters_to_vector(eng.net.parameters()), original_es["theta"])
                    for key in ("gear_exp", "gear_desc", "h"):
                        assert_identical(eng.state[key], parent["state"][key], key)
                    assert_identical(w.gear, eng.state["gear_exp"])
                    assert_identical(w.gear_desc, eng.state["gear_desc"])
                    if scenario == "rough":
                        assert summary["transient_damped"]
                        assert summary["judge_gain_parent"] < summary["judge_gain_new"] < 0.
                        assert summary["judge_gain_committed"] == summary["judge_gain_new"]
                        assert start_weight < m.master[0, 0] < parent["masters"][0][0, 0]
                        assert_identical(m.parameter, m.native(m.master))
                    else:
                        assert not summary["transient_damped"]
                        assert_identical([mat.master for mat in w.matrices], parent["masters"])

                # Start another trial with neutral parent gears and exercise candidate KL projection.
                es.load_state_dict(original_es)
                nn.utils.vector_to_parameters(es.theta, eng.net.parameters())
                eng.state = eng.net.initial_state(len(w.matrices), eng.device)
                scenario = "project"
                start_weight = m.parameter[0, 0].item()
                _, summary = eng.run_chunk(pairs)
                assert summary["accepted_new"] and summary["proj_scale"] == 0.5
                assert 0.5 < summary["min_gear_exp"] < 0.75
                assert abs(summary["mean_gear_desc"]["anchor"] - 0.5) < 0.02
                assert_identical(w.gear_desc, eng.state["gear_desc"])

                es.load_state_dict(original_es)
                nn.utils.vector_to_parameters(es.theta, eng.net.parameters())
                eng.state = eng.net.initial_state(len(w.matrices), eng.device)
                eng.anti_cowardice_gate = False
                scenario = "rough"
                start_weight = m.parameter[0, 0].item()
                _, summary = eng.run_chunk(pairs)
                assert summary["judge_gain_parent"] < summary["judge_gain_new"] < 0.
                assert summary["accepted_new"] and not summary["transient_damped"]
                saved = eng.state_dict()
                eng.anti_cowardice_gate = True
                eng.load_state_dict(saved)
                assert not eng.anti_cowardice_gate
    print("Decision gate: three transient commits with 0.0 permanent drift, full rejection, idle, KL rescue and projection.")


def test_majority_floor():
    def metrics_for(n_positive, negative):
        metrics = torch.zeros(4, 2, 4, 12)
        delta = torch.tensor([0.15] + [0.002] * (n_positive - 1) + [negative] * (12 - n_positive))
        # A zero-mean exploratory wave contributes held-out variance to the pooled Wiener estimate.
        exploration = torch.tensor([0.04, -0.04] * 6)
        metrics[0, 0, 0], metrics[0, 1, 0] = exploration, -exploration
        metrics[3, 0, 0], metrics[3, 1, 0] = delta, -delta
        return metrics

    for gram in (None, torch.eye(4).expand(12, 4, 4)):
        for n, neg, survives in ((9, -0.001, True), (5, -0.001, False), (6, -0.001, False), (9, -0.08, False)):
            metrics = metrics_for(n, neg)
            kwargs = dict(nonneg_last_wave=True, fisher_gram=gram)
            old, eta, wiener, _ = merge(metrics, 0.35, 2., **kwargs)
            new, new_eta, new_wiener, _ = merge(metrics, 0.35, 2., wave3_majority_floor=0.35, **kwargs)
            assert old[3] == 0. and (new[3] > 0.).item() == survives
            assert_identical(new[:3], old[:3])
            assert_identical((eta, wiener), (new_eta, new_wiener))
            if survives:
                assert eta == wiener == 0.
                majority_co = new[3].item()
            assert_identical(merge(metrics, 0.35, 2.), merge(metrics, 0.35, 2., wave3_majority_floor=0.35))
    print(f"Wave 3: Wiener eta=0.0, 9/12 majority coefficient={majority_co:.7f}, tie, minority and negative mean zero.")


def test_feedback():
    config = make_toy_llama(123).config
    config.num_hidden_layers = 24

    def calibrate(arch, prior_batches):
        torch.manual_seed(17)
        model = LlamaForCausalLM(config).eval().requires_grad_(False)
        w = Weights(model, 8, 42, variant=UNIFIED_VARIANT, coev_arch=arch)
        try:
            idx = list(w.topology.anchor_indices)
            n, probes, hidden = len(idx), 3, config.hidden_size
            assert n == 48
            factors = [(torch.zeros(4, m.master.shape[0]), None) for m in w.matrices]
            for i in idx:
                factors[i][0][:probes, 0] = 1.
            directions = torch.zeros(probes, n, 8)
            directions[:, :, 0] = 1.
            waves = Waves(factors, [], directions, False, probe_indices=tuple(idx))
            projections = torch.eye(n).expand(probes, -1, -1)
            # Independent columns identify residuals with known cosines, including a capped and a negative anchor.
            cosines = torch.tensor([0.1, 0.6, -0.2] * (n // 3))
            residual = torch.zeros(probes, n, 8)
            residual[:, :, 0] = cosines
            residual[:, :, 1] = (1. - cosines.square()).sqrt()
            w.last_norm_in_resp = torch.randn(n, hidden)
            dx = torch.zeros(probes, n, hidden)
            dx[:, :, 0] = 1.
            skip = rms_norm_jvp(w.final_norm, w.last_norm_in_resp[None], dx) @ w.q_top
            w.feedback_batches = prior_batches
            w.calibrate_feedback(waves, projections, skip + residual, torch.zeros(n, hidden), torch.tensor(0.))
            assert w.confidence[list(w.topology.inner_indices)].count_nonzero() == 0
            return w.confidence[idx].clone(), w.chan_conf.clone(), cosines
        finally:
            w.close()

    for prior in (0, 63):
        legacy, chan_old, expected = calibrate("v2", prior)
        dual, chan_new, _ = calibrate("v31", prior)
        torch.testing.assert_close(legacy, expected / min(prior + 1, 16))
        corrected = torch.where(expected > 0., (expected * 4).clamp_max(0.85), expected)
        torch.testing.assert_close(dual, corrected / min(prior + 1, 64))
        assert_identical(chan_old, chan_new)
        if prior == 0:
            assert (dual[expected > 0.] > legacy[expected > 0.]).all() and dual.max() <= 0.85
    print("Calibration: 48 anchors / 3 probes, positive gain ×4 capped at 0.85, 64-batch EMA and channel parity.")


def test_contract():
    args = ["--omni-dir", ".", "--save-dir", "."]
    old, old_cfg = runner.parse_args(args)
    explicit, explicit_cfg = runner.parse_args(args + ["--coev-arch", "v2"])
    assert old.coev_arch == "v2" and old.wave3_majority_floor == explicit.wave3_majority_floor == 0.
    assert old_cfg == explicit_cfg and {"coev_arch", "wave3_majority_floor"}.isdisjoint(old_cfg)
    for extra, floor in (([], .35), (["--wave3-majority-floor", "0"], 0.)):
        new, new_cfg = runner.parse_args(args + ["--coev-arch", "v31", *extra])
        assert new_cfg["coev_arch"] == "v31" and new_cfg["wave3_majority_floor"] == new.wave3_majority_floor == floor
    v2_floor, v2_floor_cfg = runner.parse_args(args + ["--coev-arch", "v2", "--wave3-majority-floor", "0.25"])
    assert v2_floor_cfg["wave3_majority_floor"] == 0.25
    assert runner.COEV_CHECKPOINT_SCHEMA == 20 and runner.COEV_V31_CHECKPOINT_SCHEMA == 31
    assert not hasattr(runner, "V292_SOURCE_HASHES"), "Live file SHA256s must never be spoofed!"
    print("Contracts: v2 defaults, honest live source hashes and schema 20; v31 floor override and schema 31.")


def run_toy_checkpoint(base, out, stream, steps, *, arch="v31"):
    out.mkdir(exist_ok=True)
    argv = ["--device", "cpu", "--offline", "--deterministic", "--auto-resume", "--omni-dir", str(base),
            "--save-dir", str(out), "--master-mmap-dir", str(out / "fp32"),
            "--steps", str(steps), "--horizon-steps", "6", "--chunk-steps", "2", "--eval-every", "2",
            "--pop-pairs", "2", "--judge-size", "6", "--skip-v15-eval", "--canary-step", "0"]
    if arch != "v2":
        argv += ["--coev-arch", arch]
    args, cfg = runner.parse_args(argv)
    cfg.update(batch=4, fb_dim=16, filter_dim=8, amplitude=.025)
    feeder = Stream(stream, cfg["batch"], bank_balanced=True)
    audit = dict(stream_sha256=runner.stable_id(stream), banks=["arc", "mmlu", "gsm", "code_opencode"],
                 steps=6, pairs=6)
    latest = out / "checkpoint_latest.pt"
    with redirect_stdout(io.StringIO()):
        runner.run(args, cfg, base, SimpleNamespace(pad_token_id=0), stream, feeder, audit, {"commit": "toy"}, latest)
    return torch.load(latest, map_location="cpu", weights_only=True)


def test_bf16_mmap_resume():
    stream = make_toy_stream(n_examples=200)
    with tempfile.TemporaryDirectory(dir=REPO_ROOT) as tmp:
        root = Path(tmp)
        base = root / "base"
        config = make_toy_llama(55).config
        config.num_hidden_layers = 3
        LlamaForCausalLM(config).to(torch.bfloat16).save_pretrained(base)
        with patch.object(runner, "save_coev_checkpoint", wraps=runner.save_coev_checkpoint) as saves:
            full = run_toy_checkpoint(base, root / "full", stream, 6)
            full_native = saves.call_args.args[1].model.state_dict()
        split_dir = root / "split"
        partial = run_toy_checkpoint(base, split_dir, stream, 4)
        assert partial["coev_schema"] == 31 and partial["coev"]["ratcheted_steps"] == [2]
        assert partial["soma"]["model"]["model.embed_tokens.weight"].dtype == torch.bfloat16
        assert partial["coev"]["evaluator_base_logp"] is not None
        assert list((split_dir / "fp32").glob("matrix-*.f32"))
        with patch.object(runner, "save_coev_checkpoint", wraps=runner.save_coev_checkpoint) as saves:
            resumed = run_toy_checkpoint(base, split_dir, stream, 6)
            assert_identical(full_native, saves.call_args.args[1].model.state_dict(), "BF16 native weights")
        assert resumed["coev"]["ratcheted_steps"] == [2, 4]
        assert resumed["coev"]["coev_arch"] == "v31" and resumed["coev"]["anti_cowardice_gate"]
        assert_identical(resumed["soma"]["unified_gear_desc"], resumed["coev"]["state"]["gear_desc"])
        assert_identical(full, resumed, "checkpoint")
        contract = json.loads((split_dir / "RUN_CONTRACT.json").read_text())
        assert contract == resumed["signature"]
        for section in ("config", "coev_settings"):
            assert contract[section]["coev_arch"] == "v31" and contract[section]["wave3_majority_floor"] == .35
        events = [json.loads(line) for line in (split_dir / "metrics.jsonl").read_text().splitlines()]
        assert any(e["event"] == "resume" and e["step"] == 4 and e["master_storage"] == "mmap" for e in events)
        assert any(e["event"] == "anchor_ratchet" and e["step"] == 4 for e in events)
        try:
            runner.restore_coev_checkpoint(split_dir / "checkpoint_latest.pt", None, SimpleNamespace(coev_arch="v2"),
                                           contract, 6, allow_migration=True)
        except ValueError as exc:
            assert "schema" in str(exc)
        else:
            raise AssertionError("v2 accepted a schema-31 checkpoint")
    print("Auto-resume: BF16 host, mmap masters and two ratchets; full schema-31 checkpoints match bit for bit.")


def main():
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "", "Run with CUDA_VISIBLE_DEVICES=''"
    torch.set_num_threads(1)
    tests = (test_controller, test_factor_bank, test_replay_and_rerollout, test_decision_gate,
             test_majority_floor, test_feedback, test_contract, test_bf16_mmap_resume)
    with (torch.inference_mode(),
          patch.object(torch.autograd, "backward", side_effect=AssertionError("Unexpected backward")),
          patch.object(torch.autograd, "grad", side_effect=AssertionError("Unexpected gradient"))):
        for check in tests:
            check()
    print(f"ALL {len(tests)} UNIFIED CENTIPEDE-SOMA V3.1 GATES PASSED 100%!")


if __name__ == "__main__":
    main()
