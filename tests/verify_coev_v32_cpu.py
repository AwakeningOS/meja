#!/usr/bin/env python3
"""Offline CPU verification of MeJA v3.2, from physical pullbacks to ES, reflex and resume."""

from contextlib import contextmanager
from dataclasses import replace
import gzip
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
from verify_coev_v31_cpu import CountAddmm, assert_identical, run_toy_checkpoint
import coev_ganglion as ganglion
import forage
import mukade_fusion as fusion
import run_centipede_soma_coev as runner
from coev_ganglion import CoevEngine, FusedFactorBank, TestTimeReflex, TriClutchGanglion
from forage import Soma, compute_batch_situation
from metabolism import batch_for, forward, head_logits, hidden_forward
from wave import HighRank, Waves, quadrature_weights


def patterned_stream():
    """Unseen prompts share a bank-specific answer pattern; blocks alternate quiz and reasoning lengths."""
    data = make_toy_stream()
    for i, row in enumerate(data["train"] + data["holdout"]):
        ex = row["example"]
        length = (5, 28)[(i // 8) % 2]
        role = i % 4
        ex["ids"] = ex["ids"][:7] + [60 + role] + ([30 + role, 40 + role] * 14)[:length]
    return data


@contextmanager
def engine(stream=None, *, arch="v32", **options):
    cfg = json.loads((SOMA_SRC / "config.json").read_text())
    cfg.update(coev_arch=arch, variant=fusion.UNIFIED_VARIANT, batch=4, fb_dim=16, filter_dim=8, amplitude=.025)
    soma = Soma(make_toy_llama(88), cfg, 0)
    try:
        yield CoevEngine(soma, stream or patterned_stream(), coev_arch=arch, pop_pairs=3, judge_size=6, **options)
    finally:
        soma.weights.close()


def open_feedback(w):
    w.feedback.normal_(std=.05)
    w.confidence.fill_(.45)
    w.chan_conf.fill_(.8)
    w.fb_steps, w.feedback_batches = 12, 64


def condition_on_balance(net):
    # Route the actual situation feature through a single hidden unit to each output.
    net.u.weight.zero_()
    net.u.bias.zero_()
    net.u.weight[0, net.STATIC_DIM + net.LOCAL_DIM + net.BROADCAST_DIM] = 1.
    net.v.weight.zero_()
    net.v.bias.fill_(1.)
    net.head.weight[:, 0].copy_(torch.tensor([.5, .8, -.9]))


def capture(soma, examples):
    batch = batch_for(examples, soma.pad, soma.device, soma.cfg["lm_chunk"])
    cap = fusion.LayerInputCapture(unified=True)
    with cap.record(soma.model, soma.weights.topology, batch):
        orig = forward(soma.model, batch, weights=soma.weights, capture_error=True)
    soma.weights.token_inputs.clear()
    return batch, cap, orig


def test_live_controller():
    with engine() as eng:
        net = eng.net
        assert isinstance(net, TriClutchGanglion) and net.num_params == 1971
        assert [sum(p.numel() for p in layer.parameters()) for layer in net.children()] == [768, 768, 384, 51]
        assert all(not p.requires_grad for p in net.parameters())

        segments = [(i, r) for r in reversed(fusion.ROLES) for i in (2, 0, 1)]
        layers, roles = zip(*segments)
        anchors = tuple(i for i, r in enumerate(roles) if r in fusion.ANCHOR_ROLES)
        topo = replace(eng.topology, layers=(0, 1, 2), matrix_layer=layers, matrix_role=roles, anchor_indices=anchors)
        maps = ganglion.build_metameric_maps(topo, eng.device)
        static = ganglion.build_ganglion_static_v31(topo, eng.device)
        n = len(segments)
        state = net.initial_state(n, eng.device)
        assert state.keys() == {"gear_exp", "gear_cot", "gear_snap", "skip_mix", "h", "prev_norm_exp",
                                "prev_norm_cot", "prev_norm_snap", "prev_signal", "prev_situation"}
        assert state["prev_situation"].shape == (6,) and state["prev_situation"].count_nonzero() == 0
        exp, cot, snap = torch.linspace(.3, 1.4, n), torch.linspace(1.6, .2, n), torch.linspace(.1, 1.5, n)
        conf, norm = torch.linspace(-1, 2, n), torch.linspace(-9, 9, n)
        signal, situation = torch.arange(7).float(), torch.arange(6).float()
        inputs = []
        with net.u.register_forward_pre_hook(lambda mod, args: inputs.append(args[0])):
            *neutral, h = net(static, conf, exp, cot, snap, state["h"], norm, -norm, 2*norm, signal, situation, maps)
        assert_identical(neutral, [torch.ones(n)] * 4)
        assert h.shape == (n, 6)
        x, = inputs
        assert x.shape == (n, 47)
        offsets = torch.stack((exp-1, cot-1, snap-1), dim=1)
        local = torch.column_stack((conf.clamp(0, 1), offsets, norm.clamp(-5, 5), (-norm).clamp(-5, 5),
                                    (2*norm).clamp(-5, 5), snap/(snap+cot)-.5, snap-1-(snap-1).mean()))
        assert_identical(x[:, 10:19], local)
        assert_identical(x[:, 19:26], signal.expand(n, -1))
        assert_identical(x[:, 26:32], situation.expand(n, -1))
        for j, (depth, role) in enumerate(segments):
            torch.testing.assert_close(x[j, :10], torch.tensor([depth-1, (depth-1)**2-1/3, float(j in anchors),
                                                                *(float(role == r) for r in fusion.ROLES)]))
            for delta, sl in ((-1, slice(32, 35)), (1, slice(35, 38))):
                sibling = (depth+delta, role)
                expected = offsets[segments.index(sibling)] if sibling in segments else torch.zeros(3)
                assert torch.equal(x[j, sl], expected)
            torch.testing.assert_close(x[j, 38:41], offsets[[i for i, l in enumerate(layers) if l == depth]].mean(0))

        lengths = torch.tensor([8, 9, 23, 24, 42])
        batch = SimpleNamespace(counts=torch.stack((torch.ones_like(lengths), lengths), 1).flatten())
        nll = torch.tensor([.5, 1., 2., 3., 5.])
        score = SimpleNamespace(nll=torch.stack((torch.zeros_like(nll), nll), 1),
                                logit_entropy=torch.tensor(.7), logit_gap=torch.tensor(.25))
        expected = [-.2, (sum(math.log2(1+n) for n in lengths.tolist())/5-4.5)/2.5,
                    -.5, -.5, math.tanh((2.3-1.5)/1.5), math.tanh(4.-.5)]
        torch.testing.assert_close(compute_batch_situation(batch, score), torch.tensor(expected))
        condition_on_balance(net)
        outs = []
        rows = patterned_stream()["train"]
        for i, balance in ((0, 1.), (8, -1.)):
            batch, _, orig = capture(eng.soma, [r["example"] for r in rows[i:i+2]])
            sit = compute_batch_situation(batch, orig)
            assert sit.dtype == torch.float32 and sit.shape == (6,) and sit[0] == balance and sit[5] == 0.
            ones = state["gear_exp"]
            outs.append(net(static, conf, ones, ones, ones, state["h"], norm, norm, norm, signal, sit, maps)[:3])
        assert all(not torch.equal(a, b) for a, b in zip(*outs, strict=True))
    print("Controller: 1,971 parameters, neutral clutches, shuffled topology, and live quiz/CoT sensitivity.")


def test_shared_pullbacks():
    data = patterned_stream()["train"]
    with engine() as eng:
        s = eng.soma
        batch, cap, orig = capture(s, [data[i]["example"] for i in (0, 1, 8, 9)])
        layer = s.weights.topology.layers[0]
        row, pos = batch.response_row, batch.response_pos
        weights = (1. / (batch.size * batch.counts[1::2].float()))[row, None]
        prob = weights / weights.sum()
        dy = (orig.token_top_error, torch.randn_like(orig.token_top_error))
        fields = []
        for d in dy:
            f = d.new_zeros((*batch.valid.shape, d.shape[-1]))
            f[row, pos] = d
            fields.append(f)
        att_args = (layer.attn, cap.x_attn[0], batch.valid, *cap.rotary)
        mlp_args = (layer.mlp, cap.x_mlp[0], row, pos)
        kv = torch.where(batch.valid, .25, 0.)
        kv[row, pos] = 1.
        for centered in (True, False):
            with (patch.object(F, "linear", wraps=F.linear) as projections,
                  patch.object(fusion, "apply_rope", wraps=fusion.apply_rope) as rope):
                att = fusion.exact_attention_pullbacks(*att_args, tuple(fields), kv, decenter_dc=centered)
                assert projections.call_count == 3 and rope.call_count == 2
            with (patch.object(F, "linear", wraps=F.linear) as projections,
                  patch.object(F, "silu", wraps=F.silu) as silu,
                  patch.object(fusion, "silu_prime", wraps=fusion.silu_prime) as slope):
                mlp = fusion.exact_mlp_pullbacks(*mlp_args, dy, decenter_dc=centered, resp_prob=prob)
                assert projections.call_count == 2 and silu.call_count == slope.call_count == 1
            for j in range(2):
                assert_identical(att[j], fusion.exact_attention_pullback(*att_args, fields[j], kv, decenter_dc=centered))
                assert_identical(mlp[j], fusion.exact_mlp_pullback(*mlp_args, dy[j], decenter_dc=centered, resp_prob=prob))
    print("Pullbacks: both cotangents match standalone GQA/RoPE and SwiGLU exactly with one set of projections.")


def test_wave_decomposition():
    with engine() as eng:
        s, w = eng.soma, eng.soma.weights
        data = patterned_stream()["train"]
        batch, cap, orig = capture(s, [data[i]["example"] for i in (0, 1, 8, 9)])
        open_feedback(w)
        topo = w.topology
        w.confidence[list(topo.anchor_indices)] = torch.tensor([.0001, .18, .4, .85])
        gate = torch.ones(w.lines)
        scale = torch.tensor(.31)
        e = orig.token_top_error / orig.nll[:, 1].clamp_min(.5)[batch.response_row, None]
        mu = w._shared_input_means(batch, cap)
        def descent(err=e):
            return w.unified_descent_tri(batch, cap, err, gate, step=7, desc_scale=scale, mu_in_map=mu)

        comb, cot, snap = descent()
        start = [m.master.clone() for m in w.matrices]
        factors = []
        for i, m in enumerate(w.matrices):
            parent = topo.parent_anchor[i]
            blend = w.blend[parent].item()
            phi = .5 * math.pi * min(.75, 1.25*blend) if blend > 1e-4 else 0.
            ws, wc = quadrature_weights(blend, True)
            assert math.isclose(ws, math.cos(phi)) and math.isclose(wc, math.sin(phi))
            assert math.isclose(ws*ws+wc*wc, 1., abs_tol=2e-16)
            depth = topo.matrix_layer[i] / (len(topo.layers)-1)
            leverage = fusion.BASE_LEVERAGE[topo.matrix_role[i]] * (1-.30*max(0., (depth-.75)/.25))
            for weight, rank, c in ((wc, 8, cot[i]), (ws, 12, snap[i])):
                if not weight:
                    assert c is None
                    continue
                assert c.enabled and c.v.shape[0] == c.u.shape[1] == rank
                torch.testing.assert_close((c.u @ c.v).square().mean().sqrt(), scale*leverage*weight)
                assert (c.v @ mu[i]).abs().max() < 2e-5
            x = torch.randn(9, m.master.shape[1])
            split = (x @ snap[i].v.T) @ snap[i].u.T
            if cot[i] is not None:
                split += (x @ cot[i].v.T) @ cot[i].u.T
                assert_identical(comb[i].u, torch.cat((cot[i].u, snap[i].u), dim=1))
                assert_identical(comb[i].v, torch.cat((cot[i].v, snap[i].v), dim=0))
                assert_identical(comb[i].row_power, cot[i].row_power + snap[i].row_power)
                assert_identical(comb[i].col_power, cot[i].col_power + snap[i].col_power)
            else:
                assert comb[i] is snap[i]
            torch.testing.assert_close((x @ comb[i].v.T) @ comb[i].u.T, split, atol=2e-6, rtol=2e-5)
            factors.append((torch.zeros(4, m.master.shape[0]), torch.zeros(4, m.master.shape[1])))
        waves = Waves(factors, comb, torch.empty(3, 0, 0), True, base_high=comb, base_cot=cot, base_snap=snap)
        amplitudes = torch.tensor([0., 0., 0., .375])
        with CountAddmm() as calls:
            w.install(waves, amplitudes)
        assert calls.count == len(w.matrices)
        for i, m in enumerate(w.matrices):
            expected = torch.addmm(start[i], comb[i].u*(m.scale*amplitudes[3]), comb[i].v)
            assert_identical(m.master, expected)
        assert all(c is None for channel in descent(torch.zeros_like(e)) for c in channel)
        for steps, valve in ((0, 1.), (3, 0.), (3, 1e-5)):
            w.fb_steps = steps
            w.chan_conf.fill_(valve)
            combined, closed, direct = descent()
            assert all(c is None for c in closed) and all(a is b for a, b in zip(combined, direct, strict=True))
    print("Wave 3: inherited quadrature, ranks 8/12, DC rejection, closed valves, exact neutral install.")


def sparse_waves(w):
    factors, cot, snap, mask = [], [], [], []
    for i, m in enumerate(w.matrices):
        rows, cols = m.master.shape
        a, b = torch.zeros(4, rows), torch.zeros(4, cols)
        a[0, 0] = b[0, 0] = 1.
        factors.append((a, b))
        mask.append(i in (0, 3))
        for slot, dest in ((1, cot), (2, snap)):
            if i not in (slot, 3, 4):
                dest.append(None)
                continue
            u, v = torch.zeros(rows, 1), torch.zeros(1, cols)
            u[slot, 0] = v[0, slot] = 1.
            dest.append(HighRank(u, v, torch.tensor(i != 4), u[:, 0].square()/cols, v[0].square()/rows))
    return Waves(factors, [None]*len(mask), torch.empty(3, 0, 0), True, has_rank1=tuple(mask),
                 base_high=[None]*len(mask), base_cot=cot, base_snap=snap)


def test_factor_bank():
    with engine() as eng:
        w = eng.soma.weights
        waves = sparse_waves(w)
        bank = FusedFactorBank(w, tri_clutch=True)
        w.install_observer = bank.observe_install
        start = [m.master.clone() for m in w.matrices]
        channels = ((0, 3), (1, 3), (2, 3))
        history = torch.tensor([[.65, 1.5, .75], [1.25, .6, 1.4]])
        norm = torch.zeros(len(start), 3)
        for t, gears in enumerate(history):
            for g, val in zip((w.gear, w.gear_cot, w.gear_snap), gears, strict=True):
                g.fill_(val)
            bank.begin_step(len(start), eng.device)
            with CountAddmm() as calls:
                w.install(waves, torch.tensor([1.+t, 0., 0., 2.-t]))
            assert calls.count == 4
            prev = norm
            situation = torch.full((6,), float(t))
            norm = bank.end_step(w.confidence.clone(), prev, torch.zeros(7), situation)
            st = bank.steps[-1]
            assert_identical((st.norm_prev, st.situation), (prev, situation))
            assert_identical((st.norm_exp_prev, st.norm_cot_prev, st.norm_snap_prev), prev.unbind(-1))
            for j, name in enumerate(("exp", "cot", "snap")):
                assert set(getattr(st, f"{name}_factors_by_matrix")) == set(channels[j])
                raw = torch.zeros(len(start))
                for i in channels[j]:
                    m = w.matrices[i]
                    raw[i] = m.scale*((2.-t) if j else (1.+t))/math.sqrt(m.master.numel())
                torch.testing.assert_close(norm[:, j], (raw-raw.mean())/raw.std(correction=0))
        w.install_observer = None
        def check_weights(gears, masters):
            for i, m in enumerate(w.matrices):
                expected = start[i].clone()
                for j, members in enumerate(channels):
                    if i in members:
                        co = gears.new_tensor([2., 1.] if j else [1., 2.])
                        expected[j, j] += m.scale*(co @ gears[:, j])
                torch.testing.assert_close(m.parameter, m.native(expected), atol=2e-8, rtol=1e-6)
                if masters:
                    assert_identical(m.parameter, m.native(m.master))
        check_weights(history, masters=True)
        parent = [m.master.clone() for m in w.matrices]
        candidates = history.flip((0, 1))
        replay = candidates[:, None, :].expand(-1, len(start), -1)
        for commit in (False, True):
            with CountAddmm() as calls:
                bank.apply_gears(replay, commit_master=commit)
            assert calls.count == 4
            check_weights(candidates, masters=commit)
            if not commit:
                assert_identical(parent, [m.master for m in w.matrices])
    print("Factor bank: independent norms, disabled/sparse factors, one addmm per touched matrix in all three paths.")


def test_es_reachability():
    stream = patterned_stream()
    pairs = [(stream["train"][i:i+4], stream["train"][i+4:i+8]) for i in range(0, 48, 8)]
    with engine(stream, kl_max=0., outer_kl_max=0., sigma=.45) as eng:
        s, net = eng.soma, eng.net
        w = s.weights
        open_feedback(w)
        condition_on_balance(net)
        eng.es.theta.copy_(nn.utils.parameters_to_vector(net.parameters()))
        live, built, traces, screened = [], [], [], []
        randn, evaluate = torch.randn, eng._eval_model
        build, unroll = w.unified_factors, eng.unroll_ganglion
        head_offset = sum(p.numel() for name, p in net.named_parameters() if not name.startswith("head."))

        def head_noise(*args, **kwargs):
            result = randn(*args, **kwargs)
            if kwargs.get("generator") is eng.es_rng:
                result.zero_()
                for i in range(3):
                    result[i, head_offset + i*net.HIDDEN_DIM] = 2.
            return result

        def see_live(situation):
            live.append((situation.clone(), torch.stack((w.gear, w.gear_cot, w.gear_snap), -1)))

        def see_factors(*args, **kwargs):
            assert len(live) == len(built) + 1
            waves = build(*args, **kwargs)
            assert waves.high is waves.base_high and waves.probe_gear is None
            built.append(waves)
            return waves

        def see_unroll(theta, init, recorded):
            if not traces:
                traces.extend(recorded)
            return unroll(theta, init, recorded)

        def see_model():
            result = evaluate()
            screened.append((result[0], torch.cat([m.parameter.flatten() for m in w.matrices])))
            return result

        s.step_situation_hook = see_live
        with (patch.object(torch, "randn", side_effect=head_noise),
              patch.object(w, "unified_factors", side_effect=see_factors),
              patch.object(forage, "forward", wraps=forage.forward) as forwards,
              patch.object(eng, "unroll_ganglion", side_effect=see_unroll),
              patch.object(eng, "_eval_model", side_effect=see_model)):
            records, summary = eng.run_chunk(pairs)
        assert forwards.call_count == 2*len(pairs) and len(traces) == len(live) == len(records)
        assert s.step_situation_hook is see_live and w.install_observer is None
        for i, (trace, (situation, gears)) in enumerate(zip(traces, live, strict=True)):
            assert_identical(trace.situation, situation)
            assert situation[0] == (1. if i % 2 == 0 else -1.)
            assert trace.norm_prev.shape == gears.shape == (len(w.matrices), 3)
            if i:
                assert torch.all(gears != live[i-1][1])
        assert any(r["coefficients"][3] > 0 for r in records)
        assert all(any(getattr(t, f"{c}_factors_by_matrix") for t in traces) for c in eng.clutches)
        # Real antithetic evaluations after the baseline and the parent. Only one head row differs per pair.
        assert len(screened) == 2 + 6 + 1
        changes = []
        for i, c in enumerate(eng.clutches):
            (n_pos, w_pos), (n_neg, w_neg) = screened[2+2*i:4+2*i]
            changes.append(abs(n_pos-n_neg))
            assert not torch.equal(w_pos, w_neg) and changes[-1] > 1e-7, (c, changes[-1])
            assert set(summary[f"mean_gear_{c}"]) == {"early", "mid", "late", "anchor", "attn_in", "mlp_in"}
            assert summary[f"min_gear_{c}"] < summary[f"max_gear_{c}"]
        assert summary["mean_gear"] == summary["mean_gear_snap"]
        assert_identical(eng.state["prev_situation"], live[-1][0])
    print("Independent head-row perturbations changed real screened weights and Judge NLL: "
          + ", ".join(f"{c}={v:.3g}" for c, v in zip(("exp", "cot", "snap"), changes, strict=True)))


def test_cot_judge():
    with engine() as eng:
        e, model = eng.evaluator, eng.soma.model
        e.lm_chunk = 5
        lengths = [4, 8, 11, 12, 24, 28]
        examples = []
        for i, n in enumerate(lengths):
            cut = 3+i
            examples.append(dict(ids=torch.randint(2, 94, (cut+n,)).tolist(), cut=cut))
        e.prepare_chunk(examples)
        expected = [1./(3*(n-4)) if n >= 12 and k >= 4 else 0. for n in lengths for k in range(n)]
        assert e.has_cot_judge
        assert_identical(e._j_cot_weight, torch.tensor(expected, dtype=torch.float64))
        assert_identical(e._j_weight, torch.tensor([1./(len(lengths)*n) for n in lengths for _ in range(n)],
                                                   dtype=torch.float64))
        full_scores, body_scores = [], []
        for ex, n in zip(examples, lengths, strict=True):
            batch = batch_for([ex], 0, eng.device, e.lm_chunk)
            hidden = hidden_forward(model, batch.ids, batch.valid)
            logits = head_logits(model, hidden[batch.response_row, batch.response_pos])
            targets = batch.ids[batch.response_row, batch.response_pos+1]
            nll = F.cross_entropy(logits.float(), targets, reduction="none").double()
            full_scores.append(nll.mean())
            if n >= 12:
                body_scores.append(nll[4:].mean())
        with (patch.object(ganglion, "hidden_forward", wraps=hidden_forward) as body,
              patch.object(ganglion, "head_logits", wraps=head_logits) as head):
            j, _ = e.eval_model(model)
            assert body.call_count == 1
            assert head.call_count == math.ceil(sum(lengths)/5) + math.ceil(len(e.anchor_local_row)/5)
        assert abs(j - torch.stack(full_scores).mean().item()) < 1e-6
        assert abs(e.last_cot_nll - torch.stack(body_scores).mean().item()) < 1e-6
        e.prepare_chunk(examples[:3])
        assert not e.has_cot_judge and e._j_cot_weight.count_nonzero() == 0
        e.eval_model(model)
        assert e.last_cot_nll == 0.
    print("Judge: equal example weights, exact four-token prefix exclusion and independent body-NLL oracle.")


def test_reward_and_rollback():
    stream = make_toy_stream()
    for row in stream["train"] + stream["holdout"]:
        row["example"]["cut"] = 5  # 13 response tokens, so every disjoint Judge draw has a CoT body.
    pairs = [(stream["train"][:4], stream["train"][4:8])]
    # (whole gain, body gain) relative to the common chunk-start model.
    cases = [
        ("cannibalizing", (.1, .01), (.3, -1.), .5, True, False, False),
        ("guard_zero", (.1, .01), (.3, -1.), 0., True, True, False),
        ("pareto", (.1, .01), (.2, .15), .5, True, True, False),
        ("transient", (-.4, -.2), (.1, -.45), .5, True, False, True),
        ("gate_off", (-.4, -.2), (.1, -.45), .5, False, True, False),
        ("kl_rescue", (0., 0.), (-.03, -.01), .5, True, True, False),
        ("idle", (0., 0.), (0., 0.), .5, True, False, False),
    ]
    for strict in (False, True):
        for case, parent_gains, candidate_gains, guard, anti, accepted, transient in cases:
            with engine(stream, strict_rerollout=strict, cot_guard_weight=guard,
                        anti_cowardice_gate=anti, kl_max=.03, gear_reg=.1) as eng:
                soma, es = eng.soma, eng.es
                w = soma.weights
                waves = sparse_waves(w)
                start = w.matrices[0].master[0, 0].item()
                es.m.fill_(.001)
                es.v.fill_(.003)
                es.t = 7
                old_es = es.state_dict()
                parent = {}
                real_step, real_rollout = es.step, eng._execute_rollout
                target = (.6, 1.5, .2) if case != "pareto" else (1.35, .6, 1.4)

                def propose_theta(*args):
                    real_step(*args)
                    es.theta.copy_(old_es["theta"])
                    maxima = (1.5, 1.65, 1.65)
                    es.theta[-3:] = torch.tensor([math.log(g/(mx-g)) - math.log(1./(mx-1.))
                                                  for g, mx in zip(target, maxima, strict=True)])

                def fixed_step(*_):
                    soma.step_situation_hook(w.gear.new_tensor([1., 0., 0., 0., 0., 0.]))
                    if case != "idle":
                        w.install(waves, torch.tensor([1., 0., 0., 1.]))
                    soma.step += 1
                    return dict(coefficients=[1., 0., 0., 1.], trial_means=[[[0., 0.], [0., 0.]]] * 4,
                                kl=[0.], snr=0., vec_align=0., eta_opt=1.)

                def see_parent(*args, **kwargs):
                    result = real_rollout(*args, **kwargs)
                    if kwargs.get("bank_obs") is not None:
                        parent["state"] = {k: v.clone() for k, v in result[-1].items()}
                        parent["masters"] = [m.master.clone() for m in w.matrices]
                    return result

                def judge_host():
                    delta = (w.matrices[0].parameter[0, 0].item() - start) / w.matrices[0].scale.item()
                    gain, cot = candidate_gains
                    if abs(delta) < 1e-5:
                        gain, cot = (0., 0.)
                    elif abs(delta-1.) < 1e-5:
                        gain, cot = parent_gains
                    eng.evaluator.last_cot_nll = 3. - cot
                    kl = .2 if case == "kl_rescue" and abs(delta-target[0]) > 1e-4 else 0.
                    return 5.-gain, kl

                with (patch.object(es, "step", side_effect=propose_theta), patch.object(soma, "update", side_effect=fixed_step),
                      patch.object(eng, "_execute_rollout", side_effect=see_parent),
                      patch.object(eng, "_eval_model", side_effect=judge_host)):
                    _, summary = eng.run_chunk(pairs)
                assert (summary["accepted_new"], summary["transient_damped"]) == (accepted, transient), (case, summary)
                chosen = candidate_gains if accepted or transient else parent_gains
                assert math.isclose(summary["cot_gain_committed"], chosen[1], abs_tol=1e-6)
                if case != "idle":
                    exp, cot, snap = target
                    def deadzone(g, high, low, penalty):
                        return max(0., g-high)**2 + penalty*max(0., low-g)**2
                    reg = (deadzone(exp, 1.15, .80, .35) + deadzone(cot, 1.20, .80, .35)
                           + deadzone(snap, 1.20, .30, .15)) / 3
                    expected = candidate_gains[0] - guard*max(0., -candidate_gains[1]) - eng.gear_reg*reg
                    assert math.isclose(summary["reward_new"], expected, abs_tol=1e-6), (case, summary["reward_new"])
                if accepted:
                    assert not torch.equal(es.theta, old_es["theta"]) and es.t == old_es["t"] + 1
                else:
                    assert_identical(es.state_dict(), old_es)
                    assert_identical(nn.utils.parameters_to_vector(eng.net.parameters()), old_es["theta"])
                if transient:
                    for key in ("gear_exp", "gear_cot", "gear_snap", "skip_mix", "h"):
                        assert_identical(eng.state[key], parent["state"][key], key)
                    expected_pain = min(4.0, max(0.0, summary["post_commit_kl"] / max(eng.kl_target, 1e-4)))
                    assert math.isclose(eng.state["prev_signal"][4].item(), expected_pain, abs_tol=1e-6)
                    assert_identical((w.gear, w.gear_cot, w.gear_snap), tuple(eng.state["gear_"+c] for c in eng.clutches))
                    assert start < w.matrices[0].master[0, 0] < parent["masters"][0][0, 0]
                elif not accepted:
                    assert_identical([m.master for m in w.matrices], parent["masters"])
    print("Reward: guard, both sides of each deadzone, permanent acceptance, KL rescue and exact transient rollback.")


def test_reflex():
    with engine() as eng:
        s, w = eng.soma, eng.soma.weights
        open_feedback(w)
        condition_on_balance(eng.net)
        reflex = TestTimeReflex(s, eng.net)
        assert isinstance(TestTimeReflex(s).ganglion, TriClutchGanglion)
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
        with patch.object(ganglion, "compute_batch_situation", wraps=compute_batch_situation) as sit:
            result = reflex.solve(ex, score, generate_fn=native_logits, budget=2, alpha=.015)
            assert sit.call_count == 1 and sit.call_args.args[0].size == 1
        assert not torch.equal(seen[1], base_logits) and torch.equal(result["output"], seen[-1])
        assert result["best_scales"].shape == (len(w.matrices), 2)
        channel_logits = []
        for i in (0, 1):
            scales = torch.zeros_like(result["best_scales"])
            scales[:, i] = .02
            with reflex.modulated_context(result["base_factors"], scales) as model:
                channel_logits.append(native_logits(model))
        assert all(not torch.equal(logits, base_logits) for logits in channel_logits)
        assert not torch.equal(*channel_logits)
        try:
            with reflex.modulated_context(result["base_factors"], result["best_scales"]):
                raise RuntimeError("stop generation")
        except RuntimeError as exc:
            assert str(exc) == "stop generation"
        assert [len(m._forward_hooks) for m in s.model.modules()] == before_hooks
        assert_identical(native_logits(s.model), base_logits)
        assert_identical(s.model.state_dict(), native)
        assert_identical([m.master for m in w.matrices], masters)
    print("Reflex: both live descent channels change logits independently, with zero permanent host or master drift.")


def test_stream_and_runner():
    preset = "v29_decisions_elite5k"
    expected = "eebe1435976ae376b596fd1ea35f7e6dab178902caade32089107866c246cb5b"
    assert runner.CANONICAL_1B_V29_DECISIONS_ELITE5K_FIRST1000_PAIR_SHA256 == expected
    manifest = runner.DECISIONS_ELITE5K_MANIFEST
    spec = json.loads(manifest.read_text())
    with gzip.open(manifest.with_name(spec["whitelist_file"]), "rt") as f:
        wl = json.load(f)
    banks = {src["name"] for src in spec["sources"]}
    assert len(banks) == 29 and banks == wl["banks"].keys()
    assert sum(map(len, wl["banks"].values())) == wl["total_kept"] == 102878
    assert spec["holdout_per_source"] == 12 and manifest.with_name(spec["pin_holdout_from"]).is_file()
    argv = ["--omni-dir", ".", "--save-dir", "."]
    for arch, guard, floor in (("v2", 0., 0.), ("v31", 0., .35), ("v32", .50, .35)):
        args, cfg = runner.parse_args(argv + ["--coev-arch", arch, "--stream-preset", preset])
        assert (args.cot_guard_weight, args.wave3_majority_floor, args.stream_preset) == (guard, floor, preset)
        assert cfg.get("wave3_majority_floor", 0.) == floor
    args, _ = runner.parse_args(argv + ["--coev-arch", "v32", "--cot-guard-weight", "0"])
    assert args.cot_guard_weight == 0.

    script = REPO_ROOT / "scripts" / "run_colab_coev.sh"
    subprocess.run(["bash", "-n", str(script)], check=True)
    formatter = script.read_text().split("format_coev_progress() {", 1)[1].split("python3 -u -c '", 1)[1].split("\n' ", 1)[0]
    groups = {"anchor": .7, "attn_in": .8, "mlp_in": .9}
    event = dict(event="chunk", chunk=1, step=2, seconds_per_step=1., judge_gain_committed=.01,
                 post_commit_kl=.001, accepted_new=False, mean_gear_exp=groups, mean_gear_cot=groups,
                 mean_gear_snap=groups, transient_damped=True)
    printed = subprocess.run([sys.executable, "-c", formatter, "8", "4", "40"], input=json.dumps(event),
                             text=True, check=True, capture_output=True).stdout
    assert "g_exp(0.70,0.80,0.90) g_cot(0.70,0.80,0.90) g_snap(0.70,0.80,0.90) damp=1" in printed

    # The checked-in fixtures are sufficient for the contract above. When installed, verify the actual OMNI schedule.
    omni_env, base_env = os.environ.get("MEJA_OMNI_DIR", ""), os.environ.get("MEJA_MODEL_DIR", "")
    if omni_env and base_env and Path(omni_env).is_dir() and Path(base_env).is_dir():
        omni, base = Path(omni_env), Path(base_env)
        with tempfile.TemporaryDirectory() as path:
            runner.main(["--offline", "--preflight-only", "--device", "cpu", "--coev-arch", "v32",
                         "--omni-dir", str(omni), "--model", str(base), "--save-dir", path,
                         "--stream-preset", preset, "--horizon-steps", "5000"])
            audit = json.loads((Path(path) / "STREAM_AUDIT.json").read_text())
            assert audit["stream_preset"] == preset and audit["first1000_pair_schedule_sha256"] == expected
            assert sum(bank["train"] for bank in audit["banks"].values()) == 101806
            assert sum(bank["holdout"] for bank in audit["banks"].values()) == 348
    print("Stream and runner: curated whitelist, architecture defaults/override and three-clutch progress formatter.")


def expect_value_error(action, label):
    try:
        action()
    except ValueError as exc:
        assert label.lower() in str(exc).lower(), (label, str(exc))
    else:
        raise AssertionError(f"Expected {label} rejection")


def test_resume_and_schema():
    data = patterned_stream()
    with tempfile.TemporaryDirectory(dir=REPO_ROOT) as tmp:
        root = Path(tmp)
        base = root / "base"
        config = make_toy_llama(55).config
        config.num_hidden_layers = 3
        from transformers import LlamaForCausalLM
        LlamaForCausalLM(config).to(torch.bfloat16).save_pretrained(base)
        with patch.object(runner, "save_coev_checkpoint", wraps=runner.save_coev_checkpoint) as saves:
            full = run_toy_checkpoint(base, root / "full", data, 6, arch="v32")
            full_native = {k: v.clone() for k, v in saves.call_args.args[1].model.state_dict().items()}
        split = root / "v32"
        part = run_toy_checkpoint(base, split, data, 4, arch="v32")
        assert part["coev_schema"] == runner.COEV_V32_CHECKPOINT_SCHEMA == 32
        assert part["coev"]["ratcheted_steps"] == [2] and part["coev"]["evaluator_base_logp"] is not None
        with patch.object(runner, "save_coev_checkpoint", wraps=runner.save_coev_checkpoint) as saves:
            resumed = run_toy_checkpoint(base, split, data, 6, arch="v32")
            assert_identical(full_native, saves.call_args.args[1].model.state_dict(), "BF16 host")
        assert_identical(full, resumed, "schema 32 checkpoint")
        assert resumed["coev"]["ratcheted_steps"] == [2, 4]
        assert resumed["coev"]["state"]["prev_situation"].shape == (6,)
        assert list((split / "fp32").glob("matrix-*.f32"))
        assert full_native["model.layers.0.self_attn.q_proj.weight"].dtype == torch.bfloat16
        assert full["soma"]["model"]["model.layers.0.self_attn.q_proj.weight"].dtype == torch.float32
        contract = json.loads((split / "RUN_CONTRACT.json").read_text())
        assert contract == resumed["signature"] and contract["coev_settings"]["cot_guard_weight"] == .50
        assert contract["coev_settings"]["wave3_majority_floor"] == .35
        for path in [Path(runner.__file__), *SOMA_SRC.glob("*.py")]:
            assert contract["code"][path.name] == runner.digest(path)
        for host, control in (("unified_gear", "gear_exp"), ("unified_gear_cot", "gear_cot"),
                              ("unified_gear_snap", "gear_snap")):
            assert_identical(resumed["soma"][host], resumed["coev"]["state"][control])
        events = [json.loads(line) for line in (split/"metrics.jsonl").read_text().splitlines()]
        assert any(r["event"] == "resume" and r["step"] == 4 and r["master_storage"] == "mmap" for r in events)
        schemas = {"v2": 20, "v31": 31, "v32": 32}
        for arch in ("v2", "v31"):
            payload = run_toy_checkpoint(base, root/arch, data, 2, arch=arch)
            assert payload["coev_schema"] == schemas[arch] and "cot_guard_weight" not in payload["signature"]["coev_settings"]
        for source in schemas:
            for target in schemas:
                if source != target:
                    ckpt = root / source / "checkpoint_latest.pt"
                    expect_value_error(lambda: runner.restore_coev_checkpoint(
                        ckpt, None, SimpleNamespace(coev_arch=target), contract, 6, allow_migration=True,
                        allow_stream_upgrade=True), "schema")

    with engine() as eng:
        original = runner.coev_digest(eng.soma, eng)
        for c in ("exp", "cot", "snap"):
            gear = eng.state[f"gear_{c}"]
            gear[0] = .5
            assert runner.coev_digest(eng.soma, eng) != original
            gear[0] = 1.
        soma = eng.soma
        meta = ganglion.snapshot_soma_meta(soma)
        soma.weights.gear_cot.fill_(.5)
        soma.weights.gear_snap.fill_(1.5)
        ganglion.restore_soma_meta(soma, meta)
        assert_identical((soma.weights.gear_cot, soma.weights.gear_snap), (eng.state["gear_cot"], eng.state["gear_snap"]))
        for save, restore in ((lambda: soma.state({}), lambda d: soma.restore(d, {})),
                              (lambda: ganglion.snapshot_soma_meta(soma), lambda d: ganglion.restore_soma_meta(soma, d))):
            for key in ("unified_gear_cot", "unified_gear_snap"):
                bad = save()
                del bad[key]
                expect_value_error(lambda: restore(bad), "clutch")
        state = eng.state_dict()
        del state["state"]["gear_snap"]
        expect_value_error(lambda: eng.load_state_dict(state), "clutch")
    print("Resume: BF16 natives, FP32 mmap masters, ES/RNG, recurrent state and two ratchets match byte for byte; six cross-schema rejections.")


def main():
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "" and os.environ.get("OMP_NUM_THREADS") == "1"
    torch.set_num_threads(1)
    checks = (test_live_controller, test_shared_pullbacks, test_wave_decomposition, test_factor_bank,
              test_es_reachability, test_cot_judge, test_reward_and_rollback, test_reflex,
              test_stream_and_runner, test_resume_and_schema)
    with (torch.inference_mode(),
          patch.object(torch.autograd, "backward", side_effect=AssertionError("Unexpected backward")),
          patch.object(torch.autograd, "grad", side_effect=AssertionError("Unexpected gradient"))):
        for check in checks:
            check()
    print(f"ALL {len(checks)} MEJA V3.2 CPU GATES PASSED 100%!")


if __name__ == "__main__":
    main()
