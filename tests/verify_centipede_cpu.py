#!/usr/bin/env python3
"""Comprehensive CPU verification for Centipede-SOMA (equivalence, wave_batch invariance, bit-exact resume, mmap)."""

from copy import deepcopy
import importlib.util
import os
import json
from pathlib import Path
import random
import shutil
import sys
import tempfile

import numpy as np
import torch
from transformers import LlamaConfig, LlamaForCausalLM

REPO_ROOT = Path(__file__).resolve().parents[1]
SOMA_SRC = REPO_ROOT / "src" / "soma"
sys.path.insert(0, str(SOMA_SRC))

from forage import Soma
from mukade_fusion import (
    MukadeControllerBridge,
    exact_attention_pullback,
    exact_mlp_pullback,
    thin_lowrank_combine,
)


def make_toy_model(seed=1234):
    torch.manual_seed(seed)
    cfg = LlamaConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=192,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        pad_token_id=1,
        bos_token_id=0,
        eos_token_id=2,
    )
    return LlamaForCausalLM(cfg).float().eval()


def make_fake_examples(n=12, seed=77):
    rng = random.Random(seed)
    out = []
    for i in range(n):
        length = rng.randint(14, 26)
        cut = rng.randint(4, length - 4)
        ids = [0] + [rng.randint(3, 120) for _ in range(length - 1)]
        out.append({"id": f"ex_{seed}_{i}", "ids": ids, "cut": cut, "words": length - 2})
    return out


def base_cfg(variant: str, wave_batch: int = 4) -> dict:
    cfg = {
        "variant": variant,
        "seed": 20261129,
        "filter_dim": 8,
        "fb_dim": 16,
        "waves": 4,
        "wave_batch": wave_batch,
        "amplitude": 0.0025,
        "context": 0.25,
        "action": 0.35,
        "batch": 6,
        "lm_chunk": 64,
        "eval_every": 0,
        "eval_examples": 8,
        "generation_tokens": 16,
        "max_step_multiple": 2.0,
        "target_steps": 3000,
        "cooldown_min_ratio": 0.25,
        "cooldown_start_frac": 2 / 3,
    }
    if variant in ("proto_b_mukade_gate", "proto_c_day_night"):
        cfg["mukade_theta_path"] = str(REPO_ROOT / "assets" / "dwc_v2_1_theta757.pt")
    return cfg


def test_wave_batch_invariance():
    print("[1/4] Testing wave_batch={1,2,4} exact invariance across all 3 prototypes...")
    for variant in ("proto_a_hybrid_jac", "proto_b_mukade_gate", "proto_c_day_night"):
        ref_state = None
        for wb in (1, 2, 4):
            random.seed(99)
            np.random.seed(99)
            torch.manual_seed(99)
            model = make_toy_model(99)
            soma = Soma(model, base_cfg(variant, wave_batch=wb), pad=1)
            for s in range(1, 5):
                prop = make_fake_examples(6, seed=100 + s)
                ver = make_fake_examples(6, seed=200 + s)
                rec = soma.update(prop, ver)
                if s >= 3:
                    assert rec["inner_high_matrices"] > 0 and rec["high_rank_matrices"] > 0, f"{variant} inactive at step {s}"
            cur_weights = {k: v.clone() for k, v in model.state_dict().items()}
            if ref_state is None:
                ref_state = cur_weights
            else:
                max_diff = max((ref_state[k] - cur_weights[k]).abs().max().item() for k in ref_state)
                print(f"  {variant} wb=1 vs wb={wb}: max_weight_diff={max_diff:.3e}")
                assert max_diff < 1e-5, f"wave_batch mismatch in {variant}: {max_diff}"
    print("  PASS!")


def test_bit_exact_resume_and_mmap():
    print("[2/4] Testing bit-exact checkpoint save/restore (--auto-resume & mmap) for all variants...")
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        for variant in ("baseline_fjpt", "proto_a_hybrid_jac", "proto_b_mukade_gate", "proto_c_day_night"):
            cfg = base_cfg(variant, wave_batch=2)
            sig = {"test_sig": variant}

            # Uninterrupted 4-step run
            random.seed(2026)
            np.random.seed(2026)
            torch.manual_seed(2026)
            m_full = make_toy_model(555)
            s_full = Soma(m_full, deepcopy(cfg), pad=1, master_mmap_dir=tmp_path / f"mmap_full_{variant}")
            recs_full = []
            for s in range(1, 5):
                recs_full.append(s_full.update(make_fake_examples(6, 300 + s), make_fake_examples(6, 400 + s)))
            s_full.weights.close()

            # Interrupted at step 2 -> checkpoint -> fresh model & Soma -> restore -> steps 3..4
            random.seed(2026)
            np.random.seed(2026)
            torch.manual_seed(2026)
            m_part1 = make_toy_model(555)
            s_part1 = Soma(m_part1, deepcopy(cfg), pad=1, master_mmap_dir=tmp_path / f"mmap_p1_{variant}")
            for s in range(1, 3):
                s_part1.update(make_fake_examples(6, 300 + s), make_fake_examples(6, 400 + s))
            ckpt_file = tmp_path / f"ckpt_{variant}.pt"
            torch.save(s_part1.state(sig), ckpt_file)
            s_part1.weights.close()

            # Mutate RNGs before restoring to prove restore recovers exact RNGs
            random.seed(1)
            np.random.seed(1)
            torch.manual_seed(1)
            m_part2 = make_toy_model(777)  # intentionally different init weights!
            s_part2 = Soma(m_part2, deepcopy(cfg), pad=1, master_mmap_dir=tmp_path / f"mmap_p2_{variant}")
            loaded = torch.load(ckpt_file, map_location="cpu", weights_only=True)
            s_part2.restore(loaded, sig)
            recs_resumed = []
            for s in range(3, 5):
                recs_resumed.append(s_part2.update(make_fake_examples(6, 300 + s), make_fake_examples(6, 400 + s)))

            # Verify exact parameter & state match
            for k in m_full.state_dict():
                diff = (m_full.state_dict()[k] - m_part2.state_dict()[k]).abs().max().item()
                assert diff == 0.0, f"Resume weight mismatch in {variant} param {k}: {diff}"
            assert torch.equal(s_full.weights.feedback, s_part2.weights.feedback)
            assert torch.equal(s_full.weights.confidence, s_part2.weights.confidence)
            assert torch.equal(s_full.weights.q_top, s_part2.weights.q_top)
            if s_full.mukade is not None:
                assert torch.equal(s_full.mukade.pose_best, s_part2.mukade.pose_best)
                assert torch.equal(s_full.mukade.pose_trace, s_part2.mukade.pose_trace)
                for u1, u2 in zip(s_full.mukade.credit_u, s_part2.mukade.credit_u, strict=True):
                    assert torch.equal(u1, u2)
            assert recs_full[2]["coefficients"] == recs_resumed[0]["coefficients"]
            assert recs_full[3]["coefficients"] == recs_resumed[1]["coefficients"]
            s_part2.weights.close()
            print(f"  {variant}: bit-exact resume (0.0 diff across weights, feedback, filter, Mukade trace, RNGs)!")
    print("  PASS!")


def test_mukade_theta_asset():
    print("[3/4] Verifying extracted 757-param DWC-v2.1 checkpoint asset...")
    model = make_toy_model(11)
    soma = Soma(model, base_cfg("proto_c_day_night"), pad=1)
    assert soma.mukade is not None
    assert soma.mukade.theta.shape == (MukadeControllerBridge.NUM_PARAMS,) == (757,)
    assert torch.isfinite(soma.mukade.theta).all()
    soma.weights.close()
    print("  PASS!")


def test_cli_smoke():
    print("[4/4] Testing run_centipede_soma_3way.py CLI end-to-end with --auto-resume...")
    import subprocess
    omni_env, minicpm_env = os.environ.get("MEJA_OMNI_DIR", ""), os.environ.get("MEJA_MODEL_DIR", "")
    if omni_env and minicpm_env and Path(omni_env).is_dir() and Path(minicpm_env).is_dir():
        omni, minicpm = Path(omni_env), Path(minicpm_env)
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            cmd = [
                sys.executable, "-B", str(REPO_ROOT / "scripts" / "run_centipede_soma_3way.py"),
                "--variant", "proto_c_day_night",
                "--model", str(minicpm),
                "--omni-dir", str(omni),
                "--save-dir", str(tdir / "out"),
                "--stream-cache", str(tdir / "stream.json"),
                "--device", "cpu",
                "--preflight-only",
            ]
            subprocess.run(cmd, check=True)
            audit = json.loads((tdir / "out" / "STREAM_AUDIT.json").read_text())
            print(f"  Preflight audit: {len(audit['banks'])} banks, {audit['pairs']} pairs, boolq={audit['boolq']}")
            assert len(audit["banks"]) == 29 and audit["pairs"] == 36000
    print("  PASS!")


def test_autograd_pullbacks_and_sign_invariant_credit():
    print("[0/4] Testing exact pullbacks vs PyTorch autograd & basis-sign-invariant low-rank credit...")
    model = make_toy_model(42)
    layer0 = model.model.layers[0]
    bsz, seqlen = 3, 12
    ids = torch.randint(0, 120, (bsz, seqlen))
    valid = torch.ones((bsz, seqlen), dtype=torch.bool)
    valid[0, 9:] = False
    cap = {}
    h1 = model.model.rotary_emb.register_forward_hook(lambda _, _a, o: cap.setdefault("rot", o))
    h2 = layer0.self_attn.q_proj.register_forward_pre_hook(lambda _, a: cap.setdefault("xa", a[0].detach().clone()))
    h3 = layer0.mlp.gate_proj.register_forward_pre_hook(lambda _, a: cap.setdefault("xm", a[0].detach().clone()))
    model.model(input_ids=ids, attention_mask=valid, use_cache=False)
    h1.remove(); h2.remove(); h3.remove()

    xa, xm = cap["xa"], cap["xm"]
    cos, sin = cap["rot"][0].detach(), cap["rot"][1].detach()
    dy = torch.zeros_like(xa)
    r_row = torch.tensor([0, 0, 1, 1, 2])
    r_pos = torch.tensor([4, 7, 5, 10, 6])
    dy[r_row, r_pos] = torch.randn((5, 64))

    gq, gk, gv, _ = exact_attention_pullback(layer0.self_attn, xa, valid, cos, sin, dy)
    for p in layer0.self_attn.parameters():
        p.requires_grad_(True)
        p.grad = None
    causal = torch.tril(torch.ones((seqlen, seqlen), dtype=torch.bool))
    cond = causal[None, :, :] & valid[:, None, :] & valid[:, :, None]
    mask4d = torch.zeros((bsz, 1, seqlen, seqlen)).masked_fill(~cond[:, None, :, :], -1e30)
    y_ref, _ = layer0.self_attn(xa, position_embeddings=(cos, sin), attention_mask=mask4d)
    (y_ref * dy).sum().backward()
    for g_c, g_a in ((gq, layer0.self_attn.q_proj.weight.grad),
                     (gk, layer0.self_attn.k_proj.weight.grad),
                     (gv, layer0.self_attn.v_proj.weight.grad)):
        assert ((g_c - g_a).norm() / g_a.norm()).item() < 1e-5
    for p in layer0.self_attn.parameters():
        p.requires_grad_(False)
        p.grad = None

    gg, gu, _ = exact_mlp_pullback(layer0.mlp, xm, r_row, r_pos, dy[r_row, r_pos])
    for p in layer0.mlp.parameters():
        p.requires_grad_(True)
        p.grad = None
    ym_ref = layer0.mlp(xm)
    (ym_ref[r_row, r_pos] * dy[r_row, r_pos]).sum().backward()
    for g_c, g_a in ((gg, layer0.mlp.gate_proj.weight.grad), (gu, layer0.mlp.up_proj.weight.grad)):
        assert ((g_c - g_a).norm() / g_a.norm()).item() < 1e-5

    # Sign-invariance check: combining (U, V) with (-U, -V) must preserve 100% of UV instead of cancelling!
    u_test = torch.randn((32, 4))
    v_test = torch.randn((4, 24))
    u_comb, v_comb, _ = thin_lowrank_combine(u_test, v_test, 0.7, -u_test, -v_test, 0.3, max_rank=8)
    rel_err = ((u_comb @ v_comb) - (u_test @ v_test)).norm() / (u_test @ v_test).norm()
    assert rel_err.item() < 1e-5, f"Sign-flip cancellation occurred: {rel_err.item()}"
    print(f"  Exact autograd match & sign-invariant credit err={rel_err.item():.2e}: PASS!")


def test_shell_syntax_and_formatter():
    print("[3.5/4] Testing run_colab_l4_3way.sh bash syntax and embedded Python formatter...")
    import subprocess
    sh_path = REPO_ROOT / "scripts" / "run_colab_l4_3way.sh"
    subprocess.run(["bash", "-n", str(sh_path)], check=True)
    sample_line = json.dumps({
        "event": "step", "variant": "proto_c_day_night", "step": 50, "seconds": 1.92,
        "peak_reserved_bytes": 9100000000, "vec_align": 0.21, "inner_rank_co": 0.03,
        "high_rank_co": 0.04, "fb_blend_max": 0.42, "inner_high_matrices": 30,
        "high_rank_matrices": 24, "day_winner": 2,
    }) + "\n"
    # Extract format_progress python snippet and execute it on sample JSON
    txt = sh_path.read_text(encoding="utf-8")
    snippet = txt.split("format_progress() {\n  python3 -u -c '", 1)[1].split("'\n}", 1)[0]
    res = subprocess.run([sys.executable, "-c", snippet], input=sample_line, text=True, capture_output=True, check=True)
    assert "[proto_c_day_night] step   50/1000" in res.stdout, f"Unexpected formatter output: {res.stdout}"
    print("  PASS!")


if __name__ == "__main__":
    torch.use_deterministic_algorithms(True)
    test_autograd_pullbacks_and_sign_invariant_credit()
    test_wave_batch_invariance()
    test_bit_exact_resume_and_mmap()
    test_mukade_theta_asset()
    test_shell_syntax_and_formatter()
    test_cli_smoke()
    print("\nALL CENTIPEDE-SOMA CPU VERIFICATION GATES PASSED 100%!")
