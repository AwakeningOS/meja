"""GPU ownership, local Hugging Face hosts, and held-out benchmarks."""
from contextlib import contextmanager
from decimal import Decimal
import fcntl, json, math, os, random, re, subprocess
import hashlib
from pathlib import Path
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizerFast
from metabolism import head_logits, hidden_forward, padded

VRAM_CAP = 22_000_000_000
K2_REPO = "IFM/K2-Horizon-3.7B"
K2_REVISION = "pretrain_1100000"
K2_COMMIT = "e81574d7b4933d4801b10e479e14ee784b3be333"
K2_CODE = {
    "configuration_k2_horizon.py": "5c2f993c1053d9462ebea6dea416c897fddfbb4a5edd904e486936b20d4badc5",
    "modeling_k2_horizon.py": "fb09e010956bd51cfa7d4055b4381cff34c9e06164066b49e3546f38b2e6242f",
}
NUMBER = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?")
def atomic(path, writer):
    if path.exists():
        raise FileExistsError(path)
    temporary = path.with_name(path.name + ".part")
    with temporary.open("xb") as stream:
        writer(stream)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.rename(path)


def tokenizer_at(path):
    return AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)


def final_tokenizer(path):
    raw = json.loads((path / "config.json").read_text(encoding="utf-8"))
    if raw["model_type"] == "k2_horizon":
        tokenizer = PreTrainedTokenizerFast.from_pretrained(path, local_files_only=True)
        if (tokenizer.bos_token_id, tokenizer.eos_token_id, len(tokenizer)) != (0, 1, 250624):
            raise ValueError("K2 tokenizer identity differs from pinned Base")
    else:
        tokenizer = tokenizer_at(path)
    tokenizer.model_input_names = ["input_ids", "attention_mask"]
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token or tokenizer.unk_token
    if tokenizer.pad_token_id is None:
        raise ValueError("The model tokenizer needs a pad, EOS, or UNK token")
    return tokenizer


def choices_at(model, rows, labels, pad, device):
    ids, mask, ends = padded(rows, pad, device)
    hidden = hidden_forward(model, ids, mask)
    last = hidden[torch.arange(len(rows), device=device), ends]
    return head_logits(model, last).float().gather(1, torch.tensor(labels, device=device))


def sequence_nll(model, rows, pad, device, chunk):
    ids, mask, _ = padded(rows, pad, device)
    hidden = hidden_forward(model, ids, mask)
    indices = mask[:, 1:].nonzero()
    row, pos = indices.T
    labels = ids[row, pos + 1]
    result = torch.zeros(len(rows), device=device)
    for start in range(0, len(labels), chunk):
        stop = start + chunk
        logits = head_logits(model, hidden[row[start:stop], pos[start:stop]])
        values = F.cross_entropy(logits.float(), labels[start:stop], reduction="none")
        result.scatter_add_(0, row[start:stop], values)
    return result.tolist(), [len(r) - 1 for r in rows]


def evaluate(model, data, cfg, device, tokenizer):
    count = cfg["eval_examples"]
    pad = data["meta"]["pad"]
    sampled = {k: random.Random(f"{cfg['seed']}:{k}:eval").sample(v, min(count, len(v)))
               for k, v in data["eval"].items() if k != "blimp"}
    # The prepared balanced BLiMP panel has eight pairs in each of 67 paradigms.
    result = {}
    cs = sampled["cs"]
    correct = []
    for i in range(0, len(cs), 8):
        slab = cs[i:i + 8]
        logits = choices_at(model, [e["rows"][1] for e in slab], [e["choices"][0] for e in slab], pad, device)
        correct.extend(x == e["gold"] for x, e in zip(logits.argmax(-1).tolist(), slab, strict=True))
    result["commonsenseqa"] = [sum(correct), len(correct)]
    correct = []
    gsm_all = sampled["gsm"]
    for i in range(0, len(gsm_all), 8):
        slab = gsm_all[i:i + 8]
        rows = [e["rows"][0][:e["prefix"]] for e in slab]
        length = max(map(len, rows))
        ids = torch.tensor([[pad] * (length - len(r)) + r for r in rows], device=device)
        mask = torch.arange(length, device=device)[None] >= torch.tensor(
            [length - len(r) for r in rows], device=device
        )[:, None]
        output = model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=cfg["generation_tokens"],
                                do_sample=False, use_cache=True, pad_token_id=pad)
        completions = tokenizer.batch_decode(output[:, length:], skip_special_tokens=True)
        for text, e in zip(completions, slab, strict=True):
            if "####" in text:
                matches = NUMBER.findall(text.rsplit("####", 1)[1])
                number = matches[0] if matches else None
            else:
                matches = NUMBER.findall(text)
                number = matches[-1] if matches else None
            correct.append(number is not None and Decimal(number.replace(",", "")) == Decimal(e["value"]))
    result["gsm8k"] = [sum(correct), len(correct)]
    wiki = sampled["wiki"]
    loss = tokens = 0
    for i in range(0, len(wiki), 8):
        nll, n = sequence_nll(model, [e["ids"] for e in wiki[i:i + 8]], pad, device, cfg["lm_chunk"])
        loss += sum(nll)
        tokens += sum(n)
    result["wikitext"] = {"ppl": math.exp(loss / tokens), "scored_tokens": tokens, "lines": len(wiki)}
    correct = 0
    pairs = data["eval"]["blimp"]
    for i in range(0, len(pairs), 16):
        rows = [r for pair in pairs[i:i + 16] for r in pair]
        nll, _ = sequence_nll(model, rows, pad, device, cfg["lm_chunk"])
        correct += sum(good < bad for good, bad in zip(nll[::2], nll[1::2], strict=True))
    result["blimp"] = [correct, len(pairs)]
    return result


def gpu_users():
    process = subprocess.run(
        ["nvidia-smi", "--id=0", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
        check=True, text=True, capture_output=True
    )
    return [int(pid) for pid in process.stdout.split() if pid.isdecimal()]


@contextmanager
def device_context(requested, *, allow_any_cuda=None, vram_cap_bytes=None, cpu_threads=12, deterministic=None):
    if requested == "cpu":
        torch.set_num_threads(min(cpu_threads, os.cpu_count() or 1))
        yield torch.device("cpu")
        return
    if os.environ.get("CUDA_VISIBLE_DEVICES") == "":
        raise RuntimeError("CUDA is hidden by CUDA_VISIBLE_DEVICES")
    if allow_any_cuda is None:
        allow_any_cuda = os.environ.get("SOMA_ALLOW_ANY_CUDA") == "1"
    if deterministic is None:
        deterministic = (not allow_any_cuda) or (os.environ.get("SOMA_DETERMINISTIC") == "1")
    if not allow_any_cuda and os.environ.get("CUDA_VISIBLE_DEVICES", "0") != "0":
        raise RuntimeError("The RTX 3090 profile requires physical GPU 0")
    with (Path("/tmp") / "soma-3090-device0.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not allow_any_cuda:
            pids = gpu_users()
            if pids:
                raise SystemExit(f"GPU 0 already has compute processes: {pids}")
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
        if deterministic:
            os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
            torch.use_deterministic_algorithms(True)
        else:
            torch.use_deterministic_algorithms(False)
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        if not torch.cuda.is_available():
            raise RuntimeError("A CUDA device is required")
        if not allow_any_cuda and "3090" not in torch.cuda.get_device_name(0):
            raise RuntimeError("RTX 3090 required by this profile")
        if not allow_any_cuda and vram_cap_bytes is None:
            vram_cap_bytes = VRAM_CAP
        if vram_cap_bytes is not None:
            total = torch.cuda.get_device_properties(0).total_memory
            torch.cuda.set_per_process_memory_fraction(min(1, vram_cap_bytes / total), 0)
        yield torch.device("cuda:0")


def load_model(base, device):
    model = AutoModelForCausalLM.from_pretrained(
        base, dtype=torch.bfloat16, local_files_only=True, trust_remote_code=False
    )
    return model.eval().requires_grad_(False).to(device)


def k2_config(base, raw):
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    # The pinned Hub JSON spells this float field as an integer.
    scaling = raw.get("router_scaling_factor")
    if type(scaling) is int:
        raw = {**raw, "router_scaling_factor": float(scaling)}
    expected = {
        "AutoConfig": "configuration_k2_horizon.K2HorizonConfig",
        "AutoModelForCausalLM": "modeling_k2_horizon.K2HorizonForCausalLM",
    }
    if any(raw.get("auto_map", {}).get(key) != value for key, value in expected.items()):
        raise ValueError("K2 Base requires its audited local Transformers custom code")
    for name, expected_sha in K2_CODE.items():
        code = (base / name).read_bytes().rstrip(b"\r\n")
        if hashlib.sha256(code).hexdigest() != expected_sha:
            raise ValueError(f"Pinned K2 custom code differs in {name}")
    cls = get_class_from_dynamic_module(expected["AutoConfig"], str(base), local_files_only=True)
    config = cls.from_dict(raw)
    config._name_or_path = str(base)
    return config


def load_final_model(base, device):
    raw = json.loads((base / "config.json").read_text(encoding="utf-8"))
    is_k2 = raw["model_type"] == "k2_horizon"
    kwargs = {"config": k2_config(base, raw)} if is_k2 else {}
    model, report = AutoModelForCausalLM.from_pretrained(
        base, dtype=torch.bfloat16, device_map={"": str(device)}, use_safetensors=True,
        local_files_only=True, trust_remote_code=is_k2, attn_implementation="sdpa",
        output_loading_info=True, **kwargs,
    )
    if report["missing_keys"] or report["mismatched_keys"] or report.get("error_msgs"):
        raise ValueError(f"Base weights did not load completely: {report}")
    return model.eval().requires_grad_(False)


def emit(record, path=None):
    line = json.dumps(record, allow_nan=False, separators=(",", ":"))
    print(line, flush=True)
    if path is not None:
        with path.open("a", encoding="utf-8") as stream:
            stream.write(line + "\n")
