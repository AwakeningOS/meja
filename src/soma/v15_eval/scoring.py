"""V15 metrics with a bounded native language-model head projection."""

from contextlib import nullcontext
import gc
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F


LOGIT_CHUNK = 256


def release_memory(device):
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


class _Backoff:
    """Keep a successful smaller size for subsequent slabs in the same scorer."""

    def __init__(self, device, size, name):
        if size < 1:
            raise ValueError(f"{name} size must be positive")
        self.device, self.size, self.name = device, size, name

    def run(self, items, fn):
        offset = 0
        while offset < len(items):
            size = min(self.size, len(items) - offset)
            try:
                result = fn(items[offset:offset + size])
            except torch.OutOfMemoryError:
                if self.device.type != "cuda" or size == 1:
                    raise
            else:
                yield result
                offset += size
                continue
            # The failed call's traceback no longer holds its activations.
            self.size = size // 2
            print(f"V15 CUDA OOM in {self.name}. Retrying with size {self.size}.", file=sys.stderr, flush=True)
            release_memory(self.device)


def _length_batches(encoded, max_tokens):
    """Greedy ascending-length token-budget batches, in the canonical order."""
    encoded.sort(key=lambda row: len(row[1]))
    start = 0
    for end, (_, ids, *_) in enumerate(encoded):
        if end > start and len(ids) * (end - start + 1) > max_tokens:
            yield encoded[start:end]
            start = end
    if start < len(encoded):
        yield encoded[start:]


def _decoder_hidden(model, rows, tok, device):
    width = max(map(len, rows))
    pad = tok.pad_token_id if tok.pad_token_id is not None else 1
    ids = torch.tensor([row + [pad] * (width - len(row)) for row in rows],
                       dtype=torch.long, device=device)
    lengths = torch.tensor(list(map(len, rows)), device=device)
    mask = (torch.arange(width, device=device)[None, :] < lengths[:, None]).long()
    # V15 scores the raw decoder/head pair, without model wrapper logit processors.
    hidden = model.base_model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
    return hidden


def encode_prefix_cont(tok, prefix: str, cont: str, max_len: int = 1536) -> Tuple[List[int], int]:
    """Return (full_ids, cont_start_idx) handling BPE boundary merges cleanly."""
    if not prefix:
        full_ids = tok.encode(cont, add_special_tokens=True)
        if len(full_ids) > max_len:
            full_ids = full_ids[:max_len]
        return full_ids, 1  # score every token after BOS

    full_ids = tok.encode(prefix + cont, add_special_tokens=True)
    ctx_ids = tok.encode(prefix, add_special_tokens=True)

    # Exact prefix match or single-token boundary merge
    if len(full_ids) > len(ctx_ids) and full_ids[: len(ctx_ids)] == ctx_ids:
        cont_start = len(ctx_ids)
    elif len(ctx_ids) > 1 and len(full_ids) >= len(ctx_ids) and full_ids[: len(ctx_ids) - 1] == ctx_ids[:-1]:
        cont_start = len(ctx_ids) - 1
    else:
        # Fallback: longest common prefix
        k = 0
        lim = min(len(ctx_ids), len(full_ids) - 1)
        while k < lim and full_ids[k] == ctx_ids[k]:
            k += 1
        cont_start = max(1, k)

    if len(full_ids) > max_len:
        # Left-truncate context while keeping continuation intact
        drop = len(full_ids) - max_len
        bos = full_ids[0]
        full_ids = [bos] + full_ids[drop + 1 :]
        cont_start = max(1, cont_start - drop)

    if cont_start >= len(full_ids):
        cont_start = max(1, len(full_ids) - 1)
    return full_ids, cont_start


@torch.no_grad()
def score_continuations(model, tok, pairs, device, max_tokens=8192, max_seq_len=1536, *, logit_chunk=LOGIT_CHUNK):
    encoded = [(i, *encode_prefix_cont(tok, prefix, cont, max_len=max_seq_len))
               for i, (prefix, cont) in enumerate(pairs)]
    logp_sums = np.zeros(len(encoded), dtype=np.float64)
    tok_counts = np.zeros(len(encoded), dtype=np.int32)
    exact = np.zeros(len(encoded), dtype=np.bool_)
    head = model.get_output_embeddings()
    batcher = _Backoff(device, max(1, len(encoded)), "continuation batch")
    projector = _Backoff(device, logit_chunk, "continuation head")

    def score(batch):
        rows, pos, targets, spans = [], [], [], []
        for row, (original, ids, cut) in enumerate(batch):
            count = len(ids[cut:])
            spans.append((original, len(targets), len(targets) + count))
            rows.extend([row] * count)
            pos.extend(range(cut - 1, len(ids) - 1))
            targets.extend(ids[cut:])
        if not targets:
            return None
        hidden = _decoder_hidden(model, [entry[1] for entry in batch], tok, device)
        rows, pos, targets = torch.tensor([rows, pos, targets], dtype=torch.long, device=device)

        def project(indices):
            sl = slice(indices.start, indices.stop)
            logits = head(hidden[rows[sl], pos[sl]]).float()
            labels = targets[sl]
            return (F.cross_entropy(logits, labels, reduction="none").cpu(),
                    (logits.argmax(dim=-1) == labels).cpu())

        losses, matches = zip(*projector.run(range(len(targets)), project))
        return spans, torch.cat(losses).numpy().astype(np.float64), torch.cat(matches).numpy()

    for batch in _length_batches(encoded, max_tokens):
        for result in batcher.run(batch, score):
            if result is not None:
                spans, losses, matches = result
                for original, lo, hi in spans:
                    logp_sums[original] = -float(losses[lo:hi].sum())
                    tok_counts[original] = hi - lo
                    exact[original] = bool(matches[lo:hi].all())
    return logp_sums, tok_counts, exact


@torch.no_grad()
def score_single_token_choices(model, tok, prompts, choice_ids, device, max_tokens=8192,
                               max_seq_len=1536, *, logit_chunk=LOGIT_CHUNK):
    encoded = []
    for i, prompt in enumerate(prompts):
        ids = tok.encode(prompt, add_special_tokens=True)
        if len(ids) > max_seq_len:
            ids = [ids[0]] + ids[-(max_seq_len - 1):]
        encoded.append((i, ids))
    out = np.zeros((len(prompts), len(choice_ids)), dtype=np.float64)
    head = model.get_output_embeddings()
    choice = torch.tensor(choice_ids, dtype=torch.long, device=device)
    batcher = _Backoff(device, max(1, len(encoded)), "single-token choice batch")
    projector = _Backoff(device, logit_chunk, "single-token choice head")

    def score(batch):
        originals, rows = zip(*batch)
        hidden = _decoder_hidden(model, rows, tok, device)
        last = torch.tensor([len(ids) - 1 for ids in rows], device=device)
        states = hidden[torch.arange(len(rows), device=device), last]

        def project(indices):
            logits = head(states[indices.start:indices.stop]).float()
            return F.log_softmax(logits, dim=-1)[:, choice].cpu()

        return list(originals), torch.cat(list(projector.run(range(len(rows)), project))).numpy()

    for batch in _length_batches(encoded, max_tokens):
        for indices, scores in batcher.run(batch, score):
            out[indices] = scores
    return out


@torch.no_grad()
def score_sliding_ppl(model, tok, text, device, window=1024, stride=512, batch_size=8, *, logit_chunk=LOGIT_CHUNK):
    ids = tok.encode(text, add_special_tokens=True)
    windows = []
    prev_end = 0
    for begin in range(0, len(ids), stride):
        end = min(begin + window, len(ids))
        trg_len = end - prev_end
        if trg_len <= 0 or end - begin < 2:
            break
        windows.append((ids[begin:end], trg_len))
        prev_end = end
        if end == len(ids):
            break

    head = model.get_output_embeddings()
    batcher = _Backoff(device, batch_size, "WikiText window batch")
    projector = _Backoff(device, logit_chunk, "WikiText head")

    def score(batch):
        hidden = _decoder_hidden(model, [seq for seq, _ in batch], tok, device)
        result = []
        for row, (seq, trg_len) in enumerate(batch):
            cut = max(1, len(seq) - trg_len)
            target = torch.tensor(seq[cut:], device=device)
            states = hidden[row, cut - 1:len(seq) - 1]

            def project(indices):
                sl = slice(indices.start, indices.stop)
                return F.cross_entropy(head(states[sl]).float(), target[sl], reduction="none")

            loss = torch.cat(list(projector.run(range(len(target)), project)))
            # Use the original window's FP32 NLLLoss reduction on the selected values.
            loss_sum = F.nll_loss(-loss[:, None], torch.zeros_like(target), reduction="sum").item()
            result.append((loss_sum, len(target)))
        return result

    total_nll = 0.0
    total_toks = 0
    for chunk in batcher.run(windows, score):
        for loss_sum, count in chunk:
            total_nll += loss_sum
            total_toks += count
    mean_nll = total_nll / max(1, total_toks)
    return dict(nll=round(mean_nll, 5), ppl=round(math.exp(min(20.0, mean_nll)), 4), tokens=total_toks)


def eval_mc_continuations(model, tok, items: List[dict], device: torch.device, max_tokens: int,
                          *, logit_chunk=LOGIT_CHUNK) -> dict:
    pairs = []
    byte_lens = []
    offsets = []
    cur = 0
    for it in items:
        chs = it["choices"]
        offsets.append((cur, cur + len(chs), it["gold"]))
        for c in chs:
            pairs.append((it["prompt"], c))
            byte_lens.append(max(1, len(c.encode("utf-8"))))
        cur += len(chs)

    logp, _, _ = score_continuations(model, tok, pairs, device, max_tokens=max_tokens, logit_chunk=logit_chunk)
    byte_arr = np.asarray(byte_lens, dtype=np.float64)
    norm_logp = logp / byte_arr

    c_raw = 0
    c_norm = 0
    for s0, s1, gold in offsets:
        if int(np.argmax(logp[s0:s1])) == gold:
            c_raw += 1
        if int(np.argmax(norm_logp[s0:s1])) == gold:
            c_norm += 1
    n = len(items)
    return dict(acc=round(c_raw / n, 5), acc_norm=round(c_norm / n, 5), correct_raw=c_raw, correct_norm=c_norm, total=n)


def eval_winogrande(model, tok, items: List[dict], device: torch.device, max_tokens: int,
                    *, logit_chunk=LOGIT_CHUNK) -> dict:
    pairs = []
    for it in items:
        pairs.append((it["prefixes"][0], it["continuation"]))
        pairs.append((it["prefixes"][1], it["continuation"]))
    logp, _, _ = score_continuations(model, tok, pairs, device, max_tokens=max_tokens, logit_chunk=logit_chunk)
    correct = 0
    for i, it in enumerate(items):
        pred = 0 if logp[2 * i] >= logp[2 * i + 1] else 1
        if pred == it["gold"]:
            correct += 1
    n = len(items)
    return dict(acc=round(correct / n, 5), correct=correct, total=n)


def boolq_metrics(preds, golds) -> dict:
    """External-evaluation labels are 0=Yes, 1=No (the training bank differs)."""
    preds, golds = np.asarray(preds), np.asarray(golds)
    if (preds.shape != golds.shape or preds.ndim != 1 or not len(golds)
            or not set(golds).issubset({0, 1}) or not set(preds).issubset({0, 1})):
        raise ValueError("Invalid BoolQ predictions/golds")
    correct = int((preds == golds).sum())
    result = dict(acc=round(correct / len(golds), 5), correct=correct, total=len(golds),
                  pred_yes_rate=round(float((preds == 0).mean()), 5))
    accs = []
    for name, label in (("yes", 0), ("no", 1)):
        mask = golds == label
        total = int(mask.sum())
        hit = int((preds[mask] == label).sum())
        acc = hit / total if total else None
        result.update({name + "_acc": round(acc, 5) if acc is not None else None,
                       name + "_correct": hit, name + "_total": total})
        accs.append(acc)
    result["balanced_acc"] = round(sum(accs) / 2, 5) if all(x is not None for x in accs) else None
    return result


def eval_boolq(model, tok, items: List[dict], device: torch.device, max_tokens: int, *, logit_chunk=LOGIT_CHUNK) -> dict:
    yes_ids = tok.encode(" yes", add_special_tokens=False)
    no_ids = tok.encode(" no", add_special_tokens=False)
    if len(yes_ids) == len(no_ids) == 1:
        lp = score_single_token_choices(model, tok, [it["prompt"] for it in items], [yes_ids[0], no_ids[0]],
                                        device, max_tokens=max_tokens, logit_chunk=logit_chunk)
    else:
        # Preserve the same choice likelihood if another tokenizer splits Yes/No.
        pairs = [(it["prompt"], answer) for it in items for answer in (" yes", " no")]
        lp, _, _ = score_continuations(model, tok, pairs, device, max_tokens=max_tokens, logit_chunk=logit_chunk)
        lp = lp.reshape(len(items), 2)
    return boolq_metrics(np.argmax(lp, axis=1), [it["gold"] for it in items])


def eval_mmlu(model, tok, items: List[dict], device: torch.device, max_tokens: int, *, logit_chunk=LOGIT_CHUNK) -> dict:
    labels = [" A", " B", " C", " D"]
    encoded = [tok.encode(s, add_special_tokens=False) for s in labels]
    if all(len(ids) == 1 for ids in encoded):
        lp = score_single_token_choices(model, tok, [it["prompt"] for it in items],
                                        [ids[0] for ids in encoded], device, max_tokens=max_tokens, logit_chunk=logit_chunk)
    else:
        pairs = [(it["prompt"], label) for it in items for label in labels]
        lp, _, _ = score_continuations(model, tok, pairs, device, max_tokens=max_tokens, logit_chunk=logit_chunk)
        lp = lp.reshape(len(items), 4)
    preds = np.argmax(lp, axis=1)
    golds = np.asarray([it["gold"] for it in items])
    correct = int((preds == golds).sum())
    n = len(items)

    by_cat: Dict[str, List[int]] = {}
    for i, it in enumerate(items):
        c = it["category"]
        if c not in by_cat:
            by_cat[c] = [0, 0]
        by_cat[c][0] += int(preds[i] == golds[i])
        by_cat[c][1] += 1

    cats_out = {k: dict(acc=round(v[0] / v[1], 5), correct=v[0], total=v[1]) for k, v in sorted(by_cat.items())}
    return dict(acc=round(correct / n, 5), correct=correct, total=n, categories=cats_out)


def eval_lambada(model, tok, items: List[dict], device: torch.device, max_tokens: int, *, logit_chunk=LOGIT_CHUNK) -> dict:
    pairs = [(it["prefix"], it["continuation"]) for it in items]
    logp, _, exact = score_continuations(model, tok, pairs, device, max_tokens=max_tokens, logit_chunk=logit_chunk)
    correct = int(exact.sum())
    n = len(items)
    # Standard LAMBADA OpenAI perplexity is exp(-mean(log P(target_word | prefix)))
    mean_nll = float(-logp.mean())
    return dict(
        acc=round(correct / n, 5),
        correct=correct,
        total=n,
        word_nll=round(mean_nll, 5),
        word_ppl=round(math.exp(min(20.0, mean_nll)), 4),
    )


def eval_blimp(model, tok, items: List[dict], device: torch.device, max_tokens: int, *, logit_chunk=LOGIT_CHUNK) -> dict:
    pairs = []
    for it in items:
        pairs.append(("", it["good"]))
        pairs.append(("", it["bad"]))
    logp, _, _ = score_continuations(model, tok, pairs, device, max_tokens=max_tokens, logit_chunk=logit_chunk)
    correct = 0
    for i in range(len(items)):
        if logp[2 * i] > logp[2 * i + 1]:
            correct += 1
    n = len(items)
    return dict(acc=round(correct / n, 5), correct=correct, total=n)


GSM8K_4SHOT = """Question: There are 15 trees in the grove. Grove workers will plant trees in the grove today. After they are done, there will be 21 trees. How many trees did the grove workers plant today?
Answer: There are 15 trees originally. Then there were 21 trees after some more were planted. So there must have been 21 - 15 = 6. #### 6

Question: If there are 3 cars in the parking lot and 2 more cars arrive, how many cars are in the parking lot?
Answer: There are originally 3 cars. 2 more cars arrive. 3 + 2 = 5. #### 5

Question: Leah had 32 chocolates and her sister had 42. If they ate 35, how many pieces do they have left in total?
Answer: Originally, Leah had 32 chocolates. Her sister had 42. So in total they had 32 + 42 = 74. After eating 35, they had 74 - 35 = 39. #### 39

Question: Jason had 20 lollipops. He gave Denny some lollipops. Now Jason has 12 lollipops. How many lollipops did Jason give to Denny?
Answer: Jason started with 20 lollipops. Then he had 12 after giving some to Denny. So he gave Denny 20 - 12 = 8. #### 8

"""


GSM_MAX_NEW_TOKENS = 220
GSM_STOP_STRINGS = ("\nQuestion:", "\n\n")
GSM_FLAGS = ("stopped_on_blank_line", "stopped_on_question", "hit_max_new_tokens",
             "has_hash_marker", "fallback_last_num_used", "no_number_extracted")


def gsm8k_extraction(text: str):
    block = text.split(GSM_STOP_STRINGS[0])[0].split(GSM_STOP_STRINGS[1])[0]
    marker = re.search(r"####\s*(-?[\d,\.]+)", block)
    if marker:
        return marker.group(1).replace(",", "").strip().rstrip("."), False
    nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", block)
    if nums:
        return nums[-1].replace(",", "").strip().rstrip("."), True
    return "", False


def gsm8k_generation_record(text, generated_ids, eos, pad, item, index):
    pred, fallback = gsm8k_extraction(text)
    try:
        ok = abs(float(pred) - float(item["gold"])) < 1e-4
    except (ValueError, TypeError, OverflowError):
        ok = pred == item["gold"] and pred != ""
    stop = min((text.find(t), t) for t in GSM_STOP_STRINGS if t in text) if any(
        t in text for t in GSM_STOP_STRINGS) else (None, None)
    first_special = next((i for i, tok in enumerate(generated_ids) if tok in (eos, pad)), None)
    length = len(generated_ids) if first_special is None else first_special
    return dict(id=item.get("id", index), question=item["question"], gold=item["gold"],
                generation=text, extracted=pred, correct=ok, generated_tokens=length,
                stopped_on_blank_line=stop[1] == "\n\n", stopped_on_question=stop[1] == "\nQuestion:",
                hit_max_new_tokens=length == GSM_MAX_NEW_TOKENS and stop[1] is None,
                has_hash_marker="####" in text, fallback_last_num_used=fallback,
                no_number_extracted=not pred)


def _generate(model, tok, prompts, device):
    enc = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=1024,
              return_attention_mask=True, return_token_type_ids=False)
    ids, mask = enc["input_ids"].to(device), enc["attention_mask"].to(device)
    params = inspect.signature(model.forward).parameters
    keep = {key: 1 for key in ("logits_to_keep", "num_logits_to_keep") if key in params}
    handle = nullcontext()
    if not keep:
        # Older CausalLMs can project every prefill position despite greedy decoding.
        def last_position(_head, args):
            return (args[0][:, -1:, :], *args[1:])

        handle = model.get_output_embeddings().register_forward_pre_hook(last_position)
    with handle:
        gen = model.generate(
            input_ids=ids, attention_mask=mask, **keep,
            max_new_tokens=GSM_MAX_NEW_TOKENS, do_sample=False,
            stop_strings=list(GSM_STOP_STRINGS), tokenizer=tok,
            pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id,
        )
    return gen[:, ids.shape[1]:].tolist()


@torch.no_grad()
def eval_gsm8k_4shot(model, tok, items: List[dict], device: torch.device, batch_size: int = 32,
                    *, dump_path: Path | None = None) -> dict:
    def generate(batch):
        prompts = [GSM8K_4SHOT + f"Question: {it['question']}\nAnswer:" for _, it in batch]
        return list(zip(batch, _generate(model, tok, prompts, device), strict=True))

    previous_padding = tok.padding_side
    if dump_path is not None:
        dump_path.parent.mkdir(parents=True, exist_ok=True)
    staging = (tempfile.TemporaryDirectory(prefix=f".{dump_path.name}.", dir=dump_path.parent)
               if dump_path is not None else nullcontext())
    correct = 0
    counts = dict.fromkeys(GSM_FLAGS, 0)
    on_wrong = counts.copy()
    n = len(items)
    try:
        tok.padding_side = "left"
        if tok.pad_token_id is None:
            tok.pad_token_id = tok.eos_token_id
        with staging as folder:
            pending = Path(folder) / dump_path.name if folder is not None else None
            with pending.open("w", encoding="utf-8") if pending is not None else nullcontext() as writer:
                for batch in _Backoff(device, batch_size, "GSM8K generation batch").run(list(enumerate(items)), generate):
                    for (i, item), ids in batch:
                        text = tok.decode(ids, skip_special_tokens=True)
                        row = gsm8k_generation_record(text, ids, tok.eos_token_id, tok.pad_token_id, item, i)
                        correct += row["correct"]
                        for key in counts:
                            counts[key] += row[key]
                            on_wrong[key] += row[key] and not row["correct"]
                        if writer is not None:
                            writer.write(json.dumps(row, ensure_ascii=False) + "\n")
                if writer is not None:
                    writer.flush()
                    os.fsync(writer.fileno())
            result = dict(acc=round(correct / max(1, n), 5), correct=correct, total=n,
                          diagnostics=dict(counts, on_incorrect=on_wrong))
            if pending is not None:
                with pending.open("rb") as stream:
                    sha = hashlib.file_digest(stream, "sha256").hexdigest()
                os.replace(pending, dump_path)
                result["generation_dump"] = dict(file=dump_path.name, rows=n, sha256=sha)
            return result
    finally:
        tok.padding_side = previous_padding


