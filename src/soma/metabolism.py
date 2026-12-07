"""Score real continuation tokens through a host's native CausalLM forward."""

from bisect import bisect_left
from dataclasses import dataclass
import math

import torch
import torch.nn.functional as F


@dataclass
class Chunk:
    tokens: slice
    response: list[int]
    probes: list[int]
    references: slice


@dataclass
class Batch:
    ids: torch.Tensor
    valid: torch.Tensor
    response_row: torch.Tensor
    response_pos: torch.Tensor
    row: torch.Tensor
    pos: torch.Tensor
    target: torch.Tensor
    group: torch.Tensor
    counts: torch.Tensor
    probe_owner: torch.Tensor
    probe_counts: torch.Tensor
    chunks: list[Chunk]
    probe_row: torch.Tensor | None = None
    probe_pos: torch.Tensor | None = None

    @property
    def size(self):
        return len(self.ids)


@dataclass
class Score:
    nll: torch.Tensor  # (examples, context/food)
    kl: torch.Tensor   # (examples,)
    reference: torch.Tensor | None = None
    token_top_error: torch.Tensor | None = None  # (response tokens, hidden size)
    logit_entropy: torch.Tensor | None = None    # scalar normalized entropy on response tokens
    logit_gap: torch.Tensor | None = None        # scalar tanh((top1-top2)/4) on response tokens


def compute_batch_situation(prop_batch, prop_orig):
    """Six live features of the unmodified propose batch, using its existing response scores."""
    lengths = prop_batch.counts[1::2].float()
    nll = prop_orig.nll[:, 1].float()
    short, long = lengths <= 8.0, lengths >= 24.0
    short_f, long_f = short.float(), long.float()
    nll_z = torch.tanh((nll.mean() - 1.5) / 1.5)
    short_nll = (nll * short_f).sum() / short_f.sum().clamp_min(1.0)
    long_nll = (nll * long_f).sum() / long_f.sum().clamp_min(1.0)
    return torch.stack((
        (short_f.mean() - long_f.mean()).clamp(-1.0, 1.0),
        ((torch.log2(1.0 + lengths).mean() - 4.5) / 2.5).clamp(-2.0, 2.0),
        (prop_orig.logit_entropy.float() - 1.2).clamp(-2.0, 2.0),
        (2.0 * prop_orig.logit_gap.float() - 1.0).clamp(-1.0, 1.0),
        nll_z,
        torch.where(short.any() & long.any(), torch.tanh(long_nll - short_nll), torch.zeros_like(nll_z)),
    ))


def padded(rows, pad, device):
    width = max(map(len, rows))
    ids = torch.tensor([r + [pad] * (width - len(r)) for r in rows], device=device)
    ends = torch.tensor([len(r) - 1 for r in rows], device=device)
    return ids, torch.arange(width, device=device)[None] <= ends[:, None], ends


def batch_for(examples, pad, device, lm_chunk):
    rows, addresses, positions, targets, groups = [], [], [], [], []
    responses, probes, owners, counts = [], [], [], []
    for i, example in enumerate(examples):
        ids, cut = example["ids"], example["cut"]
        if not 1 <= cut < len(ids):
            raise ValueError(f"Invalid continuation boundary in example {i}")
        rows.append(ids)
        first = len(targets)
        length = len(ids) - 1
        addresses.extend([i] * length)
        positions.extend(range(length))
        targets.extend(ids[1:])
        groups.extend([2 * i] * (cut - 1))
        groups.extend([2 * i + 1] * (len(ids) - cut))
        counts.extend((cut - 1, len(ids) - cut))
        responses.extend(range(first + cut - 1, first + length))
        count = min(5, length)
        anchors = {j * length // count for j in range(count)} | {cut - 1}
        probes.extend(first + j for j in sorted(anchors))
        owners.extend([i] * len(anchors))

    ids, valid, _ = padded(rows, pad, device)
    chunks = []
    for start in range(0, len(targets), lm_chunk):
        stop = min(start + lm_chunk, len(targets))
        lo, hi = bisect_left(probes, start), bisect_left(probes, stop)
        response_lo, response_hi = bisect_left(responses, start), bisect_left(responses, stop)
        chunks.append(Chunk(
            slice(start, stop), [k - start for k in responses[response_lo:response_hi]],
            [k - start for k in probes[lo:hi]], slice(lo, hi),
        ))
    row, pos, target, group = torch.tensor([addresses, positions, targets, groups], device=device)
    probe_owner = torch.tensor(owners, device=device)
    response = torch.tensor(responses, device=device)
    probe = torch.tensor(probes, device=device, dtype=torch.long)
    return Batch(ids, valid, row[response], pos[response], row, pos, target, group,
                 torch.tensor(counts, device=device).clamp_min(1), probe_owner,
                 torch.bincount(probe_owner, minlength=len(examples)).clamp_min(1), chunks,
                 row[probe], pos[probe])


def hidden_forward(model, ids, valid):
    """Intercept the public output head just for this forward."""
    head = model.get_output_embeddings()
    original = head.__dict__.get("forward")
    hidden = None

    def intercept(*args, **kwargs):
        nonlocal hidden
        hidden = args[0] if args else next(v for v in kwargs.values() if torch.is_tensor(v))
        return hidden.new_zeros((*hidden.shape[:-1], 1))

    head.forward = intercept
    try:
        model(input_ids=ids, attention_mask=valid, use_cache=False)
    finally:
        if original is None:
            del head.forward
        else:
            head.forward = original
    if hidden is None or hidden.shape[:-1] != ids.shape:
        raise ValueError("CausalLM output head must receive one hidden state per input token")
    return hidden


def head_logits(model, hidden):
    logits = model.get_output_embeddings()(hidden)
    cap = getattr(model.config.get_text_config(), "final_logit_softcapping", None)
    if cap is not None:
        logits = (logits / cap).tanh() * cap
    return logits


def score_hidden(model, batch, hidden, keep_reference=False, reference=None, capture_error=False):
    sums = hidden.new_zeros(2 * batch.size, dtype=torch.float32)
    kl = sums.new_zeros(batch.size)
    saved = []
    errors = []
    ent_sum = sums.new_zeros(())
    gap_sum = sums.new_zeros(())
    resp_tok_count = 0
    lm_w = model.get_output_embeddings().weight if capture_error else None
    if lm_w is not None and lm_w.shape[1] != hidden.shape[-1]:
        lm_w = lm_w.T
    vocab_log = math.log(max(2, model.get_output_embeddings().weight.shape[0])) if capture_error else 1.0
    cap = getattr(model.config.get_text_config(), "final_logit_softcapping", None)
    for chunk in batch.chunks:
        sl = chunk.tokens
        row, target = batch.row[sl], batch.target[sl]
        logits = head_logits(model, hidden[row, batch.pos[sl]])
        logp = F.log_softmax(logits, dim=-1, dtype=torch.float32)
        nll = -logp.gather(1, target[:, None]).squeeze(1)
        sums.index_add_(0, batch.group[sl], nll)

        if capture_error and chunk.response:
            idx = chunk.response
            probs = logp[idx].exp()
            ent_sum = ent_sum + (-(probs * logp[idx]).sum(dim=-1) / vocab_log).sum()
            top2 = logits[idx].float().topk(2, dim=-1).values
            gap_sum = gap_sum + ((top2[:, 0] - top2[:, 1]) / 4.0).tanh().sum()
            resp_tok_count += len(idx)
            target_w = lm_w[target[idx]].float()
            if cap is not None:
                slope = 1.0 - (logits[idx].float() / cap).square()
                probs = probs * slope
                target_w.mul_(slope.gather(1, target[idx, None]))
            local_error = (probs.to(lm_w.dtype) @ lm_w).float() - target_w
            errors.append(local_error)

        if chunk.probes and (reference is not None or keep_reference):
            trial = logp[chunk.probes]
            if keep_reference:
                saved.append(trial)
            if reference is not None:
                old = reference[chunk.references]
                forward_kl = (old.exp() * (old - trial)).sum(-1)
                kl.index_add_(0, batch.probe_owner[chunk.references], forward_kl)

    mean_ent = (ent_sum / max(1, resp_tok_count)).clamp(0.0, 1.0) if capture_error else None
    mean_gap = (gap_sum / max(1, resp_tok_count)).clamp(-1.0, 1.0) if capture_error else None
    return Score((sums / batch.counts).view(batch.size, 2),
                 (kl / batch.probe_counts).clamp_min(0),
                 torch.cat(saved) if saved else None, torch.cat(errors) if errors else None,
                 mean_ent, mean_gap)


def forward(model, batch, weights=None, keep_reference=False, capture_error=False):
    if weights is None:
        hidden = hidden_forward(model, batch.ids, batch.valid)
    else:
        with weights.capture(batch, capture_error):
            hidden = hidden_forward(model, batch.ids, batch.valid)
    score = score_hidden(model, batch, hidden, keep_reference=keep_reference, capture_error=capture_error)
    if weights is not None:
        weights.difficulty = score.nll[:, 1]
    return score


def paired_forward(model, batch, weights, waves, alpha, reference, wave_batch, *, return_fisher_gram: bool = False):
    scores, responses = [], []
    collect_fisher = (
        return_fisher_gram
        and reference is not None
        and batch.probe_row is not None
        and batch.probe_pos is not None
        and len(batch.probe_row) > 0
    )
    probe_plus, probe_minus = [], []
    for start in range(0, waves.count, wave_batch):
        stop = min(start + wave_batch, waves.count)
        w_step = stop - start
        groups = 2 * w_step
        with weights.trial(waves, start, stop, alpha, batch.ids.numel()):
            hidden = hidden_forward(model, batch.ids.repeat(groups, 1), batch.valid.repeat(groups, 1))
        hidden = hidden.unflatten(0, (groups, batch.size))
        measured = min(stop, waves.probe_count) - start
        if measured > 0:
            plus = hidden[:2 * measured:2, batch.response_row, batch.response_pos]
            minus = hidden[1:2 * measured:2, batch.response_row, batch.response_pos]
            delta = (plus.float() - minus.float()) / (2.0 * alpha)
            responses.append(delta @ weights.q_top)
            del plus, minus, delta
        if collect_fisher:
            probe_plus.append(hidden[0:2 * w_step:2, batch.probe_row, batch.probe_pos].detach().clone())
            probe_minus.append(hidden[1:2 * w_step:2, batch.probe_row, batch.probe_pos].detach().clone())
        for candidate in hidden:
            scores.append(score_hidden(model, batch, candidate, reference=reference))
        del candidate, hidden
    if not return_fisher_gram:
        return scores, torch.cat(responses)
    if not collect_fisher:
        return scores, torch.cat(responses), None
    all_plus = torch.cat(probe_plus, dim=0).transpose(0, 1).contiguous()
    all_minus = torch.cat(probe_minus, dim=0).transpose(0, 1).contiguous()
    del probe_plus, probe_minus
    n_probe, w_count, d_model = all_plus.shape
    fisher_sum = all_plus.new_zeros((batch.size, w_count, w_count), dtype=torch.float64)
    for p0 in range(0, n_probe, 16):
        p1 = min(p0 + 16, n_probe)
        sl_p = slice(p0, p1)
        n_c = p1 - p0
        dz = head_logits(model, all_plus[sl_p].reshape(-1, d_model)).float().view(n_c, w_count, -1)
        dz.sub_(head_logits(model, all_minus[sl_p].reshape(-1, d_model)).float().view(n_c, w_count, -1))
        dz.mul_(0.5)
        prob0 = reference[sl_p].float().exp()
        dz.sub_((dz * prob0.unsqueeze(1)).sum(dim=-1, keepdim=True))
        dz.mul_(prob0.sqrt().unsqueeze(1))
        g_tok = torch.bmm(dz, dz.transpose(1, 2)).to(torch.float64)
        fisher_sum.index_add_(0, batch.probe_owner[sl_p], g_tok)
        del dz, prob0, g_tok
    del all_plus, all_minus
    fisher_gram = fisher_sum / batch.probe_counts[:, None, None].to(torch.float64)
    return scores, torch.cat(responses), fisher_gram


def judge(baseline, score, context_weight, action_weight):
    context, food = ((baseline.nll - score.nll) / baseline.nll.detach().clamp_min(0.5)).T
    total = food + context_weight * context - action_weight * score.kl
    return torch.stack((total, food, context, score.kl))
