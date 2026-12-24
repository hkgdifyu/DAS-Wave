"""Greedy AR and DAS-Wave decoding for one prompt at a time.

A full-depth pass produces the next anchor token. DAS-Wave carries hidden
states across shallow parallel drafts, then verifies the block at full depth.
Only verified positions remain in the cache.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import torch


@dataclass
class Stats:
    blocks: int = 0
    accepted_total: int = 0
    rejections: int = 0
    accept_hist: list = field(default_factory=list)
    prefill_ms: float = 0.0


@torch.no_grad()
def generate(adapter, input_ids: torch.Tensor, max_new_tokens: int, *,
             mode: str = "vanilla",
             gamma: int = 8,
             jacobi_rounds: int = 16,
             jacobi_steps: int = 2,
             growth: int = 1,
             w_init: int = 2,
             cache=None,
             stop_fn=None):
    """Return token IDs including the prompt, plus generation statistics.

    stop_fn receives the generated IDs after each commit and may return
    the number of new tokens to keep.
    """
    if mode not in ("vanilla", "wave"):
        raise ValueError("Expected mode 'vanilla' or 'wave'")
    if input_ids.ndim != 2 or input_ids.shape[0] != 1 or input_ids.shape[1] == 0:
        raise ValueError("Expected one nonempty prompt")
    if min(gamma, w_init, jacobi_rounds, max_new_tokens) < 1 or growth < 0:
        raise ValueError("Invalid budget or schedule")
    if mode == "wave" and not 1 <= jacobi_steps <= adapter.R:
        raise ValueError("Invalid refinement depth")
    model_fwd = adapter.forward
    R = adapter.R
    dev = input_ids.device
    eos = adapter.eos_id
    st = Stats()
    T0 = input_ids.shape[1]
    if cache is None:
        cache = adapter.new_cache(max_seq_len=T0 + max_new_tokens + gamma + 8, r_max=R)

    def fwd(ids, pos, steps, states=None):
        return model_fwd(ids, cache=cache, cache_position=pos, num_steps=steps,
                         input_states=states)

    # ---- prefill (full R, official semantics) ----
    torch.cuda.synchronize()
    _p0 = torch.cuda.Event(enable_timing=True)
    _p1 = torch.cuda.Event(enable_timing=True)
    _p0.record()
    out = fwd(input_ids, torch.arange(T0, device=dev), R)
    _p1.record()
    torch.cuda.synchronize()
    st.prefill_ms = _p0.elapsed_time(_p1)
    cache.commit()
    cur = torch.cat([input_ids, out.logits[:, -1].argmax(-1, keepdim=True)], -1)
    st.accepted_total += 1
    if int(cur[0, -1]) == eos:
        return cur, st
    if stop_fn is not None:
        k = stop_fn(cur[0, T0:])
        if k is not None:
            return cur[:, :T0 + k], st

    if mode == "vanilla":
        while cur.shape[1] - T0 < max_new_tokens:
            pos = torch.as_tensor([cache.get_seq_length()], device=dev)
            out = fwd(cur[:, -1:], pos, R)
            cache.commit()
            cur = torch.cat([cur, out.logits[:, -1].argmax(-1, keepdim=True)], -1)
            st.accepted_total += 1
            st.blocks += 1
            if int(cur[0, -1]) == eos:
                break
            if stop_fn is not None:
                k = stop_fn(cur[0, T0:])
                if k is not None:
                    cur = cur[:, :T0 + k]
                    break
        return cur, st

    while cur.shape[1] - T0 < max_new_tokens:
        L = cur.shape[1]
        assert cache.get_seq_length() == L - 1, "cache invariant broken"

        # Every round starts at the same committed prefix. The anchor is
        # input zero, and each input predicts the candidate to its right.
        cache.draft_mode = True
        cand = torch.full((gamma,), int(cur[0, -1]), dtype=torch.long, device=dev)
        states = None
        for r in range(jacobi_rounds):
            width = min(gamma, w_init + growth * r) if growth else gamma
            inp = torch.cat([cur[0, L - 1:L], cand[:width - 1]])[None, :]
            pos = torch.arange(L - 1, L - 1 + width, device=dev)
            o = fwd(inp, pos, jacobi_steps,
                    states=None if states is None else states[:, :width])
            cache.clear_last_k_entries(width)
            cand[:width] = o.logits.argmax(-1)[0]
            # Existing positions keep their pre-readout state. A new
            # position enters the window with a zero state.
            raw = (adapter._last_raw_latents if hasattr(adapter, "_last_raw_latents")
                   else adapter.model._last_raw_latents)
            if states is None:
                states = raw.new_zeros((1, gamma, raw.shape[-1]))
            states[:, :width] = raw[:, :width]
        del states
        cache.draft_mode = False

        # Verify once. At the first mismatch, emit the target token and
        # roll back all unused cache positions.
        vin = torch.cat([cur[0, L - 1:L], cand[:gamma - 1]])[None, :]
        pos = torch.arange(L - 1, L - 1 + gamma, device=dev)
        o = fwd(vin, pos, R)
        preds = o.logits.argmax(-1)[0]
        mism = (preds != cand).nonzero()
        j = int(mism[0]) if len(mism) else gamma
        if j < gamma:
            accepted = torch.cat([cand[:j], preds[j:j + 1]])
            st.rejections += 1
            cache.clear_last_k_entries(gamma - j - 1)
        else:
            accepted = cand.clone()
        cache.commit()
        st.blocks += 1
        n_acc = int(accepted.numel())
        st.accept_hist.append(n_acc)
        st.accepted_total += n_acc
        # Output cropping: earliest of (first EOS in block, stop_fn cut) wins;
        # dropped tokens' compute stays in the timing.
        cur = torch.cat([cur, accepted[None, :]], -1)
        eos_hits = (accepted == eos).nonzero()
        eos_keep = (cur.shape[1] - T0) - n_acc + int(eos_hits[0]) + 1 \
            if len(eos_hits) else None
        stop_keep = stop_fn(cur[0, T0:]) if stop_fn is not None else None
        cuts = [c for c in (eos_keep, stop_keep) if c is not None]
        if cur.shape[1] - T0 >= max_new_tokens:
            cuts.append(max_new_tokens)
        if cuts:
            keep = min(cuts)
            dropped = (cur.shape[1] - T0) - keep
            if dropped > 0:
                cur = cur[:, :T0 + keep]
                st.accepted_total -= dropped
            break

    return cur, st
