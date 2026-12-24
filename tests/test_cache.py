"""Cache + adapter correctness gates. Run on GPU:
    python -m tests.test_cache --checkpoint PATH --model huginn --device cuda:0

Compare the full-depth cache against the checkpoint implementation, then
check that a discarded draft cannot affect subsequent verification.
"""
from __future__ import annotations

import argparse

import torch

from das_wave import MODELS, RavenAdapter


def official_cache(adapter, strategy="full"):
    mod = type(adapter.model).__module__
    HDC = __import__(mod, fromlist=["HuginnDynamicCache"]).HuginnDynamicCache
    return HDC(lookup_strategy=strategy)


def run(adapter: RavenAdapter, R: int):
    dev = adapter.device
    tok = adapter.tok
    text = "The quick brown fox jumps over the lazy dog while the cat watches from the window."
    ids = tok(text, return_tensors="pt").input_ids.to(dev)[:, :18]
    T = ids.shape[1]
    results = {}

    def fwd(cache, x, pos, steps, states=None):
        return adapter.forward(x, cache=cache, cache_position=pos, num_steps=steps,
                               input_states=states)

    # Prefill, four incremental steps and a block rollback.
    torch.manual_seed(0)
    c_off = official_cache(adapter)
    c_das = adapter.new_cache(max_seq_len=T + 64, r_max=R)
    logs_off, logs_das = [], []
    for cache, logs in ((c_off, logs_off), (c_das, logs_das)):
        o = fwd(cache, ids, torch.arange(T, device=dev), R)
        logs.append(o.logits[:, -1].float())
        cur = ids
        for i in range(4):  # incremental decode
            nxt = logs[-1].argmax(-1, keepdim=True)
            cur = torch.cat([cur, nxt], -1)
            pos = torch.as_tensor([cache.get_seq_length()], device=dev)
            o = fwd(cache, nxt, pos, R)
            logs.append(o.logits[:, -1].float())
        # block write + clear (speculative pattern) then re-verify
        blk = cur[:, -3:]
        pos = torch.arange(cache.get_seq_length(), cache.get_seq_length() + 3, device=dev)
        o = fwd(cache, blk, pos, 4)          # shallow draft-style forward
        cache.clear_last_k_entries(3)
        o = fwd(cache, blk, pos, R)          # full verify rewrite
        logs.append(o.logits.float())
    d1 = max((a - b).abs().max().item() for a, b in zip(logs_off, logs_das))
    results["target_equivalence"] = d1
    assert d1 == 0.0, f"max|Δ|={d1}"

    # A draft can write new positions but must leave the prefix intact.
    ca = adapter.new_cache(max_seq_len=T + 64, r_max=R)
    cb = adapter.new_cache(max_seq_len=T + 64, r_max=R)
    fwd(ca, ids[:, :10], torch.arange(10, device=dev), R)
    fwd(cb, ids[:, :10], torch.arange(10, device=dev), R)
    ca.commit()
    cb.commit()
    ca.draft_mode = True
    junk = torch.randint(100, 200, (1, 5), device=dev)
    fwd(ca, junk, torch.arange(10, 15, device=dev), 3)
    ca.clear_last_k_entries(5)
    ca.draft_mode = False
    nxt = ids[:, 10:11]
    oa = fwd(ca, nxt, torch.as_tensor([10], device=dev), R)
    ob = fwd(cb, nxt, torch.as_tensor([10], device=dev), R)
    drift = (oa.logits - ob.logits).abs().max().item()
    results["draft_rollback"] = drift
    assert drift == 0.0, f"draft rollback changed logits by {drift}"

    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=MODELS, default="huginn")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--r", type=int, default=8, help="recurrence used in tests (small=fast)")
    ap.add_argument("--checkpoint", required=True)
    args = ap.parse_args()
    ad = RavenAdapter(args.model, args.checkpoint, device=args.device)
    res = run(ad, args.r)
    for k, v in res.items():
        print(f"  {k}: {v}")
    print(f"ALL CACHE TESTS PASS ({args.model})")
