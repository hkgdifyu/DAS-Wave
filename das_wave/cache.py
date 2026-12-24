"""Contiguous K/V storage for single-request AR and DAS-Wave.

The main cache has a slot for every prelude, recurrent and coda layer.
A second buffer holding the latest K/V per recurrent layer supplies the verified
prefix when drafting. Each shallow pass overwrites only the current window.
"""
from __future__ import annotations

import torch


def make_das_cache_class(base_cls):
    """Subclass the model's own HuginnDynamicCache so isinstance checks keep working."""

    class DASCache(base_cls):  # type: ignore[valid-type,misc]
        def __init__(self, *, n_prelude: int, n_core: int, n_coda: int, r_max: int,
                     max_seq_len: int, n_kv_heads: int, head_dim: int,
                     dtype: torch.dtype, device, lookup_strategy: str = "full") -> None:
            try:
                super().__init__(lookup_strategy=lookup_strategy)
            except TypeError:
                super().__init__()
            self.n_prelude, self.n_core, self.n_coda = n_prelude, n_core, n_coda
            self.r_max = r_max
            self.max_seq_len = max_seq_len
            self._core_slots = n_core * r_max
            self._n_slots = n_prelude + self._core_slots + n_coda
            self._coda_base = n_prelude + self._core_slots

            shape = (self._n_slots, 1, n_kv_heads, max_seq_len, head_dim)
            self.K = torch.zeros(shape, dtype=dtype, device=device)
            self.V = torch.zeros(shape, dtype=dtype, device=device)
            # Track the deepest available K/V for each core layer.
            dshape = (n_core, 1, n_kv_heads, max_seq_len, head_dim)
            self.Kd = torch.zeros(dshape, dtype=dtype, device=device)
            self.Vd = torch.zeros(dshape, dtype=dtype, device=device)
            self.key_cache = {}    # neutralize base-class dicts
            self.value_cache = {}
            self._seen_tokens = 0
            self.committed_len = 0
            self.draft_mode = False

        def _slot(self, step_idx: int) -> int:
            if step_idx >= 0:
                if step_idx >= self._coda_base:
                    raise IndexError(f"step_idx={step_idx} exceeds r_max={self.r_max}")
                return step_idx
            return self._coda_base + (-step_idx - 1)

        def _phase(self, step_idx: int) -> int:
            if step_idx < self.n_prelude or step_idx >= self._coda_base:
                return -1
            return (step_idx - self.n_prelude) % self.n_core

        def update(self, key_states, value_states, step_idx_tensor, lookup_strategy=None):
            step_idx = int(step_idx_tensor)
            n_new = key_states.shape[-2]
            if step_idx == 0:
                self._seen_tokens += n_new
            seen = self._seen_tokens
            start = seen - n_new
            if seen > self.max_seq_len:
                raise IndexError(f"seen={seen} > max_seq_len={self.max_seq_len}")

            slot = self._slot(step_idx)
            self.K[slot, :, :, start:seen, :] = key_states
            self.V[slot, :, :, start:seen, :] = value_states
            phase = self._phase(step_idx)
            if phase >= 0:
                self.Kd[phase, :, :, start:seen, :] = key_states
                self.Vd[phase, :, :, start:seen, :] = value_states
                if self.draft_mode:
                    return self.Kd[phase, :, :, :seen, :], self.Vd[phase, :, :, :seen, :]
            return self.K[slot, :, :, :seen, :], self.V[slot, :, :, :seen, :]

        def clear_last_k_entries(self, k: int = 0):
            assert 0 <= k <= self._seen_tokens
            self._seen_tokens -= k
            self.committed_len = min(self._seen_tokens, self.committed_len)

        def commit(self):
            """Mark everything currently in the cache as verified/committed."""
            self.committed_len = self._seen_tokens

        def reset(self):
            self._seen_tokens = 0
            self.committed_len = 0

        def get_seq_length(self, step_idx: int = 0) -> int:
            return self._seen_tokens

        def get_memory_usage(self) -> float:
            n = self.K.nelement() + self.V.nelement()
            n += self.Kd.nelement() + self.Vd.nelement()
            return n * self.K.element_size() / (1024 * 1024)

    return DASCache


def build_cache(model, max_seq_len: int, r_max: int | None = None,
                dtype: torch.dtype | None = None):
    mod = type(model).__module__
    base_cls = __import__(mod, fromlist=["HuginnDynamicCache"]).HuginnDynamicCache
    cls = make_das_cache_class(base_cls)
    cfg = model.config
    n_heads = getattr(cfg, "num_attention_heads", None) or cfg.n_heads
    head_dim = getattr(cfg, "head_dim", None) or int(cfg.n_embd) // int(n_heads)
    return cls(
        n_prelude=int(cfg.n_layers_in_prelude),
        n_core=int(cfg.n_layers_in_recurrent_block),
        n_coda=int(cfg.n_layers_in_coda),
        r_max=int(r_max if r_max is not None else cfg.mean_recurrence),
        max_seq_len=max_seq_len,
        n_kv_heads=int(cfg.num_key_value_heads),
        head_dim=int(head_dim),
        dtype=dtype or next(model.parameters()).dtype,
        device=next(model.parameters()).device,
    )
