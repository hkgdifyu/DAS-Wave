"""Shared PyTorch adapter for Huginn and recurrent TinyLlama, Llama 3.2 and OLMo 2."""
from __future__ import annotations

import torch

from .cache import build_cache


def _patch_transformers_compat(model):
    """Known transformers-4.57 issues in checkpoint modeling files.

    1. _get_initial_cache_position signature change (old 2-arg call sites);
    2. mutable-default model_kwargs in _prep_generate_args → stale cache_position
       silently reused on the second generate call.
    Both idempotent; harmless on already-correct checkpoints.
    """
    if getattr(model, "_das_patched", False):
        return model
    if hasattr(model, "_get_initial_cache_position"):
        orig = model._get_initial_cache_position

        def shim(*a, **kw):
            if len(a) == 2 and torch.is_tensor(a[0]):
                ids, mk = a
                return orig(ids.shape[1], ids.device, mk)
            return orig(*a, **kw)

        model._get_initial_cache_position = shim
    if hasattr(model, "_prep_generate_args"):
        orig_prep = model._prep_generate_args

        def prep_shim(input_ids, generation_config=None, cache_lookup_strategy="full",
                      model_kwargs=None):
            return orig_prep(input_ids, generation_config, cache_lookup_strategy,
                             {} if model_kwargs is None else model_kwargs)

        model._prep_generate_args = prep_shim
    model._das_patched = True
    return model


def _install_raw_capture(model):
    """Stash the PRE-readout recurrent state after each iterate_forward.

    Checkpoint modeling files DIFFER here: Huginn's iterate_forward returns
    ln_f(x) (raw x is what input_states consume — norm mismatch if fed back),
    while Retrofitting-Recurrence checkpoints return x directly (no ln_f).
    We inspect the original source to follow each checkpoint's own semantics;
    a hard assert at install time catches any third variant. Idempotent.
    """
    import inspect
    import types

    if getattr(model, "_raw_capture_installed", False):
        return model

    src = inspect.getsource(model.iterate_forward)
    if "return self.transformer.ln_f(x)" in src:
        apply_lnf = True
    elif "return x," in src:
        apply_lnf = False
    else:
        raise RuntimeError("unknown iterate_forward return convention:\n" + src[-400:])

    def _iterate_forward_capture(self, input_embeds, input_states, freqs_cis, block_idx,
                                 mask, past_key_values=None, num_steps=None,
                                 init_scale=1.0):
        x = xk = (self.initialize_state(input_embeds, scale=init_scale)
                  if input_states is None else input_states.clone())
        if num_steps is None:
            n_ng, n_g = self.randomized_iteration_sampler()
        elif hasattr(num_steps, "__len__") and len(num_steps) > 1:
            n_ng, n_g = num_steps
        else:
            n_ng, n_g = num_steps, torch.tensor(0) if not x.is_meta else 0
        with torch.no_grad():
            for s in range(n_ng):
                xk = x
                x, block_idx = self.core_block_forward(
                    xk, input_embeds, freqs_cis, mask, past_key_values, block_idx, s)
        for s in range(n_g):
            xk = x
            x, block_idx = self.core_block_forward(
                xk, input_embeds, freqs_cis, mask, past_key_values, block_idx, n_ng + s)
        self._last_raw_latents = x.detach()
        out = self.transformer.ln_f(x) if apply_lnf else x
        return out, n_ng, n_g, xk.detach(), block_idx

    model._orig_iterate_forward = model.iterate_forward
    model.iterate_forward = types.MethodType(_iterate_forward_capture, model)
    model._raw_capture_installed = True
    model._last_raw_latents = None
    return model


class RavenAdapter:
    def __init__(self, name: str, checkpoint: str, device: str = "cuda:0", dtype=torch.bfloat16):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.name = name
        self.path = str(checkpoint)
        self.device = device
        self.dtype = dtype
        self.tok = AutoTokenizer.from_pretrained(self.path)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.path, trust_remote_code=True, dtype=dtype, low_cpu_mem_usage=True
        ).to(device)
        self.model.eval()
        _patch_transformers_compat(self.model)
        _install_raw_capture(self.model)

        cfg = self.model.config
        self.n_prelude = int(cfg.n_layers_in_prelude)
        self.n_core = int(cfg.n_layers_in_recurrent_block)
        self.n_coda = int(cfg.n_layers_in_coda)
        self.R = int(cfg.mean_recurrence)
        # generation ids from TOKENIZER, never from config (stale Huginn values)
        self.eos_id = self.tok.eos_token_id
        self.bos_id = self.tok.bos_token_id
        self.has_chat = getattr(self.tok, "chat_template", None) is not None

    # ---------------- prompts ----------------
    def format_prompt(self, question: str, kind: str = "qa") -> str:
        """kind: qa (math), solution (MATH), code (HumanEval-style raw prompt)."""
        if self.has_chat:
            msg = [{"role": "system", "content": "You are a helpful assistant."},
                   {"role": "user", "content": question.strip()}]
            return self.tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
        if kind == "qa":
            return f"Question: {question.strip()}\nAnswer:"
        if kind == "solution":
            return f"Problem: {question.strip()}\nSolution:"
        return question  # code prompts are used verbatim

    def encode(self, prompt: str) -> torch.Tensor:
        bos = self.tok.bos_token or ""
        chat = bool(bos) and prompt.startswith(bos)
        return self.tok(prompt, return_tensors="pt",
                        add_special_tokens=not chat).input_ids.to(self.device)

    # ---------------- forward ----------------
    def new_cache(self, max_seq_len: int, r_max: int | None = None):
        return build_cache(self.model, max_seq_len, r_max=r_max)

    @torch.no_grad()
    def forward(self, ids, cache=None, cache_position=None, num_steps: int | None = None,
                input_states=None, init_scale: float = 0.0):
        kw = dict(input_ids=ids, init_scale=init_scale)
        if num_steps is not None:
            kw["num_steps"] = int(num_steps)  # must be python int (len() is called on it)
        if cache is not None:
            kw.update(past_key_values=cache, use_cache=True, cache_position=cache_position)
        if input_states is not None:
            kw["input_states"] = input_states
        return self.model(**kw)
