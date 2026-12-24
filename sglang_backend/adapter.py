"""Single-request SGLang adapter for DAS-Wave.

Uses native ModelRunner, KV/request pools, shared recurrent weights and logical
KV layers. It is an isolated benchmark adapter, not continuous serving.
"""

import argparse
from array import array
import json
import os
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("USE_TF", "0")
import torch


def load_native(model, checkpoint):
    """Create an exclusive ModelRunner using a local, trusted checkpoint."""
    from .graphs import DASExtendGraphs
    from sglang_recurrent.integrations.flashinfer import install_linear_backend
    from sglang_recurrent.integrations.sglang import (
        install_sglang_config_compatibility,
        register_recurrent_models,
        use_recurrent_tokenizer_special_tokens,
    )
    from sglang.srt.server_args import ServerArgs, PortArgs
    from sglang.srt.layers.moe import initialize_moe_config
    from sglang.srt.layers.quantization.fp8_utils import initialize_fp8_gemm_config
    from sglang.srt.layers.quantization.fp4_utils import initialize_fp4_gemm_config
    from sglang import bench_one_batch as bench

    torch.set_num_threads(4)
    install_linear_backend(device=0)
    parser = argparse.ArgumentParser()
    ServerArgs.add_cli_args(parser)
    parser.set_defaults(
        trust_remote_code=True, tokenizer_backend="huggingface", tokenizer_mode="auto"
    )
    path = Path(__file__).parent / "configs" / (model + ".json")
    options = json.loads(path.read_text())
    options[1] = str(Path(checkpoint).resolve())
    parsed = parser.parse_args(options)
    parsed.model_config_parser = install_sglang_config_compatibility(
        "LoopedRecurrentServingModel"
    )
    register_recurrent_models()
    server = ServerArgs.from_cli_args(parsed)
    server.port = int(os.environ.get("DAS_PORT", "30608"))
    bench._set_envs_and_config(server)
    initialize_moe_config(server)
    initialize_fp8_gemm_config(server)
    initialize_fp4_gemm_config(server)
    ports = PortArgs.init_new(server)
    wrapped, tokenizer = bench.load_model(server, ports, gpu_id=0, tp_rank=0)
    runner = wrapped.torch_runner
    use_recurrent_tokenizer_special_tokens(runner.model_config, tokenizer)
    assert runner.model.recurrent_steps == 32
    expected = {"huginn": 132, "raven-tinyllama": 264}.get(model, 200)
    assert runner.model.end_layer == expected
    adapter = NativeAdapter(runner, tokenizer, bench)
    adapter.graphs = DASExtendGraphs(adapter, max_width=32)
    return adapter


class NativeCache:
    def __init__(self, adapter, max_seq_len, r_max):
        from sglang.srt.managers.schedule_batch import Req
        from sglang.srt.sampling.sampling_params import SamplingParams

        assert (
            r_max == adapter.R
            and max_seq_len <= adapter.runner.model_config.context_len
        )
        self.adapter = adapter
        self.max_seq_len = max_seq_len
        self.r_max = r_max
        self._seen_tokens = 0
        self.committed_len = 0
        self.draft_mode = False
        self.locations = torch.empty(0, dtype=torch.int64, device=adapter.device)
        self.history = []
        self.target_batch = None
        self.last_batch = None
        self.last_was_target = False
        self.closed = False
        params = SamplingParams(temperature=0, max_new_tokens=max_seq_len)
        params.normalize(adapter.tok)
        self.req = Req(
            rid="native-das-b1",
            origin_input_text="",
            origin_input_ids=array("q"),
            sampling_params=params,
        )

    def get_seq_length(self):
        return self._seen_tokens

    def clear_last_k_entries(self, count):
        assert not self.closed and 0 <= count <= self._seen_tokens
        if count:
            self.adapter.runner.token_to_kv_pool_allocator.free(self.locations[-count:])
            self.locations = self.locations[:-count]
            self._seen_tokens -= count
            self.history = self.history[: self._seen_tokens]
            self.req.kv_committed_len = self._seen_tokens
            self.req.kv_allocated_len = self._seen_tokens
            self.committed_len = min(self.committed_len, self._seen_tokens)

    @torch.inference_mode()
    def commit(self):
        assert self.last_was_target and self.last_batch is not None
        self.committed_len = self._seen_tokens
        self.target_batch = self.last_batch
        # A rejected verification suffix may have been discarded since forward.
        if int(self.target_batch.seq_lens_cpu[0]) != self._seen_tokens:
            self.target_batch.seq_lens.fill_(self._seen_tokens)
            self.target_batch.seq_lens_cpu.fill_(self._seen_tokens)
            self.target_batch.orig_seq_lens.fill_(self._seen_tokens)
            self.target_batch.seq_lens_sum = None
        self.req.kv_committed_len = self._seen_tokens
        self.req.kv_allocated_len = self._seen_tokens

    def close(self):
        if self.closed:
            return
        # This adapter exclusively owns one native runner/request at a time.
        # The native benchmark's own clear() uses these same pool resets.
        self.adapter.runner.req_to_token_pool.clear()
        self.adapter.runner.token_to_kv_pool_allocator.clear()
        self.adapter.model.das_context = None
        self.adapter.model.das_last_raw_hidden = None
        self.closed = True
        self.locations = torch.empty(0, dtype=torch.int64, device=self.adapter.device)
        if self.adapter.active_cache is self:
            self.adapter.active_cache = None


class NativeAdapter:
    def __init__(self, runner, tokenizer, bench):
        self.runner = runner
        self.model = runner.model
        self.tok = tokenizer
        self.bench = bench
        self.R = runner.model.recurrent_steps
        self.device = torch.device(runner.device)
        self.eos_id = tokenizer.eos_token_id
        self.bos_id = tokenizer.bos_token_id
        self.active_cache = None
        self._last_raw_latents = None

    def encode(self, prompt):
        bos = self.tok.bos_token or ""
        return self.tok(
            prompt,
            return_tensors="pt",
            add_special_tokens=not (bool(bos) and prompt.startswith(bos)),
        ).input_ids.to(self.device)

    def new_cache(self, max_seq_len, r_max=None):
        if self.active_cache is not None:
            self.active_cache.close()
        self.runner.req_to_token_pool.clear()
        self.runner.token_to_kv_pool_allocator.clear()
        self.active_cache = NativeCache(self, max_seq_len, r_max or self.R)
        return self.active_cache

    @torch.inference_mode()
    def forward(
        self,
        ids,
        cache=None,
        cache_position=None,
        num_steps=None,
        input_states=None,
        init_scale=0.0,
    ):
        from sglang.srt.managers.schedule_batch import ScheduleBatch
        from sglang.srt.model_executor.forward_batch_info import ForwardBatch
        from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

        assert cache is self.active_cache and not cache.closed and ids.shape[0] == 1
        assert init_scale == 0.0 and (cache.draft_mode or int(num_steps) == self.R)
        before = cache.get_seq_length()
        width = ids.shape[1]
        assert not cache.draft_mode or before == cache.committed_len
        assert before + width <= cache.max_seq_len
        use_decode = (
            not cache.draft_mode
            and width == 1
            and cache.target_batch is not None
            and int(cache.target_batch.seq_lens_cpu[0]) == before
        )
        incoming = None
        if use_decode:
            batch = cache.target_batch
            batch.input_ids = ids.reshape(-1).to(torch.int64)
            batch.prepare_for_decode()
        else:
            # Shape-only host staging after prompt initialization. Actual
            # model tokens are supplied directly on GPU below. Radix caching,
            # penalties, logprobs and native sampling are disabled here.
            incoming = ids[0].tolist() if before == 0 else [0] * width
            cache.req.full_untruncated_fill_ids = array(
                "q", cache.history[:before] + incoming
            )
            if before == 0:
                cache.req.origin_input_ids = array("q", incoming)
            cache.req.fill_len = before + width
            cache.req.prefix_indices = cache.locations
            cache.req.logprob_start_len = -1
            cache.req.kv_committed_len = before
            cache.req.kv_allocated_len = before
            cache.req.set_extend_input_len(width)
            tree = self.bench.TreeCacheNamespace(
                page_size=self.runner.server_args.page_size,
                device=self.runner.device,
                token_to_kv_pool_allocator=self.runner.token_to_kv_pool_allocator,
            )
            batch = ScheduleBatch.init_new(
                reqs=[cache.req],
                req_to_token_pool=self.runner.req_to_token_pool,
                token_to_kv_pool_allocator=self.runner.token_to_kv_pool_allocator,
                tree_cache=tree,
                model_config=self.runner.model_config,
                enable_overlap=False,
                spec_algorithm=SpeculativeAlgorithm.NONE,
            )
            batch.prepare_for_extend()
        self.bench._maybe_prepare_mlp_sync_batch(batch, self.runner)
        if (
            batch.input_ids is None
            and getattr(batch, "prefill_input_ids_cpu", None) is not None
        ):
            batch.input_ids = batch.prefill_input_ids_cpu.to(
                batch.device, non_blocking=True
            )
            batch.prefill_input_ids_cpu = None
        assert self.runner.server_args.disable_radix_cache, (
            "GPU-ID routing is scoped to direct uncached benchmarking"
        )
        assert not batch.return_logprob, (
            "Shape-only host token mirrors cannot serve prompt logprobs"
        )
        # Overwrite host staging before ForwardBatch creation: metadata-only
        # placeholders never enter embeddings, verification or token output.
        batch.input_ids = ids.reshape(-1).to(torch.int64)
        batch.prefill_input_ids_cpu = None
        fb = ForwardBatch.init_new(batch, self.runner)
        context = dict(
            draft=cache.draft_mode,
            steps=int(num_steps),
            hidden=None if input_states is None else input_states[0],
            all_logits=cache.draft_mode or (before > 0 and width > 1),
        )
        self.model.das_context = context
        try:
            output = self.runner.forward(fb).logits_output
        finally:
            self.model.das_context = None
        if cache.draft_mode:
            self._last_raw_latents = self.model.das_last_raw_hidden.unsqueeze(0)
        cache.locations = torch.cat((cache.locations, batch.out_cache_loc))
        cache._seen_tokens = before + width
        # Host mirror stores prompt IDs and shape-only generated placeholders;
        # the model input always came from the actual GPU tensor above.
        cache.history = cache.history[:before] + (
            incoming if incoming is not None else [0] * width
        )
        cache.last_batch = batch
        cache.last_was_target = not cache.draft_mode
        logits = output.next_token_logits
        assert logits.shape[0] in (1, width)
        return SimpleNamespace(logits=logits.unsqueeze(0))
