"""Isolated exact-width EXTEND graphs for the pinned Triton backend.

Keeps native ModelRunner scheduling/metadata preparation, allocation, full target
and KV pools. Only model.forward GPU work is captured. Live input positions,
cache locations, prefix indptr/indices and carried hidden states are copied to
persistent per-shape graph buffers. Native AR decode graphs stay enabled.
"""

import copy
import time
import types
import torch


class DASExtendGraphs:
    def __init__(self, adapter, max_width=32):
        self.adapter = adapter
        self.runner = adapter.runner
        self.model = adapter.model
        self.original = self.model.forward
        self.entries = {}
        self.max_width = max_width
        self.enabled = True
        self.counts = dict(captures=0, replays=0, eager=0, capture_wall_seconds=0.0)
        self.max_context = self.runner.model_config.context_len
        assert self.runner.tp_size == 1
        assert self.runner.server_args.attention_backend == "triton"
        backend = self.runner.attn_backend
        assert getattr(backend, "sliding_window_size", None) in (None, -1, 0)
        assert not getattr(backend, "use_sliding_window_kv_pool", False)

        def forward(
            model, input_ids, positions, forward_batch, input_embeds=None, **kwargs
        ):
            return self.forward(
                input_ids, positions, forward_batch, input_embeds, kwargs
            )

        self.model.forward = types.MethodType(forward, self.model)

    def _key(self, ids, fb, context, input_embeds, kwargs):
        if not self.enabled:
            return None
        width = ids.numel()
        if (
            context is None
            or not context.get("all_logits")
            or not fb.forward_mode.is_extend()
            or fb.batch_size != 1
            or width < 2
            or width > self.max_width
            or input_embeds is not None
            or kwargs
        ):
            return None
        # A prompt prefill has different logit selection and must stay native.
        prefix = fb.extend_prefix_lens_cpu
        if prefix is None or len(prefix) != 1 or prefix[0] <= 0:
            return None
        return (
            width,
            context["draft"],
            int(context["steps"]),
            context.get("hidden") is None,
        )

    def _new(self, ids, positions, fb, context):
        static = copy.copy(fb)
        tensors = {}
        for name, value in vars(fb).items():
            if isinstance(value, torch.Tensor):
                # GPU tensors are graph inputs. CPU mirrors are only inspected
                # during capture; supported widths stay fixed within each key.
                cloned = value.clone()
                setattr(static, name, cloned)
                if value.is_cuda:
                    tensors[name] = cloned
        # Ensure the positional arguments alias the same persistent FB inputs.
        static.input_ids = ids.clone()
        static.positions = positions.clone()
        tensors["input_ids"] = static.input_ids
        tensors["positions"] = static.positions
        metadata = copy.copy(self.runner.attn_backend.forward_metadata)
        metadata_tensors = {}
        for name, value in vars(metadata).items():
            if isinstance(value, torch.Tensor):
                if name == "kv_indices":
                    assert value.ndim == 1 and value.numel() <= self.max_context
                    cloned = torch.empty(
                        self.max_context, dtype=value.dtype, device=value.device
                    )
                    cloned[: value.numel()].copy_(value)
                else:
                    cloned = value.clone()
                setattr(metadata, name, cloned)
                metadata_tensors[name] = cloned
        assert metadata.custom_mask is None and metadata.mask_indptr is None
        graph_context = dict(context)
        if context.get("hidden") is not None:
            graph_context["hidden"] = context["hidden"].clone()
        return dict(
            batch=static,
            tensors=tensors,
            metadata=metadata,
            metadata_tensors=metadata_tensors,
            context=graph_context,
        )

    def _copy(self, entry, ids, positions, fb, context, live_metadata):
        for name, destination in entry["tensors"].items():
            source = (
                ids
                if name == "input_ids"
                else positions
                if name == "positions"
                else getattr(fb, name)
            )
            assert (
                isinstance(source, torch.Tensor)
                and source.shape == destination.shape
                and source.dtype == destination.dtype
            ), name
            destination.copy_(source)
        # No Python-captured max-length value may change between replays.
        assert (
            entry["metadata"].max_extend_len
            == live_metadata.max_extend_len
            == ids.numel()
        )
        for name, destination in entry["metadata_tensors"].items():
            source = getattr(live_metadata, name)
            assert (
                isinstance(source, torch.Tensor) and source.dtype == destination.dtype
            ), name
            if name == "kv_indices":
                assert source.numel() <= destination.numel()
                destination[: source.numel()].copy_(source)
            else:
                assert source.shape == destination.shape, name
                destination.copy_(source)
        hidden = context.get("hidden")
        if hidden is not None:
            assert hidden.shape == entry["context"]["hidden"].shape
            entry["context"]["hidden"].copy_(hidden)

    def forward(self, ids, positions, fb, input_embeds, kwargs):
        context = self.model.das_context
        key = self._key(ids, fb, context, input_embeds, kwargs)
        if key is None:
            self.counts["eager"] += 1
            return self.original(
                ids, positions, fb, input_embeds=input_embeds, **kwargs
            )
        backend = self.runner.attn_backend
        live_metadata = backend.forward_metadata
        entry = self.entries.get(key)
        if entry is None:
            started = time.perf_counter()
            entry = self._new(ids, positions, fb, context)
            stream = torch.cuda.Stream(device=ids.device)
            stream.wait_stream(torch.cuda.current_stream(ids.device))
            backend.forward_metadata = entry["metadata"]
            self.model.das_context = entry["context"]
            try:
                with torch.cuda.stream(stream):
                    for _ in range(2):
                        self.original(
                            entry["batch"].input_ids,
                            entry["batch"].positions,
                            entry["batch"],
                        )
                stream.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    output = self.original(
                        entry["batch"].input_ids,
                        entry["batch"].positions,
                        entry["batch"],
                    )
                entry.update(
                    graph=graph,
                    output=output,
                    raw_hidden=self.model.das_last_raw_hidden
                    if context["draft"]
                    else None,
                )
            finally:
                backend.forward_metadata = live_metadata
                self.model.das_context = context
            torch.cuda.current_stream(ids.device).wait_stream(stream)
            self.entries[key] = entry
            self.counts["captures"] += 1
            self.counts["capture_wall_seconds"] += time.perf_counter() - started
        else:
            self._copy(entry, ids, positions, fb, context, live_metadata)
        entry["graph"].replay()
        self.counts["replays"] += 1
        if context["draft"]:
            self.model.das_last_raw_hidden = entry["raw_hidden"]
        return entry["output"]

    def close(self):
        self.model.forward = self.original
        self.entries.clear()
