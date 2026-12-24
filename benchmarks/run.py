"""Run matched AR / DAS-Wave with the paper's frozen prompt indices."""
import argparse
import json
import os
from pathlib import Path
import statistics
import time

import torch

from das_wave import generate, load_model
from .protocol import PAPER, INDICES, data, prompt, stopping, wave


def parse():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=PAPER["models"], required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--task", choices=PAPER["tasks"], default="gsm8k")
    p.add_argument("--backend", choices=["torch", "sglang"], default="torch")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--limit", type=int, choices=range(1, 41), default=40)
    p.add_argument("--repeat", type=int)
    p.add_argument("--shard", type=int, default=0, help="Zero-based worker index")
    p.add_argument("--shards", type=int, default=1)
    a = p.parse_args()
    if not a.checkpoint.is_dir() or not a.data.is_file() or a.output.exists():
        p.error("Supply a checkpoint directory, a data file and a new output path")
    if a.backend == "sglang" and a.task != "gsm8k":
        p.error("Native SGLang protocol requires GSM8K")
    if a.repeat is None:
        a.repeat = 3 if a.backend == "sglang" else 1
    if not 0 <= a.shard < a.shards <= a.limit:
        p.error("Require 0 <= shard < shards <= limit")
    if a.repeat < 1:
        p.error("repeat must be positive")
    return a


def make_model(a):
    if a.backend == "torch":
        return load_model(a.model, a.checkpoint)
    os.environ.setdefault("LOOPSPEC_DISABLE_TINYGEMM", "1")
    os.environ.setdefault("FLASHINFER_USE_CUDA_NORM", "1")
    torch.backends.cuda.enable_cudnn_sdp(False)
    from sglang_backend.adapter import load_native
    return load_native(a.model, a.checkpoint)


@torch.inference_mode()
def measure(ad, ids, cap, name, args, stop):
    native = args.backend == "sglang"
    options = wave(args.model) if name == "wave" else {"mode": "vanilla"}
    torch.cuda.synchronize()
    before, after = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    before.record()
    t = time.perf_counter()
    count = ad.graphs.counts["captures"] if native else 0
    try:
        if native:
            options["cache"] = ad.new_cache(ids.size(1) + cap + 256, r_max=32)
        out, stats = generate(ad, ids, cap, stop_fn=stop, **options)
        n = len(out[0, ids.size(1):].tolist()) if native else out.size(1) - ids.size(1)
    finally:
        if native and ad.active_cache is not None:
            ad.active_cache.close()
    after.record()
    torch.cuda.synchronize()
    ms = 1000 * (time.perf_counter() - t) if native else before.elapsed_time(after)
    result = dict(ms=ms, n=n, tps=1000*n/ms, blocks=stats.blocks)
    if native:
        result["new_graphs"] = ad.graphs.counts["captures"] - count
    return result


def run(args):
    indices = INDICES[args.task][:args.limit][args.shard::args.shards]
    rows = data(args.data)
    if max(indices) >= len(rows):
        raise ValueError("The split is too short. Supply the full test split in its original order.")
    ad = make_model(args)
    if ad.R != 32:
        raise ValueError("Paper configuration requires recurrence depth 32")
    cap = PAPER["tasks"][args.task]["cap"]
    stop = stopping(ad.tok, args.task)
    pairs = []
    warm = ad.encode(prompt(args.task, rows[0]))
    for name in ("vanilla", "wave"):
        measure(ad, warm, 16, name, args, None)
    info = dict(task=args.task, model=args.model, backend=args.backend, baseline="matched",
                cap=cap, schedule=wave(args.model), device=torch.cuda.get_device_name())
    with args.output.open("x", encoding="utf-8") as out:
        for rep in range(args.repeat):
            for i in indices:
                ids = ad.encode(prompt(args.task, rows[i]))
                result = dict(info, idx=i, repeat=rep, prompt=ids.size(1))
                for name in (("wave", "vanilla") if rep % 2 else ("vanilla", "wave")):
                    result[name] = measure(ad, ids, cap, name, args, stop)
                result["speed"] = result["wave"]["tps"] / result["vanilla"]["tps"]
                pairs.append(result["speed"])
                print(json.dumps(result), file=out, flush=True)
                print(f"{len(pairs)}/{len(indices)*args.repeat}  sample {i}  {pairs[-1]:.3f}x", flush=True)
    print(f"Mean paired throughput ratio {statistics.mean(pairs):.3f}x")


def main():
    args = parse()
    owns_group = args.backend == "sglang" and not torch.distributed.is_initialized()
    try:
        run(args)
    finally:
        if owns_group and torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
