"""Compare decoding modes on identical tokenized prompts."""
import argparse
import json
import time
from pathlib import Path

import torch

from . import MODELS, generate, load_model


def summarize_run(rows):
    """Pair results for one prompt and repeat, independent of run order."""
    ar, wave = rows.get("vanilla"), rows.get("wave")
    if ar and wave:
        same = ar["token_ids"] == wave["token_ids"]
        wave["match"] = same
        wave["speedup"] = wave["tokens_per_second"] / ar["tokens_per_second"]
    if ar:
        ar["match"] = True

    labels = {"vanilla": "AR", "wave": "DAS-Wave"}
    lines = []
    if ar and wave and wave["match"]:
        lines.append(f'Output: {ar["text"].strip()}')
    else:
        for name, row in rows.items():
            lines.append(f'{labels[name]} output: {row["text"].strip()}')
    for name, row in rows.items():
        lines.append(f'{labels[name]:<10} {row["tokens_per_second"]:8.2f} tok/s'
                     f'    {row["emitted"]} tokens in {row["seconds"]:.3f} s')
    if ar and wave:
        lines.append(f'Speedup: {wave["speedup"]:.2f}x (DAS-Wave / AR throughput)')
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=MODELS, default=MODELS[0])
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--modes", nargs="+", default=["vanilla", "wave"],
                   choices=["vanilla", "wave"])
    p.add_argument("--prompt", default="What is 12 plus 7?")
    p.add_argument("--prompts", type=Path, help="UTF-8 text, one prompt per line")
    p.add_argument("--raw", action="store_true")
    p.add_argument("--output", type=Path, help="New JSONL file; includes generated token IDs")
    p.add_argument("--json", action="store_true", help="Print JSONL instead of the summary")
    p.add_argument("--check", action="store_true", help="Compare against greedy token IDs")
    p.add_argument("--max-new-tokens", type=int, default=32)
    p.add_argument("--warmup", type=int, default=1, help="Untimed runs per mode and prompt (default 1)")
    p.add_argument("--repeat", type=int, default=1)
    a = p.parse_args()
    if not a.checkpoint.is_dir() or a.repeat < 1 or a.warmup < 0 or a.max_new_tokens < 1:
        p.error("Provide a local checkpoint directory and valid timing and token budgets")
    prompts = a.prompts.read_text(encoding="utf-8").splitlines() if a.prompts else [a.prompt]
    if not prompts or any(not x.strip() for x in prompts):
        p.error("Expected nonempty prompts")
    torch.cuda.set_device(a.device)
    torch.manual_seed(0)
    ad = load_model(a.model, a.checkpoint, a.device)
    modes = list(dict.fromkeys((["vanilla"] if a.check else []) + a.modes))
    failed = False
    out = a.output.open("x", encoding="utf-8") if a.output else None
    try:
        for index, prompt in enumerate(prompts):
            ids = ad.encode(prompt if a.raw else ad.format_prompt(prompt))
            for iteration in range(-a.warmup, a.repeat):
                rows = {}
                for name in modes:
                    kw = {"mode": name}
                    if name == "wave":
                        kw.update(gamma=8, jacobi_steps=2, jacobi_rounds=8)
                    torch.cuda.synchronize()
                    start = time.perf_counter()
                    seq, st = generate(ad, ids, a.max_new_tokens, **kw)
                    torch.cuda.synchronize()
                    seconds = time.perf_counter() - start
                    if iteration < 0:
                        continue
                    tokens = seq[0, ids.shape[1]:].tolist()
                    rows[name] = dict(
                        model=a.model, mode=name, prompt_index=index, repeat=iteration,
                        token_ids=tokens, text=ad.tok.decode(tokens), match=None,
                        seconds=seconds, tokens_per_second=len(tokens) / seconds,
                        blocks=st.blocks, commit_lengths=st.accept_hist,
                        emitted=len(tokens), config=kw,
                    )
                if iteration < 0:
                    continue
                summary = summarize_run(rows)
                if a.check and "wave" in rows and not rows["wave"]["match"]:
                    failed = True
                if not a.json:
                    if len(prompts) > 1 or a.repeat > 1:
                        print(f"Prompt {index + 1}, run {iteration + 1}")
                    print(summary, flush=True)
                if a.json or out:
                    for row in rows.values():
                        line = json.dumps(row, ensure_ascii=False)
                        if a.json:
                            print(line, flush=True)
                        if out:
                            print(line, file=out, flush=True)
    finally:
        if out:
            out.close()
    if failed:
        raise SystemExit("Token mismatch. Use --json to inspect token IDs.")


if __name__ == "__main__":
    main()
