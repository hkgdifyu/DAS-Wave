"""Validate a set of paired timings and compute mean per-question speedups."""
import argparse
import csv
from collections import defaultdict
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import mean
from .protocol import INDICES, PAPER


def read_file(path):
    with path.open(encoding="utf-8") as f:
        if path.suffix == ".csv":
            yield from csv.DictReader(f)
        else:
            for line in f:
                r = json.loads(line)
                yield dict(backend=r["backend"], model=r["model"], task=r["task"],
                           baseline=r["baseline"], index=r["idx"], repeat=r["repeat"],
                           ar_ms=r["vanilla"]["ms"], ar_tokens=r["vanilla"]["n"],
                           wave_ms=r["wave"]["ms"], wave_tokens=r["wave"]["n"],
                           paired_speedup=r["speed"])


def summarize(rows, partial=False):
    groups = defaultdict(dict)
    for row in rows:
        group = (row["backend"], row["model"], row.get("task", "gsm8k"), row.get("baseline", "matched"))
        key = int(row["index"]), int(row["repeat"])
        if key in groups[group] or key[0] not in INDICES[group[2]] or key[1] < 0:
            raise ValueError(f"Duplicate or unexpected pair {group} {key}")
        numbers = [float(row[x]) for x in ("ar_tokens", "ar_ms", "wave_tokens", "wave_ms")]
        if not all(isfinite(x) and x > 0 for x in numbers):
            raise ValueError(f"Invalid measurement {key}")
        ar, wave = (1000*n/ms for n, ms in (numbers[:2], numbers[2:]))
        if not isclose(wave/ar, float(row["paired_speedup"]), rel_tol=1e-6):
            raise ValueError(f"Ratio disagrees with timings at {key}")
        groups[group][key] = (ar, wave, wave/ar)
    if not groups:
        raise ValueError("No rows")
    for (backend, model, task, base), pairs in sorted(groups.items()):
        reps = 3 if backend == "sglang" else 1
        expected = {(i, r) for i in INDICES[task] for r in range(reps)}
        if not partial and set(pairs) != expected:
            raise ValueError(f"{model}: expected all {len(expected)} pairs. Use --partial for subsets.")
        per_item = defaultdict(list)
        for (idx, rep), values in pairs.items():
            per_item[idx].append(values)
        by_item = [tuple(map(mean, zip(*v))) for v in per_item.values()]
        ar, wave, ratio = map(mean, zip(*by_item))
        ref = PAPER["models"][model].get(backend + "_" + task) if base == "matched" and set(pairs) == expected else None
        yield dict(backend=backend, model=model, task=task, baseline=base, prompts=len(by_item),
                   pairs=len(pairs), ar_tps=round(ar, 3), wave_tps=round(wave, 3),
                   speedup=round(ratio, 4), reference=ref,
                   delta_percent=round(100*(ratio/ref - 1), 2) if ref else None)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("files", type=Path, nargs="+")
    p.add_argument("--partial", action="store_true")
    args = p.parse_args()
    rows = (row for path in args.files for row in read_file(path))
    for group in summarize(rows, args.partial):
        print(json.dumps(group))


if __name__ == "__main__":
    main()
