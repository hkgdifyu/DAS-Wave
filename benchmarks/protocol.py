"""Frozen prompt order, templates and natural stopping rules."""
import json
from pathlib import Path

ROOT = Path(__file__).parent / "config"


def config(key):
    return json.loads((ROOT / (key + ".json")).read_text(encoding="utf-8"))


PAPER = config("paper")
INDICES = config("indices")


def wave(model):
    return dict(PAPER["wave"], jacobi_steps=PAPER["models"][model]["steps"])


def data(path):
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq
        return pq.read_table(path).to_pylist()
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    raise ValueError("Expected an unaltered test split in Parquet or JSONL")


def prompt(task, row):
    if task == "gsm8k":
        demos = "\n\n".join(f"Q: {q}\n\nA: Let's think step by step. {a}" for q, a in config(task))
        return f"{demos}\n\nQ: {row['question']}\n\nA: Let's think step by step."
    if task == "math500":
        demos = "\n\n".join(f"Problem:\n{q}\n\nSolution:\n{a}" for q, a in config(task))
        return f"{demos}\n\nProblem:\n{row['problem']}\n\nSolution:\n"
    if task == "humaneval":
        return row["prompt"]
    if task == "mbpp":
        tests = "\n".join(row["test_list"])
        return f'"""\n{row["prompt"].strip()}\nYour code should pass these tests:\n{tests}\n"""\n'
    raise ValueError(task)


def stopping(tok, task):
    markers = PAPER["tasks"][task]["stops"]

    def stop(ids):
        text = tok.decode(ids, skip_special_tokens=False)
        start = 0
        if task == "mbpp":
            anchor = text.find("def ")
            if anchor < 0:
                return None
            start = anchor + 4
        hits = [text.find(marker, start) for marker in markers]
        cut = min((i for i in hits if i >= 0), default=None)
        if cut is None:
            return None
        for n in range(1, len(ids) + 1):
            if len(tok.decode(ids[:n], skip_special_tokens=False)) >= cut:
                return n
        return len(ids)
    return stop
