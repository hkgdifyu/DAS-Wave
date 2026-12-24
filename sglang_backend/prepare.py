"""Create a patched private copy of the pinned upstream runtime from local git."""

import argparse
from pathlib import Path
import shutil
import subprocess

PIN = "f32fcb6e23b281fe526a99b43bab1f31f4f0fb82"


def prepare(repo, target):
    here = Path(__file__).resolve().parent
    git = ["git", "-C", str(repo)]
    rev = subprocess.check_output(git + ["rev-parse", "HEAD"], text=True).strip()
    if rev != PIN:
        raise SystemExit(f"Expected LoopSpec revision {PIN}, got {rev}")
    target.mkdir(parents=True, exist_ok=False)
    archive = subprocess.check_output(git + ["archive", PIN, "sglang_recurrent"])
    subprocess.run(["tar", "-xf", "-", "-C", str(target)], input=archive, check=True)
    subprocess.run(
        ["patch", "--batch", "--fuzz=0", "-p1", "-i", str(here / "changes.patch")],
        check=True,
        cwd=target,
    )
    shutil.copyfile(here / "huginn.py", target / "sglang_recurrent/modeling/huginn.py")
    print("Runtime ready:", target.resolve())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("repo", type=Path)
    p.add_argument("target", type=Path)
    args = p.parse_args()
    prepare(args.repo, args.target)
