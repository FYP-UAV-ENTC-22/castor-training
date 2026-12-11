"""Compare the TensorBoard scalars of two training runs, step by step.

Two runs of the same task with the same seed and settings give the same curves if the environment and the trainer
are the same. Use it to show that a change to castor-training (or the port from the MARL extension) kept training
unchanged:

    /isaac-sim/python.sh scripts/tools/compare_runs.py logs/skrl/<experiment>/<run A> <path to run B>

Every tag both runs logged is compared at the steps both logged, except wall-clock tags ("Performance / ...": collection
and learning time, FPS), which never repeat. The tool prints the largest difference per tag and exits 1 if a tag
differs by more than --atol (default 0: exactly equal), or if the runs share no tags.
"""
import argparse
import sys
from pathlib import Path


def scalars(run: Path) -> dict[str, dict[int, float]]:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    acc = EventAccumulator(str(run), size_guidance={"scalars": 0})
    acc.Reload()
    return {tag: {e.step: e.value for e in acc.Scalars(tag)} for tag in acc.Tags()["scalars"]}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("a", type=Path, help="run directory (holds the events file, or a subfolder does)")
    parser.add_argument("b", type=Path)
    parser.add_argument("--atol", type=float, default=0.0, help="largest difference counted as equal")
    parser.add_argument("--timing", action="store_true", help="compare the wall-clock tags too")
    args = parser.parse_args()

    a, b = scalars(args.a), scalars(args.b)
    tags = sorted(t for t in set(a) & set(b) if args.timing or not t.startswith("Performance /"))
    if not tags:
        print(f"no tags in common ({len(a)} in A, {len(b)} in B)")
        return 1
    only = sorted(set(a) ^ set(b))
    worst, bad = 0.0, 0
    for tag in tags:
        steps = sorted(set(a[tag]) & set(b[tag]))
        if not steps:
            print(f"  {tag}: no steps in common")
            bad += 1
            continue
        diff = max(abs(a[tag][s] - b[tag][s]) for s in steps)
        worst = max(worst, diff)
        if diff > args.atol:
            bad += 1
            print(f"  {tag}: differs by up to {diff:.6g} over {len(steps)} steps")
    print(
        f"{len(tags)} tags compared, {bad} differ; largest difference {worst:.6g}"
        + (f"; {len(only)} tags in only one run: {', '.join(only[:5])}{' ...' if len(only) > 5 else ''}" if only else "")
    )
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
