"""Compare the resolved environment configs of two registered tasks, field by field.

Use it to show that a change to how a task is configured (a config class folded into another, a default moved) left
every value as it was. Each task is named as <module>:<gymnasium id>; the module is imported first so that it
registers its tasks:

    /isaac-sim/python.sh scripts/tools/compare_cfgs.py \\
        MARL_mav_carry_ext.tasks:Isaac-castor-s500-px4-payload-decentralized-hovering-v0 \\
        castor_training:Castor-S500-PX4-Hover-v0

Prints the fields only one config has, and every value that differs. Exits 1 if a field both have differs.
"""
import argparse
import os
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
parser.add_argument("a", help="<module>:<task id>")
parser.add_argument("b", help="<module>:<task id>")
args = parser.parse_args()
simulation_app = AppLauncher(headless=True).app

import importlib  # noqa: E402

from isaaclab_tasks.utils import load_cfg_from_registry  # noqa: E402


def flat(d, prefix=""):
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict) and v:
            out.update(flat(v, key + "."))
        else:
            out[key] = v
    return out


def resolved(spec: str) -> dict:
    module, task = spec.rsplit(":", 1)
    importlib.import_module(module)
    return flat(load_cfg_from_registry(task, "env_cfg_entry_point").to_dict())


def main() -> int:
    a, b = resolved(args.a), resolved(args.b)
    only_a, only_b = sorted(set(a) - set(b)), sorted(set(b) - set(a))
    differ = [k for k in sorted(set(a) & set(b)) if a[k] != b[k]]
    for k in only_a:
        print(f"  only in A: {k} = {a[k]!r}")
    for k in only_b:
        print(f"  only in B: {k} = {b[k]!r}")
    for k in differ:
        print(f"  differs: {k}: {a[k]!r} -> {b[k]!r}")
    print(f"{len(set(a) & set(b))} fields in both, {len(differ)} differ; {len(only_a)} only in A, {len(only_b)} only in B")
    return 1 if differ else 0


if __name__ == "__main__":
    try:
        code = main()
    except Exception:  # Kit swallows uncaught exceptions and still exits 0, and can hang closing after one
        import traceback

        traceback.print_exc()
        sys.stdout.flush()
        os._exit(1)
    sys.stdout.flush()
    simulation_app.close()
    sys.exit(code)
