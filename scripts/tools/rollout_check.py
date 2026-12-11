"""Record a short, scripted rollout of a task, to show that two code bases give the same environment.

The actions are a fixed function of the step number and the agent (no policy, no randomness of their own), so two
runs with the same seed see the same inputs. Saved per step: every agent's observation and reward, and the done
flags.

    /isaac-sim/python.sh scripts/tools/rollout_check.py --task Castor-S500-PX4-Hover-v0 --out /tmp/castor.npz
    /isaac-sim/python.sh scripts/tools/rollout_check.py --compare /tmp/a.npz /tmp/b.npz

--module names what registers the task: castor_training (default) or another package, such as the MARL extension's
MARL_mav_carry_ext.tasks, to record the environment castor-training was ported from.
"""
import argparse
import sys

parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
parser.add_argument("--task", default="Castor-S500-PX4-Hover-v0")
parser.add_argument("--module", default="castor_training")
parser.add_argument("--num_envs", type=int, default=4)
parser.add_argument("--steps", type=int, default=60)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--out")
parser.add_argument("--compare", nargs=2, metavar=("A", "B"))
parser.add_argument("--atol", type=float, default=0.0, help="largest difference counted as equal (default: exact)")


def compare(a, b, atol):
    import numpy as np

    x, y = np.load(a), np.load(b)
    if set(x.files) != set(y.files):
        print(f"different contents: {sorted(set(x.files) ^ set(y.files))}")
        return 1
    worst = 0.0
    for k in sorted(x.files):
        if x[k].shape != y[k].shape:
            print(f"{k}: shape {x[k].shape} against {y[k].shape}")
            return 1
        d = float(np.nanmax(np.abs(x[k].astype(float) - y[k].astype(float)))) if x[k].size else 0.0
        nan = bool((np.isnan(x[k].astype(float)) != np.isnan(y[k].astype(float))).any())
        worst = max(worst, d)
        if d > atol or nan:
            first = int(np.argmax((np.abs(x[k].astype(float) - y[k].astype(float)) > atol).reshape(len(x[k]), -1).any(1)))
            print(f"{k}: differs by up to {d:.3g} (first at step {first}){' and in NaNs' if nan else ''}")
            return 1
    print(f"same: {len(x.files)} arrays, largest difference {worst:.3g}")
    return 0


args, rest = parser.parse_known_args()
if args.compare:
    sys.exit(compare(*args.compare, args.atol))

from isaaclab.app import AppLauncher  # noqa: E402

AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.headless = True
app = AppLauncher(args).app

import importlib  # noqa: E402

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import isaaclab_tasks  # noqa: E402, F401
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

importlib.import_module(args.module)
cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs)
cfg.seed = args.seed
env = gym.make(args.task, cfg=cfg)
u = env.unwrapped
obs, _ = env.reset(seed=args.seed)
agents = list(u.cfg.possible_agents)
rec = {f"obs/{a}": [] for a in agents} | {f"reward/{a}": [] for a in agents} | {"terminated": [], "truncated": []}
for k in range(args.steps):
    act = {}
    for i, a in enumerate(agents):
        n = u.cfg.action_spaces[a] if isinstance(u.cfg.action_spaces[a], int) else u.cfg.action_spaces[a].shape[0]
        phase = torch.arange(n, device=u.device, dtype=torch.float32) + 1.0 + 0.5 * i
        act[a] = (0.3 * torch.sin(0.1 * k * phase)).repeat(args.num_envs, 1)
    for a in agents:
        rec[f"obs/{a}"].append(obs[a].detach().cpu().numpy())
    obs, rew, term, trunc, _ = env.step(act)
    for a in agents:
        rec[f"reward/{a}"].append(rew[a].detach().cpu().numpy())
    rec["terminated"].append(np.stack([term[a].detach().cpu().numpy() for a in agents]))
    rec["truncated"].append(np.stack([trunc[a].detach().cpu().numpy() for a in agents]))
np.savez(args.out, **{k: np.stack(v) for k, v in rec.items()})
print(f"recorded {args.steps} steps of {args.task} ({args.module}), {len(agents)} agents, {args.num_envs} envs: {args.out}")
env.close()
app.close()
