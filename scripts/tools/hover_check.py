"""Can RAPTOR hold a rig before any policy is trained? Spawn it and hold every setpoint where its drone spawned.

Every action is zero, so each drone's position setpoint stays where the drone was at the start of the episode: what
is left is RAPTOR (with the flight stack model) holding a drone that carries its share of the payload. Use it on a
new rig before training on it: a rig RAPTOR cannot hold, a spawn pose that touches something or a cable that goes
slack shows here in seconds, not after hours of training. Prints, per second of flight, the mean distance of the
drones from their setpoints (horizontal and vertical), how far the payload has dropped, the cable tensions and the
episodes that ended, with why.

    /isaac-sim/python.sh scripts/tools/hover_check.py --setup s500-rigv02-3x3m [--num_envs 16] [--seconds 10]
    /isaac-sim/python.sh scripts/tools/hover_check.py --setup s500-rigv02-3x3m --num_envs 1 --seconds 60 --gui

--gui opens Isaac Sim's window instead of running headless, to look at the rig: its drones, cables and anchors.
--drop-at T drops the payload of every env T seconds in (the task's payload drop). Without --setup it flies the
task's default (legacy) rig.
"""
import argparse
import os
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
parser.add_argument("--task", default="Castor-S500-PX4-Hover-v0")
parser.add_argument("--setup", default=None, help="castor-main setup whose rig to fly ('active': setups/ACTIVE)")
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--seconds", type=float, default=10.0)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--no-stack", action="store_true", help="give RAPTOR the true state (no flight stack model)")
parser.add_argument("--gui", action="store_true", help="open the Isaac Sim window")
parser.add_argument("--drop-at", type=float, default=None, metavar="T", help="drop every payload T seconds in")
args, _ = parser.parse_known_args()

# the setup's rig and thresholds, before the app starts (setup_overrides needs no Isaac Sim)
overrides = []
if args.setup:
    import importlib.util

    spec = importlib.util.spec_from_file_location("setup_overrides", os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "..", "source", "castor_training", "castor_training",
        "setup_overrides.py"))
    so = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(so)
    setup = so.load(so.setups_dir(), None if args.setup == "active" else args.setup)
    overrides = so.overrides(setup, args.task)

simulation_app = AppLauncher(headless=not args.gui).app
sys.stdout.reconfigure(line_buffering=True)

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

import castor_training  # noqa: F401, E402  -- registers the tasks

REASONS = ("cable_slack", "drone_overspeed", "falcon_fly_low", "payload_fly_low", "illegal_contact",
           "angle_limit_drone", "angle_limit_load", "cable_collision", "drone_collision", "body_pos_outside")


def main() -> int:
    cfg = parse_env_cfg(args.task, device="cuda:0", num_envs=args.num_envs)
    for o in overrides:
        key, value = o.split("=", 1)
        field = key.split(".", 1)[1]
        setattr(cfg, field, value if field == "rig" else float(value))
    cfg.seed = args.seed
    cfg.episode_length_s = max(cfg.episode_length_s, args.seconds + 1.0)
    if args.no_stack:
        cfg.flight_stack = None
    if args.drop_at is not None:
        cfg.payload_drop_probability = 1.0
        cfg.payload_drop_time_range = (args.drop_at, args.drop_at)
    env = gym.make(args.task, cfg=cfg)
    u = env.unwrapped
    summary = u.cfg.resolve_rig()
    n = len(u.cfg.possible_agents)
    print(f"rig {u.cfg.rig or '(legacy)'}: {n} drones, payload {summary['payload']['mass']} kg, cables "
          f"{summary['cable_length']} m, hover {summary['hover_thrust_per_motor']:.2f} N of "
          f"{summary['max_thrust_per_motor']} N per motor; {args.num_envs} envs, "
          f"{'true state' if args.no_stack else 'flight stack model'}")
    env.reset()
    zero = {a: torch.zeros(args.num_envs, 3, device=u.device) for a in u.cfg.possible_agents}
    steps_per_s = round(1.0 / u.step_dt)
    start_z = u.load_position[:, 2].clone()
    ended = {r: 0 for r in REASONS}
    first_end = torch.full((args.num_envs,), float("nan"), device=u.device)
    print(" t (s)  drone-setpoint xy (m)  z (m)  payload drop (m)  tension mean/min (N)  episodes ended")
    for step in range(int(args.seconds * steps_per_s)):
        with torch.inference_mode():
            _, _, terminated, _, _ = env.step(zero)
        done = terminated[u.cfg.possible_agents[0]]
        if done.any():
            for r in REASONS:
                ended[r] += int((getattr(u, r) & done).sum())
            first_end = torch.where(done & first_end.isnan(), torch.full_like(first_end, (step + 1) * u.step_dt),
                                    first_end)
        if (step + 1) % steps_per_s == 0:
            alive = first_end.isnan()   # the envs still in their first episode: the others have been reset
            if not alive.any():
                print(f"{(step + 1) * u.step_dt:6.1f}  every env has ended its first episode")
                continue
            err = (u.sp_pos - u.drone_positions)[alive]   # z > 0: the drone is below its setpoint
            drop = (start_z - u.load_position[:, 2])[alive]
            tension = u._cable_tension[alive]
            print(f"{(step + 1) * u.step_dt:6.1f}  {err[..., :2].norm(dim=-1).mean():21.3f}  "
                  f"{err[..., 2].mean():5.3f}  {drop.mean():16.3f}  {tension.mean():9.2f} / "
                  f"{tension.min(dim=-1).values.mean():.2f}  {int((~alive).sum()):10d}")
    print("episodes ended by: " + (", ".join(f"{r} {c}" for r, c in ended.items() if c) or "none"))
    ends = first_end[~first_end.isnan()]
    if len(ends):
        print(f"first end of {len(ends)} of {args.num_envs} envs at {ends.min():.2f} to {ends.max():.2f} s")
    if args.gui:
        while simulation_app.is_running():
            with torch.inference_mode():
                env.step(zero)
    env.close()
    return 0


if __name__ == "__main__":
    try:
        code = main()
    except Exception:  # Kit swallows uncaught exceptions and still exits 0, and can hang closing after one
        import traceback

        traceback.print_exc()
        sys.stdout.flush()
        os._exit(1)
    simulation_app.close()
    sys.exit(code)
