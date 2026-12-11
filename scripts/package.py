#!/usr/bin/env python3
"""Write a training run's policy package into the setup it trained (castor-main setups/README.md).

    /isaac-sim/python.sh scripts/package.py logs/skrl/<experiment>/<run> [--checkpoint best_agent.pt] [--id v5]
                                            [--activate] [--description "..."]

The run must have been trained with --setup (train.py writes params/setup.yaml). Into
setups/<setup>/policies/<id>/ (id: --id, else the run's folder name) it writes:

* one ONNX file per drone (the actor and its input scaler), checked against PyTorch with ONNX Runtime: the export
  stops if any output differs by more than 1e-4, or if ONNX Runtime is missing;
* their test vectors (`*_test.npz`, for castor-main's check_model.py);
* policy_trace.npz: one episode of the policy in the training environment, with the run's rig and settings
  (scripts/tools/capture_policy_trace.py, which starts Isaac Sim), the reference castor-main's check_model.py replays;
  --no-trace skips it;
* model.yaml: what castor_policy needs (castor_common/models.py), read from the run's saved config and its rig (the
  copy train.py keeps in params/rig/), plus where it came from: the setup and the sha256 of its setup.yaml, the
  castor-training commit and whether the tree was dirty, the seed, the steps, the checkpoint.

Take-off and lift heights are not training quantities: --takeoff-height and --lift-height give them, else they are
copied from the setup's active policy, and the header says so. --activate also writes policies/ACTIVE.
Run it with the simulation image's Python (torch, numpy, PyYAML, onnxruntime; Isaac Sim for the trace).
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
PKG = REPO / "source" / "castor_training" / "castor_training"
LEGACY_RIG = PKG / "assets" / "data" / "legacy_rig" / "rig.yaml"   # for runs from before train.py kept its rig
TOLERANCE = 1e-4


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _Loader(yaml.SafeLoader):
    """Isaac Lab's dump_yaml writes tuples as !!python/tuple; anything else tagged is not needed here."""


_Loader.add_constructor("tag:yaml.org,2002:python/tuple", lambda l, n: tuple(l.construct_sequence(n)))
_Loader.add_multi_constructor("tag:yaml.org,2002:python/", lambda l, s, n: None)


def read_yaml(path: Path):
    with open(path) as f:
        return yaml.load(f, Loader=_Loader)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git(*args: str) -> str:
    try:
        # safe.directory: in the simulation container root reads a checkout the user owns
        return subprocess.run(["git", "-c", f"safe.directory={REPO}", "-C", str(REPO), *args],
                              capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def export(checkpoint: Path, out: Path) -> list[dict]:
    """ONNX file and test vectors per agent, cross-checked with ONNX Runtime. Returns [{file, sha256, obs, act}]."""
    try:
        import onnxruntime
    except ImportError:
        raise SystemExit("onnxruntime is not installed: the package cannot be checked (simulation image: rebuild it)")
    ex = _load("export_policy_onnx", HERE / "tools" / "export_policy_onnx.py")
    data = torch.load(checkpoint, map_location="cpu", weights_only=False)
    gen = torch.Generator().manual_seed(0)
    slots = []
    for agent in sorted(data):
        d = data[agent]
        if "state_preprocessor" not in d:
            raise SystemExit(f"{agent}: the checkpoint has no input scaler")
        actor = ex.Actor(d["policy"], d["state_preprocessor"]).eval()
        n_in, n_out = actor.net[0].in_features, actor.net[-1].out_features
        path = out / f"policy_{agent}.onnx"
        torch.onnx.export(actor, torch.zeros(1, n_in), str(path), input_names=["observation"], output_names=["action"],
                          opset_version=17, dynamo=False)
        spread = torch.randn(64, n_in, generator=gen) * torch.linspace(0.5, 8.0, 64).unsqueeze(1)
        obs = actor.mean + spread * actor.std
        with torch.no_grad():
            act = actor(obs).numpy()
        np.savez(out / f"policy_{agent}_test.npz", observation=obs.numpy(), action=act)
        sess = onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        got = np.concatenate([sess.run(["action"], {"observation": o[None]})[0] for o in obs.numpy()])
        err = float(np.abs(got - act).max())
        if err > TOLERANCE:
            raise SystemExit(f"{path.name}: ONNX Runtime {onnxruntime.__version__} differs from PyTorch by {err:.2e}")
        print(f"{agent}: {n_in} -> {n_out}, ONNX Runtime {onnxruntime.__version__} max error {err:.2e}")
        slots.append({"file": path.name, "sha256": sha256(path), "obs": n_in, "act": n_out, "error": err})
    return slots


def run_rig(run: Path) -> dict:
    """The rig the run trained on: the summary train.py keeps in params/rig/ (castor_assets.training_rig)."""
    path = run / "params" / "rig" / "rig.yaml"
    return read_yaml(path if path.is_file() else LEGACY_RIG)


def rig_section(setup: dict, rig: dict, active_id: str | None, active: dict | None, heights: dict) -> tuple[dict, str]:
    """The package's rig block from the run's rig, with the take-off and lift heights; and where the heights came from."""
    out = {
        "config": setup["rig"]["config"],
        "cable_length": float(rig["cable_length"]),
        "payload_height": float(rig["payload_height"]),
        "mount_local": [float(x) for x in rig["mount_local"]],
        "anchors_local": [[float(x) for x in a] for a in rig["anchors_local"]],
        "drone_yaw_deg": [float(x) for x in rig["drone_yaw_deg"]],
    }
    prev = (active or {}).get("rig") or {}
    said = []
    for k in ("takeoff_height", "lift_height"):
        if heights.get(k) is not None:
            out[k] = float(heights[k])
            said.append(f"{k} given")
        elif k in prev:
            out[k] = prev[k]
            said.append(f"{k} copied from {setup['name']}/{active_id}")
    if "lift_height" not in out:
        raise SystemExit(f"{setup['name']} has no active policy to copy rig.lift_height from: pass --lift-height "
                         "(and --takeoff-height)")
    return out, "; ".join(said)


def trace(task: str, checkpoint: Path, run: Path, out: Path) -> None:
    """policy_trace.npz: one episode in the training environment with the run's rig and settings (Isaac Sim)."""
    cmd = [sys.executable, str(HERE / "tools" / "capture_policy_trace.py"), "--task", task, "--checkpoint",
           str(checkpoint), "--run", str(run), "--out", str(out)]
    done = subprocess.run(cmd, capture_output=True, text=True)
    lines = [l for l in (done.stdout + done.stderr).splitlines() if l.startswith(("wrote", "  {", "episode", "Traceback"))
             or "Error" in l]
    print("\n".join(lines[-6:]))
    if done.returncode != 0 or not out.is_file():
        raise SystemExit(f"the policy trace failed (exit {done.returncode}); rerun with --no-trace to skip it")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("run", type=Path)
    ap.add_argument("--checkpoint", default="best_agent.pt")
    ap.add_argument("--id")
    ap.add_argument("--activate", action="store_true")
    ap.add_argument("--description", default="")
    ap.add_argument("--takeoff-height", type=float, help="m above home for PX4's take-off (default: the active policy's)")
    ap.add_argument("--lift-height", type=float, help="payload centre above the ground when the policy takes over")
    ap.add_argument("--no-trace", action="store_true", help="skip policy_trace.npz (it needs Isaac Sim)")
    a = ap.parse_args()

    run = a.run.resolve()
    params = run / "params"
    if not (params / "setup.yaml").is_file():
        raise SystemExit(f"{run}: no params/setup.yaml: train with --setup so the run knows its setup")
    st, env, agent = read_yaml(params / "setup.yaml"), read_yaml(params / "env.yaml"), read_yaml(params / "agent.yaml")
    so = _load("setup_overrides", PKG / "setup_overrides.py")
    sdir = so.setups_dir()
    setup = so.load(sdir, st["name"])
    if setup["_sha256"] != st["sha256"]:
        print(f"note: {st['name']}/setup.yaml changed since the run ({st['sha256'][:12]} then, {setup['_sha256'][:12]} now)")
    rig = run_rig(run)
    if rig["config"] != setup["rig"]["config"] or rig["num_drones"] != (setup.get("team") or {}).get("drones"):
        raise SystemExit(f"the run trained {rig['num_drones']} drones on {rig['config']}; setup {st['name']} now flies "
                         f"{(setup.get('team') or {}).get('drones')} on {setup['rig']['config']}")
    pdir = Path(setup["_dir"]) / "policies"
    active_id = (pdir / "ACTIVE").read_text().strip() if (pdir / "ACTIVE").is_file() else None
    active = read_yaml(pdir / active_id / "model.yaml") if active_id else None

    pid = a.id or run.name
    out = pdir / pid
    if out.exists():
        raise SystemExit(f"{out} exists: a package never changes; choose another --id")
    checkpoint = run / "checkpoints" / a.checkpoint
    if not checkpoint.is_file():
        raise SystemExit(f"no checkpoint {checkpoint}")
    out.mkdir(parents=True)
    try:
        slots = export(checkpoint, out)
        if not a.no_trace:
            trace(st["task"], checkpoint, run, out / "policy_trace.npz")
    except BaseException:
        for f in out.iterdir():
            f.unlink()
        out.rmdir()
        raise

    history = int(env["history_len"])
    n_in = slots[0]["obs"]
    if n_in % history:
        raise SystemExit(f"observation width {n_in} is not a multiple of the history {history}")
    rate = 1.0 / (float(env["sim"]["dt"]) * int(env["decimation"]))
    g = env["goal_range"]
    flight = {
        "setpoint_step_scale": float(env["setpoint_step_scale"]),
        "setpoint_max_speed": float(env.get("setpoint_max_speed") or 0.0),
        "setpoint_leash": float(env["setpoint_leash"]),
        # each action component clamped to +-action_clip before the step (castor_policy does the same); null: none
        "action_clip": float(env["action_clip"]) if env.get("action_clip") is not None else None,
        "velocity_filter_s": 0.0,
        "velocity_gain": 1.0,
        "drone_speed_soft": float(env.get("drone_speed_soft_limit") or 0.0),
        "drone_speed_limit": float(env.get("drone_speed_limit") or 0.0),
        "goal_box": {"min": [float(g["pos_x"][0]), float(g["pos_y"][0]), float(g["pos_z"][0])],
                     "max": [float(g["pos_x"][1]), float(g["pos_y"][1]), float(g["pos_z"][1])]},
    }
    commit = git("rev-parse", "HEAD")
    dirty = bool(git("status", "--porcelain", "--untracked-files=no")) if commit else None   # None: unknown
    rollouts = int(agent["agent"]["rollouts"])
    manifest = {
        "name": st["name"],
        "version": pid,
        "date": datetime.date.today().isoformat(),
        "description": a.description or f"MAPPO payload policy for setup {st['name']}, trained by castor-training "
                                         f"({st['task']}), written by scripts/package.py.",
        "setup": {"name": st["name"], "sha256": st["sha256"]},
        "source": {
            "repo": "FYP-UAV-ENTC-22/castor-training",
            "commit": commit or None,
            "dirty": dirty,
            "task": st["task"],
            "experiment": str(run.relative_to(REPO)) if run.is_relative_to(REPO) else str(run),
            "checkpoint": a.checkpoint,
            "seed": agent.get("seed"),
            "num_envs": int(env["scene"]["num_envs"]),
            "timesteps": int(agent["trainer"]["timesteps"]),
            "iterations": int(agent["trainer"]["timesteps"]) // rollouts,
            "exported_with": "scripts/package.py",
        },
        "policy": {
            "team_size": len(slots),
            "frame_dim": n_in // history,
            "history": history,
            "action_dim": slots[0]["act"],
            "rate_hz": round(rate, 6),
            "slots": [{"file": s["file"], "sha256": s["sha256"]} for s in slots],
            "point_local": [0.0, 0.0, 0.0],      # this task reports the body origin: the point PX4 estimates and RAPTOR flies
        },
        "training": {k: flight[k] for k in ("setpoint_step_scale", "setpoint_max_speed", "setpoint_leash", "action_clip")}
                    | {"goal_achieved_range": float(env["goal_achieved_range"]),
                       "goal_achieved_ori_range": float(env["goal_achieved_ori_range"])},
        "flight": flight,
        "rig": None,
    }
    manifest["rig"], heights_from = rig_section(setup, rig, active_id, active, {"takeoff_height": a.takeoff_height,
                                                                                "lift_height": a.lift_height})
    header = (f"# One exported policy and everything needed to fly it. See setups/README.md.\n"
              f"# Written by castor-training scripts/package.py from {manifest['source']['experiment']}.\n"
              f"# rig.takeoff_height and rig.lift_height are not training quantities: {heights_from}.\n\n")
    (out / "model.yaml").write_text(header + yaml.safe_dump(manifest, sort_keys=False, default_flow_style=None, width=120))
    if a.activate:
        (pdir / "ACTIVE").write_text(pid + "\n")
    print(f"wrote {out} ({len(slots)} slots{', active' if a.activate else ''}); check it in castor-main with "
          f"castor-setup check, then components/planning/tools/check_model.py {st['name']}/{pid}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
