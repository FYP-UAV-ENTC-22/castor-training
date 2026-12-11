"""A castor-main setup as Hydra overrides of a castor-training task (train.py --setup).

A setup (castor-main setups/README.md) holds every number of one team configuration. Training reads two parts of it:

* `runner:`: the onboard thresholds. The same numbers are what the training environment rewards and ends episodes on,
  so they become env overrides (RUNNER_TO_ENV); the runner keys that only exist onboard are accepted and not passed.
* `rig:`: the rig the team flies. castor-main's castor_assets builds its training articulation (training_rig.py) from
  the rig file, its vehicle file and, for the real rig, castor-cad's physics file, into a folder under logs/rigs/
  named after the setup and the rig's hash; the task's `rig` field names that folder. The team size comes with it:
  the task makes one agent per drone. The legacy rig (payload_rig_marl_s500.yaml, setup s500-disc-3m) is the task's
  frozen default and is not rebuilt, so the policies trained on it keep their exact environment.

Needs PyYAML, and numpy for the rig: no Isaac Sim, so it is tested on its own.

    overrides(load(setups_dir(), "s500-rigv02-3x3m"), "Castor-S500-PX4-Hover-v0")
        ->  ["env.goal_achieved_range=0.3", ..., "env.rig=<castor-training>/logs/rigs/s500-rigv02-3x3m-<hash>"]
"""
from __future__ import annotations

import hashlib
import os
import shutil
import sys
import tempfile

import yaml

# setup `runner:` key -> the task's env config field (castor-main dev-docs: where each flight setting lives)
RUNNER_TO_ENV = {
    "goal_position_tolerance": "goal_achieved_range",
    "goal_orientation_tolerance": "goal_achieved_ori_range",
    "setpoint_step_scale": "setpoint_step_scale",
    "setpoint_max_speed": "setpoint_max_speed",
    "setpoint_leash": "setpoint_leash",
    "drone_speed_soft": "drone_speed_soft_limit",
    "drone_speed_limit": "drone_speed_limit",
}
# Runner keys that only exist onboard (castor_common RUNNER_KEYS): accepted, not passed to training.
NOT_IN_TRAINING = {
    "rate_hz", "velocity_filter_s", "velocity_gain", "leg_box_fraction", "command_timeout_s", "state_timeout_s",
    "handover_taut_tolerance", "handover_min_clearance", "lift_height", "lift_speed", "lift_accel", "lift_max_climb",
}
# The tasks a setup can train.
TASKS = ("Castor-S500-PX4-Hover-v0", "Castor-S500-PX4-Hover-His-v0")
# Rig files whose training articulation is the task's frozen default (castor_training/assets/data/legacy_rig).
LEGACY_RIGS = {"payload_rig_marl_s500.yaml"}
# castor-training's checkout: source/castor_training/castor_training/setup_overrides.py
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


class SetupError(Exception):
    pass


def setups_dir(start: str | None = None) -> str:
    """$CASTOR_SETUPS, else castor-main's setups/ around this checkout (components/simulation/castor-training)."""
    if os.environ.get("CASTOR_SETUPS"):
        return os.environ["CASTOR_SETUPS"]
    here = os.path.abspath(start or os.path.dirname(__file__))
    while here != os.path.dirname(here):
        if os.path.isfile(os.path.join(here, "setups", "ACTIVE")):
            return os.path.join(here, "setups")
        here = os.path.dirname(here)
    raise SetupError("no castor-main setups/ found above this checkout; set CASTOR_SETUPS")


def load(sdir: str, name: str | None = None) -> dict:
    """The setup `name` (default: setups/ACTIVE) as a dict, with its name, folder and the sha256 of its setup.yaml."""
    if not name:
        with open(os.path.join(sdir, "ACTIVE")) as f:
            name = f.read().strip()
    path = os.path.join(sdir, name, "setup.yaml")
    try:
        with open(path, "rb") as f:
            raw = f.read()
    except OSError as e:
        raise SetupError(f"no setup {name!r} in {sdir}") from e
    data = yaml.safe_load(raw) or {}
    if data.get("name") != name:
        raise SetupError(f"{path} names itself {data.get('name')!r}")
    return dict(data, _dir=os.path.dirname(path), _sha256=hashlib.sha256(raw).hexdigest())


def overrides(setup: dict, task: str, rigs_dir: str | None = None) -> list[str]:
    """Hydra overrides (env.<field>=<value>) that make `task` train what `setup` flies. Refuses what it cannot train.

    Builds the setup's training rig into `rigs_dir` (default logs/rigs/ in castor-training) unless it is the legacy rig.
    """
    if task not in TASKS:
        raise SetupError(f"{task} has no setup mapping (known: {', '.join(TASKS)})")
    runner = setup.get("runner") or {}
    unknown = sorted(set(runner) - set(RUNNER_TO_ENV) - NOT_IN_TRAINING)
    if unknown:
        raise SetupError(f"setup {setup['name']}: runner keys training does not know: {', '.join(unknown)}")
    out = [f"env.{RUNNER_TO_ENV[k]}={float(v)!r}" for k, v in sorted(runner.items()) if k in RUNNER_TO_ENV]
    rig = (setup.get("rig") or {}).get("config")
    if not rig:
        raise SetupError(f"setup {setup['name']} names no rig (rig.config)")
    n = (setup.get("team") or {}).get("drones")
    if rig not in LEGACY_RIGS:
        out.append(f"env.rig={build_rig(setup, rigs_dir)}")
    elif n != 3:
        raise SetupError(f"setup {setup['name']} has {n} drones; its rig {rig} (the legacy rig) has 3")
    return out


def assets_dir(setup: dict) -> str:
    """$CASTOR_ASSETS, else castor-main's components/simulation/assets next to the setups/ the setup is in."""
    root = os.path.dirname(os.path.dirname(os.path.abspath(setup["_dir"])))
    d = os.environ.get("CASTOR_ASSETS") or os.path.join(root, "components", "simulation", "assets")
    if not os.path.isfile(os.path.join(d, "castor_assets", "training_rig.py")):
        raise SetupError(f"no castor_assets.training_rig in {d}: the setups/ is not in a castor-main checkout with it")
    return d


def build_rig(setup: dict, rigs_dir: str | None = None) -> str:
    """Build the setup's training rig with castor-main's castor_assets; returns its folder, rigs_dir/<setup>-<hash>.

    The hash is over every file it writes, so the same rig reuses its folder (and the USD Isaac Lab converts it
    to on first use) and a changed rig, or a changed summary of it, gets a new one.
    """
    d = assets_dir(setup)
    if d not in sys.path:
        sys.path.insert(0, d)
    from castor_assets import config as C
    from castor_assets import training_rig as T

    rigs_dir = rigs_dir or os.path.join(REPO, "logs", "rigs")
    os.makedirs(rigs_dir, exist_ok=True)
    tmp = tempfile.mkdtemp(prefix=".building-", dir=rigs_dir)
    try:
        try:
            summary = T.write(setup["rig"]["config"], tmp)
        except (C.ConfigError, OSError) as e:
            raise SetupError(f"setup {setup['name']}: rig {setup['rig']['config']}: {e}") from None
        n = (setup.get("team") or {}).get("drones")
        if summary["num_drones"] != n:
            raise SetupError(f"setup {setup['name']} has {n} drones, its rig {setup['rig']['config']} "
                             f"{summary['num_drones']}")
        digest = hashlib.sha256()
        for root, dirs, files in os.walk(tmp):  # every file it wrote: the URDF, spawn pose, summary and meshes
            dirs.sort()
            for name in sorted(files):
                path = os.path.join(root, name)
                digest.update(os.path.relpath(path, tmp).encode())
                with open(path, "rb") as f:
                    digest.update(f.read())
        final = os.path.join(rigs_dir, f"{setup['name']}-{digest.hexdigest()[:12]}")
        if os.path.isdir(final):
            return final
        os.replace(tmp, final)
        tmp = None
        return final
    finally:
        if tmp:
            shutil.rmtree(tmp, ignore_errors=True)
