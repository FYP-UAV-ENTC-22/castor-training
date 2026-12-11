"""A castor-main setup as Hydra overrides of a castor-training task (train.py --setup).

A setup (castor-main setups/README.md) holds every number of one team configuration. Its `runner:` section sets the
onboard thresholds; the same numbers are what the training environment rewards and ends episodes on, so training
reads them from the same place. Only PyYAML: no Isaac Sim needed, so it is tested on its own.

    overrides(load(setups_dir, "s500-disc-3m"))  ->  ["env.goal_achieved_range=0.3", ...]

A setup this task cannot train yet is refused, never trained on something else: another team size, or a rig the
task does not build (today it builds the rig in assets/data/AMR/flycastor_s500_data/s500_rig.yaml, castor-main's
payload_rig_marl_s500.yaml).
"""
from __future__ import annotations

import hashlib
import os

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
# What each task trains: team size and the castor-main rig file it builds.
TASKS = {
    "Castor-S500-PX4-Hover-v0": {"drones": 3, "rig": "payload_rig_marl_s500.yaml"},
    "Castor-S500-PX4-Hover-His-v0": {"drones": 3, "rig": "payload_rig_marl_s500.yaml"},
}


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


def overrides(setup: dict, task: str) -> list[str]:
    """Hydra overrides (env.<field>=<value>) that make `task` train what `setup` flies. Refuses what it cannot train."""
    want = TASKS.get(task)
    if want is None:
        raise SetupError(f"{task} has no setup mapping (known: {', '.join(TASKS)})")
    n = (setup.get("team") or {}).get("drones")
    if n != want["drones"]:
        raise SetupError(f"setup {setup['name']} has {n} drones; {task} trains {want['drones']}")
    rig = (setup.get("rig") or {}).get("config")
    if rig != want["rig"]:
        raise SetupError(f"setup {setup['name']} flies rig {rig}; {task} builds {want['rig']} "
                         "(training on another rig needs the rig generator, castor-training phase 3)")
    runner = setup.get("runner") or {}
    unknown = sorted(set(runner) - set(RUNNER_TO_ENV) - NOT_IN_TRAINING)
    if unknown:
        raise SetupError(f"setup {setup['name']}: runner keys training does not know: {', '.join(unknown)}")
    return [f"env.{RUNNER_TO_ENV[k]}={float(v)!r}" for k, v in sorted(runner.items()) if k in RUNNER_TO_ENV]


# Runner keys that only exist onboard (castor_common RUNNER_KEYS): accepted, not passed to training.
NOT_IN_TRAINING = {
    "rate_hz", "velocity_filter_s", "velocity_gain", "leg_box_fraction", "command_timeout_s", "state_timeout_s",
    "handover_taut_tolerance", "handover_min_clearance", "lift_height", "lift_speed", "lift_accel", "lift_max_climb",
}
