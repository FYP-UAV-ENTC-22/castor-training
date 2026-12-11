# castor-training

Training for CASTOR (Cooperative Aerial Suspended-load Transport with Onboard Reinforcement learning): three S500
quadcopters, each with PX4 and the RAPTOR flight mode, carry a cable-suspended payload with a decentralized MAPPO
policy. This repository holds only that task, for Isaac Lab 2.3 on Isaac Sim 5.1. It lives in castor-main at
`components/simulation/castor-training` and runs in castor-main's simulation image.

## Where it comes from

The task, its environment and the scripts were copied from
[MARL_cooperative_aerial_manipulation_ext](https://github.com/FYP-UAV-ENTC-22/MARL_cooperative_aerial_manipulation_ext)
at `002db56` (Jack Zeng's implementation of *Decentralized Aerial Manipulation of a Cable-Suspended Load using
Multi-Agent Reinforcement Learning*, arXiv:2508.01522, with the CASTOR S500 + PX4 task added there), with the package
renamed from `MARL_mav_carry_ext` to `castor_training`. The licence is that repository's MIT licence
([LICENSE](LICENSE)). `scripts/tools/rollout_check.py` shows that the copy gives the same environment: the same seed
and scripted actions give the same observations, rewards and done flags in both.

## Layout

| Path | What |
|---|---|
| `source/castor_training/castor_training/tasks/hover/` | The task: `env.py` (the environment), `env_cfg.py` (its config, one class), `agents/` (skrl yamls), `__init__.py` (the two task ids) |
| `.../assets/rig.py`, `assets/data/legacy_rig/` | The rig as one articulation; the frozen rig the earlier policies were trained on |
| `.../vehicle/`, `localization/`, `planning/`, `controllers/`, `rewards/`, `common/` | The flight stack model, the payload's estimator and link, the policy's observation and setpoint, RAPTOR and the motor model, the downwash reward, the CUDA graph helper |
| `.../setup_overrides.py` | A castor-main setup as Hydra overrides: its rig and its runner thresholds |
| `scripts/` | `train.py`, `package.py`, `evaluate.py`, the long-run scripts, and `tools/` |
| `tests/` | Unit tests that need no Isaac Sim: `python -m pytest tests` |

## Tasks

| Id | What |
|---|---|
| `Castor-S500-PX4-Hover-v0` | S500s on cables to a payload; each drone's policy nudges its RAPTOR position setpoint, through a model of the flight stack (PX4's estimator, RAPTOR at 400 Hz, the payload's estimate over Wi-Fi, link and ESC delays) |
| `Castor-S500-PX4-Hover-His-v0` | The same environment with the teammate's training recipe (agent yaml and env settings of his runs 13 and 14) |

The rig decides the team: the task makes one agent per drone, with an observation of 42 + N numbers per frame. The
agent yamls need skrl 1.4.3, the team fork `FYP-UAV-ENTC-22/skrl` at `296eb1c` (castor-main's
`components/planning/skrl`): under skrl 2.x `STATES` means the global state, not each drone's observation.

## Run it (castor-main's simulation container)

```bash
make sim-up                       # in castor-main
docker exec -it -w /home/ws/components/simulation/castor-training castor-sim-simulation-1 bash
/isaac-sim/python.sh scripts/train.py --task Castor-S500-PX4-Hover-v0 --setup active --headless \
    --num_envs 8 --max_iterations 3 --seed 42 --algorithm MAPPO        # smoke test, about a minute
```

- `--setup NAME` (or `active`: castor-main's `setups/ACTIVE`) trains what that setup flies. Its rig: castor-main's
  `castor_assets` builds the training articulation from the setup's rig file, its vehicle file and castor-cad's
  physics file, into `logs/rigs/<setup>-<hash>/` (`build_assets.py --training-rig`), and the task's `rig` field names
  that folder. Its `runner:` thresholds (goal tolerances, setpoint step, leash and speed cap, drone speed limits)
  become env overrides, so training and the drones use the same numbers. A Hydra override on the command line still
  wins. The run keeps the setup's name and hash in `params/setup.yaml` and a copy of the rig in `params/rig/`.
  `CASTOR_SETUPS` names another setups folder, `CASTOR_ASSETS` another `castor_assets`. Without `--setup` (and for
  the legacy rig, `payload_rig_marl_s500.yaml`) the task flies the frozen rig in `assets/data/legacy_rig/`.
- Payload drop: `env.payload_drop_probability=P` drops the payload off its rig at a random time in that share of
  episodes (`env.payload_drop_time_range`). PhysX cannot switch off a joint inside an articulation, so the rig body
  takes the rig's own mass, centre of mass and inertia, from castor-cad's physics file; it needs a rig that has them.
- `scripts/train_two_phase.sh` and `scripts/train_resumable.sh`: the long runs (`SETUP`, `MINI_BATCHES`, `PYTHON`;
  see their headers). `scripts/evaluate.py`: tracking metrics of a checkpoint.
- `scripts/package.py <run>` writes the run's policy package into the setup it trained:
  `setups/<setup>/policies/<id>/` with one ONNX file per drone (checked against PyTorch with ONNX Runtime), their
  test vectors, `policy_trace.npz` (one episode recorded with the run's rig and settings) and `model.yaml` (the setup
  and the sha256 of its `setup.yaml`, this repo's commit, seed, steps, the rig). `--activate` makes it the setup's
  active policy; `--takeoff-height` and `--lift-height` give the heights a setup without a policy has nowhere to copy
  from. castor-main's `castor-setup check` and `components/planning/tools/check_model.py` then check it.

## Tools for checking a change (scripts/tools/)

| Tool | What it shows |
|---|---|
| `rollout_check.py` | Two code bases (or two versions) give the same environment: a scripted rollout with the same seed, compared array by array |
| `compare_runs.py` | Two training runs with the same seed learned the same: every TensorBoard scalar compared step by step |
| `compare_cfgs.py` | Two tasks resolve to the same config, field by field |
| `hover_check.py` | RAPTOR holds a rig before any policy is trained (every setpoint held); `--gui` to look at the rig, `--drop-at T` to drop its payload |
| `capture_policy_trace.py` | The policy trace castor-main's `check_model.py` replays |
| `export_policy_onnx.py`, `watch_std.py` | One policy's ONNX export; the long-run watcher |

## Not here yet

`play.py`, and the stop rule for teams of more than three: with four cables the load on each is not determined by
the geometry, and the slack-cable termination ends episodes even while every setpoint is held.
