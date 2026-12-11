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

## Tasks

| Id | What |
|---|---|
| `Castor-S500-PX4-Hover-v0` | Three S500s on cables to a disc payload; each policy nudges its drone's RAPTOR position setpoint, through a model of the flight stack (PX4's estimator, RAPTOR at 400 Hz, the payload's estimate over Wi-Fi, link and ESC delays) |
| `Castor-S500-PX4-Hover-His-v0` | The same environment with the teammate's training recipe (agent yaml and env settings of his runs 13 and 14) |

The agent yamls need skrl 1.4.3, the team fork `FYP-UAV-ENTC-22/skrl` at `296eb1c` (castor-main's
`components/planning/skrl`): under skrl 2.x `STATES` means the global state, not each drone's observation.

## Run it (castor-main's simulation container)

```bash
make sim-up                       # in castor-main
docker exec -it -w /home/ws/components/simulation/castor-training castor-sim-simulation-1 bash
export PYTHONPATH=$PWD/source/castor_training
/isaac-sim/python.sh scripts/train.py --task Castor-S500-PX4-Hover-v0 --setup active --headless \
    --num_envs 8 --max_iterations 3 --seed 42 --algorithm MAPPO        # smoke test, about a minute
```

- `--setup NAME` (or `active`: castor-main's `setups/ACTIVE`) trains what that setup flies: its `runner:` thresholds
  (goal tolerances, setpoint step, leash and speed cap, drone speed limits) become env overrides, so training and the
  drones use the same numbers. A Hydra override on the command line still wins. A setup the task cannot train (another
  team size, another rig) is refused. The run saves which setup trained it in `params/setup.yaml`. `CASTOR_SETUPS`
  names another setups folder.
- `scripts/train_two_phase.sh` and `scripts/train_resumable.sh`: the long runs. `scripts/evaluate.py`: tracking
  metrics of a checkpoint. `scripts/tools/export_policy_onnx.py`, `capture_policy_trace.py`: the policy package.
- `scripts/package.py <run>` writes the run's policy package into the setup it trained:
  `setups/<setup>/policies/<id>/` with one ONNX file per drone (checked against PyTorch with ONNX Runtime), their
  test vectors and `model.yaml` (the setup and the sha256 of its `setup.yaml`, this repo's commit, seed, steps).
  `--activate` makes it the setup's active policy. castor-main's `castor-setup check` then checks it.
- Unit tests that need no Isaac Sim: `python -m pytest tests`.

## Not here yet

The policy trace in the package (`scripts/tools/capture_policy_trace.py` by hand for now), the team size following
the setup, rigs other than `payload_rig_marl_s500.yaml` (one generator with castor-main's simulation assets), payload
release, and `play.py`.
