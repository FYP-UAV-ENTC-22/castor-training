# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# Copyright (c) 2026, CASTOR (FYP-UAV-ENTC-22).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Configuration of the CASTOR hover task: S500s carrying a payload on cables, flown the way the aircraft flies them.

One policy per drone (MAPPO, a shared critic in training) nudges that drone's position setpoint at 50 Hz. RAPTOR, the
neural inner-loop controller PX4 runs, turns the setpoint into motor commands at 400 Hz. Between the simulated bodies
and both controllers sits a model of the aircraft's flight stack (vehicle/flight_stack.py): PX4's estimator, the DDS
link to the companion computer, the payload's own estimator and its Wi-Fi link to each drone, and the ESCs. Neither
controller is given the true state.

This is the task the MARL extension called Isaac-castor-s500-px4-payload-decentralized-hovering-v0, with its four
layers of configuration (the flycrane hover task, the S500 task, the PX4 task) folded into one class. Every value is
the one that task resolved to; a rollout and a short training run with the same seed give identical numbers
(scripts/tools/rollout_check.py, scripts/tools/compare_runs.py).

* The airframe is the S500 (castor-main components/simulation/assets/config/s500.yaml).
* Each cable has a maximum length and can go slack, like castor-main's `distance` cable: a telescoping link whose
  slide joint sits on its limit when taut.
* Physics and gyro run at 400 Hz (IMU_GYRO_RATEMAX on the aircraft). RAPTOR is called on every gyro sample and its
  recurrent state advances every fourth call, its native 100 Hz.
* The drone's position is the body origin, the point PX4 estimates and RAPTOR flies.
"""

import math

from castor_training.assets import FLYCASTOR_S500_CFG, LEGACY_RIG, articulation_cfg, read_summary, rig_dir
from castor_training.vehicle import FlightStackCfg

import isaaclab.envs.mdp as mdp
from isaaclab.assets import ArticulationCfg
from isaaclab.envs import DirectMARLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.markers.config import FRAME_MARKER_CFG
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass


@configclass
class EventCfg:
    """Resets, and the masses of the real rig varied around their nominal values.

    The order of the terms is the order their random numbers are drawn in: keep it.
    """

    reset_all = EventTerm(func=mdp.reset_scene_to_default, mode="reset")

    reset_base = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {
                "x": (-1.0, 1.0),
                "y": (-1.0, 1.0),
                "z": (0.5, 1.5),
                "roll": (-0, 0),
                "pitch": (-0, 0),
                "yaw": (-math.pi, math.pi),
            },
            "velocity_range": {
                "x": (-0.0, 0.0),
                "y": (-0.0, 0.0),
                "z": (-0.0, 0.0),
                "roll": (-0.0, 0.0),
                "pitch": (-0.0, 0.0),
                "yaw": (-0.0, 0.0),
            },
        },
    )

    randomize_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=["load_link"]),
            "mass_distribution_params": (0.32, 0.48),  # 0.4 kg +- 20 %
            "operation": "abs",
        },
    )

    # zero force and torque: kept because it draws random numbers on every reset
    base_external_force_torque = EventTerm(
        func=mdp.apply_external_force_torque,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "force_range": (0.0, 0.0),
            "torque_range": (-0.0, 0.0),
        },
    )

    randomize_drone_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="Falcon.*_base_link"),
            "mass_distribution_params": (0.9, 1.1),
            "operation": "scale",
        },
    )


@configclass
class CastorHoverEnvCfg(DirectMARLEnvCfg):
    # The policy at 50 Hz: 8 physics steps of 2.5 ms each.
    decimation = 8
    episode_length_s = 20
    sim: SimulationCfg = SimulationCfg(dt=1.0 / 400.0, render_interval=decimation, gravity=(0.0, 0.0, -9.8066))

    # Each agent's observation: history_len frames of 42 + num_drones numbers (planning/observation.py). The critic's
    # state: the payload (18), every drone (18 each) and the goal error (12).
    history_len = 3
    possible_agents = ["falcon1", "falcon2", "falcon3"]
    num_drones = len(possible_agents)
    action_spaces = dict.fromkeys(possible_agents, 3)  # a position setpoint increment
    observation_spaces = dict.fromkeys(possible_agents, (42 + num_drones) * history_len)
    state_space = 30 + 18 * num_drones

    # The rig: a folder written by castor-main's castor_assets.training_rig (assets/rig.py), set by train.py --setup.
    # Empty: the legacy rig every policy before castor-training was trained on. The agents, their spaces, the robot and
    # the rig-dependent numbers below follow the rig when the environment is made (resolve_rig). A string, not None:
    # Isaac Lab's Hydra bridge will not put a string where the default is None.
    rig: str = ""

    # robot
    robot_cfg: ArticulationCfg = FLYCASTOR_S500_CFG.replace(prim_path="/World/envs/env_.*/flycastor")
    robot_cfg.spawn.activate_contact_sensors = True
    contact_forces = ContactSensorCfg(
        prim_path="/World/envs/env_.*/flycastor/.*", update_period=0.0, history_length=3, debug_vis=False
    )
    sensor_cfg = SceneEntityCfg("contact_forces", body_names=".*")
    contact_sensor_threshold = 0.1

    # body names
    falcon_names = "Falcon.*_base_link"
    falcon_rotor_names = "Falcon.*_rotor_.*"
    payload_name = "load_link"
    # the two halves of each telescoping cable: at the payload, and at the drone
    rope_name = "rope_.*_lower"
    rope_top_name = "rope_.*_upper"

    # terminations
    cable_angle_limits_drone = 0.0  # cos(angle) limits
    cable_angle_limits_payload = -math.sqrt(2) / 2  # cos(angle) limits
    cable_collision_threshold = 0.2
    cable_collision_num_points = 10
    # An S500 spans 0.72 m across its propeller tips; the drones spawn 3.0 m apart.
    drone_collision_threshold = 1.2
    # With 3 m cables the drones fly up to 4.4 m high for the highest goal.
    bounding_box_threshold = 6.5
    # How fast a drone itself may fly, as opposed to its setpoint: above drone_speed_soft_limit the reward is
    # penalised, growing up to the limit; above drone_speed_limit the episode ends.
    drone_speed_limit = 2.0  # m/s
    drone_speed_soft_limit = 1.8  # m/s
    drone_speed_penalty_weight = 1.0
    # End an episode whose bodies move faster than anything in flight: a simulation that has started to diverge is
    # reset before it produces non-finite numbers, which would poison every environment through the policy update.
    max_body_speed = 25.0  # m/s

    # The goal tolerance the onboard runner uses (castor-main castor_policy). Not used in training: recorded here so a
    # run's saved config holds it, and the policy package copies it.
    goal_achieved_range = 0.3
    goal_achieved_ori_range = 0.4

    # S500 propulsion as castor-main models it: 11.5 N per motor at 1100 rad/s, thrust with speed squared.
    max_thrust_pp = 11.5  # N
    motor_thrust_coeff = 11.5 / 1100.0**2
    motor_torque_coeff = 0.0138 * 11.5 / 1100.0**2  # 0.0138 m of yaw torque per newton of thrust
    # A 2216 motor with a 9.4 in propeller takes 0.03 to 0.05 s; drawn per environment every episode.
    motor_time_constant = 0.0
    motor_time_constant_range = (0.0, 0.04)
    # PX4 quad-X: rotors 0 (front-right) and 1 (back-left) turn counter-clockwise, so they twist the body clockwise.
    rotor_directions = (-1.0, -1.0, 1.0, 1.0)
    initial_rotor_speed = 650.0  # rad/s at reset: hover with a third of the payload, 4.06 N per motor
    thrust_scale_range = (0.9, 1.1)  # per-drone thrust scale, resampled every episode: a worn propeller, a sagging battery
    linear_drag = (0.50, 0.30, 0.0)  # N/(m/s) on each drone, body frame

    # RAPTOR the way PX4's mc_raptor runs it: called on every physics step, its recurrent state advancing only every
    # raptor_native_every-th call (PX4: IMU_GYRO_RATEMAX // 100).
    raptor_native_every = 4

    # Cables that can go slack: the prismatic joint of each telescoping cable (0 at full length, negative when
    # shorter). An episode ends when a cable stays more than cable_slack_tolerance short for cable_slack_time; a cable
    # pulling less than cable_tension_ref is penalised in the reward. At rest each carries 1.5 N.
    cable_slide_joint_names = "rope_.*_slide"
    cable_slack_tolerance = 0.03  # m
    cable_slack_time = 0.2  # s
    slack_penalty_weight = 1.0
    cable_tension_ref = 0.5  # N

    # The point on each drone that the task calls its position, for the policy, RAPTOR, rewards and terminations
    # alike: "origin" is the body frame's origin, the point PX4 estimates and RAPTOR flies on the aircraft; "com" is
    # the body's centre of mass.
    drone_point: str = "origin"
    # PX4's estimator, the DDS and Wi-Fi links and the ESCs between the simulated bodies and the two controllers. Every
    # level of noise and every delay is drawn per episode from a range: see the config classes named in
    # vehicle/flight_stack.py. None: RAPTOR and the policy are given the true state (scripts/tools/
    # capture_policy_trace.py records the policy that way, as a reference for arithmetic).
    flight_stack: FlightStackCfg | None = FlightStackCfg()

    # RAPTOR setpoint generation (planning/setpoint.py). Setpoints move at 1 m/s at most, whatever the action. That is
    # also RAPTOR's velocity-error clip, so the velocity feedforward never asks RAPTOR for more than it was trained on.
    setpoint_step_scale = 0.02  # m per policy step: 1 m/s at unit action
    setpoint_max_speed: float | None = 1.0  # m/s; None: no bound
    # Clamp every action component to [-action_clip, action_clip] before it is used (setpoints and the smoothness
    # reward). The Gaussian policy itself is unbounded: without the clamp the first policy (2026-11-30) grew its actions
    # to ~32, so every setpoint always moved at 1 m/s and held the payload by circling ~3.4 times a second. None: no
    # clamp.
    action_clip: float | None = 1.0
    # Anti-windup only: caps how far the setpoint can run ahead of a drone that cannot keep up. It must stay well above
    # RAPTOR's 0.5 m error clip, or it binds during normal tracking.
    setpoint_leash = 1.5
    # Read the bodies' centre-of-mass offsets once instead of after every physics step (CastorHoverEnv.
    # _keep_com_offsets_cached). Only a speed switch: results are identical either way; turn it off if an event
    # randomizes centres of mass.
    cache_com_offsets: bool = True
    # Run the flight stack, RAPTOR and the motor models of each physics step as one CUDA graph (CastorHoverEnv.
    # _raptor_core, common/cuda_graph.py). Their hundreds of small kernels cost ~16 ms per policy step in launches
    # alone; the results are the same, the random draws come from a different stream. CUDA devices only.
    raptor_cuda_graph: bool = False
    # The rotor speed range RAPTOR's normalised motor command maps onto, as castor-main and PX4 map it: throttle u in
    # [0, 1] -> 1000 u + 100 rad/s.
    raptor_omega_min = 100.0
    raptor_omega_max = 1100.0
    # RAPTOR emits [front-right, back-right, back-left, front-left]; the rotors are in PX4 order [front-right,
    # back-left, front-left, back-right]. Entry j gives which output drives rotor body j.
    raptor_rotor_permutation = (0, 2, 3, 1)
    # Rotates the frame RAPTOR sees about body z, for an airframe that is not an X. 0.0 for the S500.
    raptor_yaw_offset_deg = 0.0

    # rewards
    pos_track_weight = 1.5
    ori_track_weight = 1.5
    action_smoothness_weight = 1.0  # penalises setpoint jitter
    force_penalty_weight = 0.5
    downwash_rew_weight = 0.5
    # Holding still at the goal: a bonus of weight * exp(-(payload position error / gate)^2) * exp(-mean drone speed /
    # speed scale). The other terms barely see a small oscillation of the drones under a payload that is already at its
    # goal; this one pays for a calm hover there and nothing on the way. 0: off. The scales are set from the policy at
    # step 75,000, late in its episodes (median payload error 0.084 m, median mean drone speed 0.17 m/s): it collects
    # about 30 % of the bonus, so there is a slope to climb.
    hold_still_weight = 0.5
    hold_still_goal_gate = 0.20  # m
    hold_still_speed_scale = 0.15  # m/s

    # Payload drop: in this share of episodes the payload falls off its rig at a time drawn from payload_drop_time_range
    # (castor-cad's payload latch). The rig flies on, lighter. PhysX cannot switch off a joint inside a running
    # articulation (measured 2026-12-11: the joint stayed attached), so the drop is the payload body taking the rig's
    # own mass, centre of mass and inertia (the rig's rig.yaml payload_drop, from castor-cad's physics file), scaled
    # like the randomized mass of the rig with its payload; they come back on reset. Needs a rig whose physics file
    # has the rig and its payload as separate bodies. 0: never.
    payload_drop_probability: float = 0.0
    payload_drop_time_range: tuple[float, float] = (2.0, 15.0)  # s into the episode

    # the payload's goal pose, drawn every episode
    goal_range = {
        "pos_x": (-1.0, 1.0),
        "pos_y": (-1.0, 1.0),
        "pos_z": (0.5, 1.5),
        "roll": (-math.pi / 4, math.pi / 4),
        "pitch": (-math.pi / 4, math.pi / 4),
        "yaw": (-math.pi, math.pi),
    }
    make_quat_unique_command = False

    # debug visualization
    debug_vis: bool = True
    marker_cfg_goal = FRAME_MARKER_CFG.copy()
    marker_cfg_goal.markers["frame"].scale = (0.1, 0.1, 0.1)
    marker_cfg_goal.prim_path = "/Visuals/Command/goal_pose"
    marker_cfg_body = FRAME_MARKER_CFG.copy()
    marker_cfg_body.markers["frame"].scale = (0.1, 0.1, 0.1)
    marker_cfg_body.prim_path = "/Visuals/Command/body_pose"

    # scene
    scene: InteractiveSceneCfg = InteractiveSceneCfg(num_envs=1, env_spacing=8.0, replicate_physics=True)

    events = EventCfg()

    def resolve_rig(self) -> dict:
        """Fit the config to its rig: the robot, one agent per drone and its spaces, the payload mass range and the
        rotors' speed at reset. The legacy rig is what the defaults above describe, so it changes nothing. Returns the
        rig's summary. Called when the environment is made, after every override; calling it again changes nothing.
        """
        d = rig_dir(self.rig)
        summary = read_summary(d)
        if d.resolve() == LEGACY_RIG.resolve():
            return summary
        n = int(summary["num_drones"])
        built = articulation_cfg(d)
        self.robot_cfg.spawn.asset_path = built.spawn.asset_path
        self.robot_cfg.spawn.usd_dir = built.spawn.usd_dir
        self.robot_cfg.init_state.joint_pos = built.init_state.joint_pos
        self.possible_agents = [f"falcon{i + 1}" for i in range(n)]
        self.num_drones = n
        self.action_spaces = dict.fromkeys(self.possible_agents, 3)
        self.observation_spaces = dict.fromkeys(self.possible_agents, (42 + n) * self.history_len)
        self.state_space = 30 + 18 * n
        # the payload (with its rig) within 20 % of its nominal mass, as the legacy rig's 0.4 kg +- 20 %
        mass = float(summary["payload"]["mass"])
        self.events.randomize_mass.params["mass_distribution_params"] = (0.8 * mass, 1.2 * mass)
        # rotors at reset at the speed that holds each drone and its share of the payload: thrust = k omega^2
        self.initial_rotor_speed = math.sqrt(float(summary["hover_thrust_per_motor"]) / self.motor_thrust_coeff)
        return summary


@configclass
class CastorHoverHisEnvCfg(CastorHoverEnvCfg):
    """The task as the teammate trained it in his runs 13 and 14 (Oct 2026), for reproducing them.

    His saved env configs (run13_env.yaml, run14_env.yaml) match CastorHoverEnvCfg except for:

    * 3072 envs;
    * no action clamp: his code had no action_clip, so the policy's unbounded actions were used as they came;
    * no hold-still bonus in run 13; run 14 adds weight 0.5 with a 0.2 m goal gate and a 0.15 m/s speed scale.

    The speed switches stay at their defaults (COM offsets cached, flight stack eager): neither existed in his code, and
    the COM cache gives identical results.
    """

    scene: InteractiveSceneCfg = InteractiveSceneCfg(num_envs=3072, env_spacing=8.0, replicate_physics=True)

    action_clip = None

    # run 13 (phase 1) has no bonus; run 14 (phase 2) sets hold_still_weight 0.5 with these scales
    hold_still_weight = 0.0
    hold_still_goal_gate = 0.2  # m
    hold_still_speed_scale = 0.15  # m/s

    cache_com_offsets = True
    raptor_cuda_graph = False
