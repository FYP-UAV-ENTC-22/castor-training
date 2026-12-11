# Copyright (c) 2022-2024, The Isaac Lab Project Developers.
# Copyright (c) 2026, CASTOR (FYP-UAV-ENTC-22).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The rig the task flies: N S500 quadrotors carrying a payload on cables that can go slack, as one articulation.

A rig is a folder with three files, all written by castor-main's castor_assets.training_rig (build_assets.py
--training-rig) from a castor-main rig file, its vehicle file and, for the real rig, castor-cad's physics file:

    rig.urdf     the articulation, rooted at the payload
    spawn.yaml   the joint angles of the spawn pose
    rig.yaml     its summary: number of drones, payload mass, the policy package's rig block

The task's `rig` config field names the folder (train.py --setup sets it from the setup); empty, it is legacy_rig, the
frozen rig every policy before castor-training was trained on. The URDF is converted to USD on first use and cached
in the folder's usd/; the converter redoes it whenever the URDF changes.
"""

from __future__ import annotations

from pathlib import Path

import yaml

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg

LEGACY_RIG = Path(__file__).parent / "data" / "legacy_rig"


def rig_dir(path: str | None) -> Path:
    """The rig folder `path` names, or the legacy rig when it is empty."""
    d = Path(path) if path else LEGACY_RIG
    for name in ("rig.urdf", "spawn.yaml", "rig.yaml"):
        if not (d / name).is_file():
            raise FileNotFoundError(f"rig folder {d} has no {name} (castor_assets.training_rig writes all three)")
    return d


def read_summary(d: Path) -> dict:
    return yaml.safe_load((d / "rig.yaml").read_text())


def articulation_cfg(d: Path) -> ArticulationCfg:
    """The articulation of the rig in folder `d`."""
    spawn_joint_pos = yaml.safe_load((d / "spawn.yaml").read_text())["joint_pos"]
    return ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Flycastor",
        spawn=sim_utils.UrdfFileCfg(
            asset_path=str((d / "rig.urdf").resolve()),
            usd_dir=str((d / "usd").resolve()),
            fix_base=False,
            merge_fixed_joints=False,
            self_collision=False,
            # Every joint is passive: the cable is a constraint, not a drive.
            joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
                target_type="none",
                gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0.0, damping=0.0),
            ),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=False,
                max_depenetration_velocity=10.0,
                enable_gyroscopic_forces=True,
            ),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=False,
                solver_position_iteration_count=8,
                solver_velocity_iteration_count=1,
                sleep_threshold=0.0,  # a payload hanging still must not fall asleep
                stabilization_threshold=0.001,
            ),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, 0.0),
            # Cables tilted outward at full length and the drones levelled again; every other joint stays at zero.
            joint_pos=spawn_joint_pos,
            joint_vel={".*": 0.0},
        ),
        actuators={
            "rotor_joints": ImplicitActuatorCfg(
                joint_names_expr=["Falcon.*_rotor_.*_joint"],
                stiffness=None,
                damping=None,
            ),
            "cable_joints": ImplicitActuatorCfg(
                joint_names_expr=["rope_.*"],
                stiffness=0.0,
                damping=0.0,
            ),
        },
    )


FLYCASTOR_S500_CFG = articulation_cfg(LEGACY_RIG)
"""The legacy rig (3 x S500, 0.4 kg disc, 3 m cables 120 degrees apart)."""
