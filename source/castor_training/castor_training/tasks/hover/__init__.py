# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The CASTOR hover task (env.CastorHoverEnv, configured by env_cfg.py), registered under two gymnasium ids.

* Castor-S500-PX4-Hover-v0: the task as castor-training trains it (agents/skrl_mappo_cfg.yaml).
* Castor-S500-PX4-Hover-His-v0: the teammate's recipe of Oct 2026 (his runs 13 and 14), for reproducing them: his
  agent yaml as his run saved it, 3072 envs and no action clamp. His agent yaml is written for skrl 1.4.x (the team
  fork FYP-UAV-ENTC-22/skrl at 296eb1c, version 1.4.3): there the policy's `input: STATES` is each drone's own
  observation. Under skrl >= 2.0 STATES is the global state, so train it with skrl 1.4.3.
"""

import gymnasium as gym

from . import agents

gym.register(
    id="Castor-S500-PX4-Hover-v0",
    entry_point=f"{__name__}.env:CastorHoverEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:CastorHoverEnvCfg",
        "skrl_mappo_cfg_entry_point": f"{agents.__name__}:skrl_mappo_cfg.yaml",
    },
)

gym.register(
    id="Castor-S500-PX4-Hover-His-v0",
    entry_point=f"{__name__}.env:CastorHoverEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:CastorHoverHisEnvCfg",
        "skrl_mappo_cfg_entry_point": f"{agents.__name__}:skrl_mappo_his_cfg.yaml",
    },
)
