"""Gym registration for the cup task. Import after the sim app is running."""

import gymnasium as gym

TASK_ID = "Omx-Cup-Handover-v0"
PLAY_TASK_ID = "Omx-Cup-Handover-Play-v0"
CUP3_TASK_ID = "Omx-Cup3-v0"          # three cubes, then the cup (cup3_env_cfg)
RELAY_TASK_ID = "Omx-Relay-v0"        # cube relay left -> right -> left (relay_env_cfg)
STACK_TASK_ID = "Omx-Stack-v0"        # alternating three-cube stack and unstack (stack_env_cfg)

for _tid, _mod, _cfg in ((TASK_ID, "base_env_cfg", "BaseEnvCfg"),
                         (PLAY_TASK_ID, "base_env_cfg", "BaseEnvCfg_PLAY"),
                         (CUP3_TASK_ID, "cup3_env_cfg", "Cup3EnvCfg"),
                         (RELAY_TASK_ID, "relay_env_cfg", "RelayEnvCfg"),
                         (STACK_TASK_ID, "stack_env_cfg", "StackEnvCfg")):
    if _tid not in gym.registry:
        gym.register(
            id=_tid,
            entry_point="isaaclab.envs:ManagerBasedRLEnv",
            kwargs={"env_cfg_entry_point": f"{__name__}.{_mod}:{_cfg}"},
            disable_env_checker=True,
        )
