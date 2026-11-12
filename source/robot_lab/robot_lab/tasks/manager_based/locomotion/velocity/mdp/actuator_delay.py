"""Configure built-in Newton actuator delay and randomize it through its API."""

import json
from pathlib import Path

import torch

from isaaclab.actuators import DCMotorCfg, DelayedPDActuatorCfg
from isaaclab.utils import configclass


@configclass
class NativeDelayedDCMotorCfg(DCMotorCfg, DelayedPDActuatorCfg):
    """Compose built-in DC clamping and delay schemas on the native path.

    Native schema authoring recognizes both config bases. The built-in delayed
    PD class selects its delay schema while DCMotorCfg retains the DC torque
    envelope. No custom actuator execution or action buffering is implemented.
    Requires sim.use_newton_actuators=True.
    """

    class_type: str = "isaaclab.actuators.actuator_pd:DelayedPDActuator"
    min_delay: int = 0
    max_delay: int = 8


def randomize_native_delay(env, env_ids, asset_cfg, delay_steps=(0, 4, 8)):
    """One lag per environment, shared by its joints until the next reset.

    The native schema uses max_delay as a fixed initial lag; it does not sample
    min_delay/max_delay. Change the live built-in delay parameter at reset.
    Lags count physics steps (5 ms here), not policy steps or solver substeps.
    """
    # Adapter imports USD; defer until the simulation application has started.
    from isaaclab.actuators.newton import read_group_parameter, write_group_parameter

    robot = env.scene[asset_cfg.name]
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    elif isinstance(env_ids, slice):
        env_ids = torch.arange(env.num_envs, device=env.device)[env_ids]
    if len(env_ids) == 0:
        return
    collection = robot.actuators
    values = read_group_parameter(collection, "legs", "delay", "delay_steps")
    choices = torch.tensor(delay_steps, dtype=values.dtype, device=env.device)
    sampled = choices[torch.randint(len(choices), (len(env_ids), 1), device=env.device)]
    write_group_parameter(collection, "legs", "delay", "delay_steps",
                          sampled.expand(-1, values.shape[1]), env_ids=env_ids)
    if not getattr(env, "_go2_delay_receipt_written", False):
        from newton.actuators import ClampingDCMotor

        group = collection["legs"]
        actuators = group if isinstance(group, tuple) else (group,)
        has_dc = any(any(isinstance(c, ClampingDCMotor) for c in act.clamping) for act in actuators)
        assert has_dc, "Native delay must retain the baseline DC motor torque envelope."
        actual = read_group_parameter(collection, "legs", "delay", "delay_steps")[env_ids]
        assert torch.equal(actual, sampled.expand_as(actual))
        receipt = {"implementation": "Isaac Lab built-in NewtonActuatorDelayAPI",
                   "physics_dt": env.physics_dt, "policy_dt": env.step_dt,
                   "delay_steps": list(delay_steps), "delay_seconds": [x * env.physics_dt for x in delay_steps],
                   "same_lag_all_joints": True, "resample": "per-environment reset",
                   "native_dc_motor_clamping": has_dc, "reset_envs": len(env_ids),
                   "sampled_histogram": {str(x): int((sampled == x).sum()) for x in delay_steps}}
        Path("actuator_delay_receipt.json").write_text(json.dumps(receipt, indent=2))
        print(f"[GO2_DELAY] {receipt}")
        env._go2_delay_receipt_written = True
