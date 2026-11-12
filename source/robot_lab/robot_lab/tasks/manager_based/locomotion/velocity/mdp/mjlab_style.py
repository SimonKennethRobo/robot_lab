"""No-phase mjlab-style reward port for the matched R8 Newton experiment.

Whole-body momentum uses Newton's body-frame inertia rotated by link orientation.
These are adapted equations, not an assertion of simulator equivalence.
"""
import json
from pathlib import Path
import torch


def active(env, command_name):
    c = env.command_manager.get_command(command_name)
    return (c[:, :2].norm(dim=1) + c[:, 2].abs()) > getattr(env.cfg, 'mjlab_active_threshold', 0.1)


def track_linear(env, command_name, variance=0.25):
    v = env.scene['robot'].data.root_link_lin_vel_b.torch
    c = env.command_manager.get_command(command_name)
    return torch.exp(-((c[:, :2]-v[:, :2]).square().sum(1)+2*v[:, 2].square())/variance)


def track_angular(env, command_name, variance=0.5):
    v = env.scene['robot'].data.root_link_ang_vel_b.torch
    c = env.command_manager.get_command(command_name)
    return torch.exp(-((c[:, 2]-v[:, 2]).square()+.05*v[:, :2].square().sum(1))/variance)


def posture(env, command_name, asset_cfg):
    a = env.scene[asset_cfg.name]
    ids = asset_cfg.joint_ids
    names = [a.joint_names[i] for i in ids] if not isinstance(ids, slice) else a.joint_names[ids]
    standing = torch.tensor([.05 if 'hip' in n else .1 if 'thigh' in n else .15 for n in names],device=env.device)
    walking = torch.tensor([.15 if 'hip' in n else .35 if 'thigh' in n else .5 for n in names],device=env.device)
    std = torch.where(active(env,command_name)[:,None],walking[None],standing[None])
    error = a.data.joint_pos.torch[:,ids]-a.data.default_joint_pos.torch[:,ids]
    return torch.exp(-(error/std).square().mean(1))


def stand_still(env, command_name, asset_cfg):
    a=env.scene[asset_cfg.name]
    return (a.data.joint_pos.torch[:,asset_cfg.joint_ids]-a.data.default_joint_pos.torch[:,asset_cfg.joint_ids]).square().sum(1)*(~active(env,command_name))


def clearance(env, command_name, asset_cfg, target_height=.10):
    a=env.scene[asset_cfg.name];ids=asset_cfg.body_ids
    return ((a.data.body_link_pos_w.torch[:,ids,2]-target_height).abs()*a.data.body_link_lin_vel_w.torch[:,ids,:2].norm(dim=-1)).sum(1)*active(env,command_name)


def slip(env, command_name, asset_cfg, sensor_cfg):
    a=env.scene[asset_cfg.name];s=env.scene.sensors[sensor_cfg.name]
    contact=s.data.current_contact_time.torch[:,sensor_cfg.body_ids]>0
    return (a.data.body_link_lin_vel_w.torch[:,asset_cfg.body_ids,:2].square().sum(-1)*contact).sum(1)*active(env,command_name)


def soft_landing(env, command_name, sensor_cfg):
    s=env.scene.sensors[sensor_cfg.name];ids=sensor_cfg.body_ids
    touchdown=s.compute_first_contact(env.step_dt).torch if hasattr(s.compute_first_contact(env.step_dt),'torch') else s.compute_first_contact(env.step_dt)
    return (s.data.net_forces_w.torch[:,ids].norm(dim=-1)*touchdown[:,ids]).sum(1)*active(env,command_name)


def rotation_xyzw(q):
    x,y,z,w=q.unbind(-1)
    return torch.stack((1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w),2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w),2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)),dim=-1).reshape(*q.shape[:-1],3,3)


def centroidal_momentum(mass, pos, vel, omega, inertia_body, quat_xyzw):
    total=mass.sum(1,keepdim=True)
    com=(pos*mass[...,None]).sum(1,keepdim=True)/total[...,None]
    vcom=(vel*mass[...,None]).sum(1,keepdim=True)/total[...,None]
    rot=rotation_xyzw(quat_xyzw)
    local_omega=(rot.transpose(-1,-2)@omega[...,None])
    spin=(rot@inertia_body@local_omega).squeeze(-1)
    orbital=torch.cross(pos-com,mass[...,None]*(vel-vcom),dim=-1)
    return (spin+orbital).sum(1)


def angular_momentum(env):
    d=env.scene['robot'].data
    h=centroidal_momentum(d.body_mass.torch,d.body_com_pos_w.torch,d.body_com_lin_vel_w.torch,d.body_com_ang_vel_w.torch,d.body_inertia.torch.reshape(env.num_envs,-1,3,3),d.body_link_quat_w.torch)
    return h.square().sum(-1)


def joint_pos_biased(env, asset_cfg):
    a=env.scene[asset_cfg.name]
    if not hasattr(env,'_r8_encoder_bias'):
        env._r8_encoder_bias=torch.empty_like(a.data.joint_pos.torch).uniform_(-.015,.015)
    return (a.data.joint_pos.torch-a.data.default_joint_pos.torch+env._r8_encoder_bias)[:,asset_cfg.joint_ids]


def no_delay_receipt(env, env_ids):
    """Assert that no native delay actuator/schema survived configuration inheritance."""
    if getattr(env,'_r8_receipt_written',False):return
    from isaaclab.actuators import IdealPDActuatorCfg, DelayedPDActuatorCfg
    from isaaclab.actuators.newton import read_group_parameter
    cfg=env.cfg.scene.robot.actuators['legs']
    assert isinstance(cfg,IdealPDActuatorCfg) and not isinstance(cfg,DelayedPDActuatorCfg)
    assert getattr(env.cfg.events,'action_delay',None) is None
    try:
        values=read_group_parameter(env.scene['robot'].actuators,'legs','delay','delay_steps')
    except (KeyError,ValueError,AttributeError,RuntimeError) as exc:
        # Native API rejects absent delay family. Exact error is retained for audit.
        native_delay={'absent':True,'lookup_error':str(exc)}
    else:
        assert torch.all(values==0), 'Unexpected live actuator delay'
        native_delay={'absent':False,'all_zero':True}
    Path('no_delay_receipt.json').write_text(json.dumps({'actuator_class':str(cfg.class_type),'native_delay':native_delay,'physics_dt':env.physics_dt,'policy_dt':env.step_dt},indent=2))
    env._r8_receipt_written=True
