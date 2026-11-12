"""R8 matched mjlab-inspired reward/PD package, without phase or action delay."""
import math
from isaaclab.utils import configclass
from isaaclab.actuators import IdealPDActuatorCfg
from isaaclab.managers import SceneEntityCfg, RewardTermCfg as Rew, EventTermCfg as Event, TerminationTermCfg as Done
from isaaclab.envs import mdp as core
from robot_lab.tasks.manager_based.locomotion.velocity.mdp import mjlab_style as m
from .gait_delay_env_cfg import UnitreeGo2FlatResetLinearDelayEnvCfg


@configclass
class UnitreeGo2MjlabStyleEnvCfg(UnitreeGo2FlatResetLinearDelayEnvCfg):
    mjlab_active_threshold: float = 0.1

    def __post_init__(self):
        super().__post_init__()
        self.events.action_delay=None
        self.scene.robot.actuators['legs']=IdealPDActuatorCfg(
            joint_names_expr=['.*'],
            stiffness={'.*_hip_joint':20.,'.*_thigh_joint':20.,'.*_calf_joint':40.},
            damping={'.*_hip_joint':1.,'.*_thigh_joint':1.,'.*_calf_joint':2.},
            actuator_effort_limit={'.*_hip_joint':23.5,'.*_thigh_joint':23.5,'.*_calf_joint':45.},
            joint_effort_limit={'.*_hip_joint':23.5,'.*_thigh_joint':23.5,'.*_calf_joint':45.},
            joint_velocity_limit=30., armature={'.*_hip_joint':.01,'.*_thigh_joint':.01,'.*_calf_joint':.02})
        self.actions.joint_pos.scale=.25
        self.scene.robot.init_state.pos=(0.,0.,.32)
        self.scene.robot.init_state.joint_pos={'.*R_hip_joint':.1,'.*L_hip_joint':-.1,'.*_thigh_joint':.9,'.*_calf_joint':-1.8}
        # Retain only the existing no-phase gait synchronization from the old reward package.
        for name in list(self.rewards.to_dict()):
            term=getattr(self.rewards,name,None)
            if hasattr(term,'weight') and name!='feet_gait':term.weight=0.
        foot=SceneEntityCfg('robot',body_names='.*_foot')
        sensor=SceneEntityCfg('contact_forces',body_names='.*_foot')
        joints=SceneEntityCfg('robot',joint_names=self.joint_names,preserve_order=True)
        self.rewards.track_lin_vel_xy_exp=Rew(func=m.track_linear,weight=1.,params={'command_name':'base_velocity'})
        self.rewards.track_ang_vel_z_exp=Rew(func=m.track_angular,weight=1.,params={'command_name':'base_velocity'})
        self.rewards.flat_orientation_l2=Rew(func=core.flat_orientation_l2,weight=-1.)
        self.rewards.ang_vel_xy_l2=Rew(func=core.ang_vel_xy_l2,weight=-.05)
        self.rewards.mj_posture=Rew(func=m.posture,weight=1.,params={'command_name':'base_velocity','asset_cfg':joints})
        self.rewards.mj_angular_momentum=Rew(func=m.angular_momentum,weight=-.025)
        self.rewards.is_terminated=Rew(func=core.is_terminated,weight=-200.)
        self.rewards.joint_acc_l2=Rew(func=core.joint_acc_l2,weight=-2.5e-7)
        self.rewards.joint_pos_limits=Rew(func=core.joint_pos_limits,weight=-10.)
        self.rewards.action_rate_l2=Rew(func=core.action_rate_l2,weight=-.05)
        self.rewards.feet_clearance_cost=Rew(func=m.clearance,weight=-1.,params={'command_name':'base_velocity','asset_cfg':foot,'target_height':.10})
        self.rewards.feet_slide=Rew(func=m.slip,weight=-.25,params={'command_name':'base_velocity','asset_cfg':foot,'sensor_cfg':sensor})
        self.rewards.mj_soft_landing=Rew(func=m.soft_landing,weight=-.001,params={'command_name':'base_velocity','sensor_cfg':sensor})
        self.rewards.stand_still=Rew(func=m.stand_still,weight=-1.,params={'command_name':'base_velocity','asset_cfg':joints})
        self.observations.policy.joint_pos.func=m.joint_pos_biased
        self.observations.critic.joint_pos.func=m.joint_pos_biased
        self.events.randomize_apply_external_force_torque=None
        self.events.randomize_rigid_body_mass_base=None
        self.events.randomize_rigid_body_mass_others=None
        self.events.randomize_actuator_gains=None
        self.events.randomize_reset_base.params['pose_range'].update(z=(0.,0.),roll=(0.,0.),pitch=(0.,0.))
        self.events.randomize_reset_base.params['velocity_range']={k:(0.,0.) for k in ('x','y','z','roll','pitch','yaw')}
        self.events.randomize_reset_joints.params['position_range']=(1.,1.)
        # Current backend material API; same event in both arms.
        self.events.randomize_rigid_body_material.params.update(asset_cfg=foot,static_friction_range=(.3,1.6),dynamic_friction_range=(.3,1.6),restitution_range=(0.,0.))
        self.events.r8_no_delay_check=Event(func=m.no_delay_receipt,mode='reset')
        self.terminations.illegal_contact=Done(func=core.illegal_contact,params={'sensor_cfg':SceneEntityCfg('contact_forces',body_names='^(?!.*_foot).*'),'threshold':10.})
        self.terminations.fell_over=Done(func=core.bad_orientation,params={'limit_angle':math.radians(70.)})
        for name in list(self.rewards.to_dict()):
            term=getattr(self.rewards,name,None)
            if hasattr(term,"weight") and term.weight==0.:setattr(self.rewards,name,None)


@configclass
class UnitreeGo2MjlabRobustEnvCfg(UnitreeGo2MjlabStyleEnvCfg):
    def __post_init__(self):
        # Take existing robot_lab robust events before constructing matched baseline.
        import copy
        robust=UnitreeGo2FlatResetLinearDelayEnvCfg()
        super().__post_init__()
        for name in ('randomize_rigid_body_mass_base','randomize_rigid_body_mass_others','randomize_actuator_gains','randomize_reset_base','randomize_reset_joints'):
            setattr(self.events,name,copy.deepcopy(getattr(robust.events,name)))
        self.terminations.illegal_contact=copy.deepcopy(robust.terminations.illegal_contact)
        self.terminations.fell_over=None
        assert self.events.action_delay is None
