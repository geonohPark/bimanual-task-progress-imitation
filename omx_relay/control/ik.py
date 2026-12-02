"""Differential IK, pose servo and cube-grasp geometry for the OMX arm.

Copied from the BME-thesis handover project (IsaacLab51/scripts/imitation_learning/robomimic/
omx_handover_ik.py) so this project does not depend on files outside its own folder. The grasp
constants below were measured for the 2.8 x 3.1 cm cube and are used unchanged for the cube
stages of the cup task. Import only after the sim app is running.
"""

from __future__ import annotations

import torch

import isaaclab.utils.math as PoseUtils

ARM_JOINT_PATTERN = ["joint[1-5]"]
EEF_BODY = "link7"
ACTION_SCALE = 0.25          # JointPositionActionCfg(scale=0.25, use_default_offset=True)
ARMS = ("left", "right")

# Gripper action units, measured from basket_put_teleop30_lowdim.hdf5.
GRIPPER_OPEN = 2.8
GRIPPER_SHUT = 0.0
# Humans close over ~14 steps (2.53 -> 2.04 -> 1.23 -> 0.4 -> 0 in demo_0). Snapping straight
# to 0 drives the fingers through the cube and PhysX ejects it -- the cube was flung ~0.9 m.
GRIPPER_RATE = 0.18

# Cap on how far the IK may move a joint in one control step (50 Hz).
MAX_JOINT_DELTA = 0.05

# Speed limits for the commanded pose (per control step at 50 Hz).
#
# Clamping joint speed alone does NOT make the motion smooth. The IK is a full-error
# correction -- given a goal it drives at whatever rate the clamp allows, saturates, then
# overshoots and rings near arrival. On screen that is a lunge followed by visible trembling,
# and it knocks the cube instead of gripping it. The fix is to never hand the IK a distant
# goal: interpolate a commanded pose toward the goal at bounded speed and let the IK track
# something that is only ever ~2 mm away.
LINEAR_STEP = 0.0016      # m per step -> 8 cm/s
ANGULAR_STEP = 0.012      # rad per step -> 0.6 rad/s

# Cap on how fast the setpoint's velocity may change. Without it the setpoint turns corners
# instantaneously -- fly up, stop, fly sideways, stop, fly down -- which reads on screen as a
# claw-machine grab rather than a person moving. Limiting acceleration means a direction change
# has to be carried out over several steps, which rounds every corner into an arc.
# 0.00012 m/step^2 reaches full speed in ~13 steps (0.27 s).
LINEAR_ACCEL = 0.00012


class PoseServo:
    """A commanded pose that chases a goal at bounded speed AND bounded acceleration."""

    def __init__(self, pos: torch.Tensor, quat: torch.Tensor):
        self.pos = pos.clone()
        self.quat = quat.clone()
        self.vel = torch.zeros_like(pos)

    def reset(self, pos: torch.Tensor, quat: torch.Tensor) -> None:
        self.pos = pos.clone()
        self.quat = quat.clone()
        self.vel = torch.zeros_like(pos)

    def advance(self, goal_pos: torch.Tensor, goal_quat: torch.Tensor,
                linear_step: float = LINEAR_STEP, angular_step: float = ANGULAR_STEP,
                linear_accel: float = LINEAR_ACCEL, speed: float = 1.0):
        # `speed` raises the top speed for long transits only; the final descent onto a cube
        # stays at 1.0, so the grasp geometry measured at that speed remains valid.
        #
        # Acceleration deliberately does NOT scale. Scaling it by speed^2 made the limit
        # collapse 9x at the moment a fast transit handed over to a slow precision phase, so
        # the servo could not arrest the velocity it had inherited: it overshot the cube and
        # burned all 250 steps of the descent without converging, dropping grasp success to
        # 3/8. One shared acceleration keeps every phase transition smooth.
        linear_step = linear_step * speed
        delta = goal_pos.view(3) - self.pos
        dist = float(torch.norm(delta).item())

        if dist > 1e-9:
            # Slow down on approach so the setpoint arrives at rest instead of overshooting
            # and oscillating: v_max = sqrt(2 * a * distance).
            v = min(linear_step, (2.0 * linear_accel * dist) ** 0.5)
            want_vel = delta * (v / dist)
        else:
            want_vel = torch.zeros_like(self.vel)

        dv = want_vel - self.vel
        dv_norm = float(torch.norm(dv).item())
        if dv_norm > linear_accel:
            dv = dv * (linear_accel / dv_norm)
        self.vel = self.vel + dv
        self.pos = self.pos + self.vel

        # limited slerp: rotate at most `angular_step` toward the goal orientation
        goal = goal_quat.view(1, 4)
        cur = self.quat.view(1, 4)
        if float(torch.sum(cur * goal).item()) < 0.0:
            goal = -goal
        rel = PoseUtils.quat_mul(goal, PoseUtils.quat_inv(cur))
        angle = 2.0 * torch.acos(torch.clamp(rel[0, 0].abs(), max=1.0))
        if float(angle.item()) > 1e-6:
            frac = min(1.0, angular_step / float(angle.item()))
            axis_angle = PoseUtils.axis_angle_from_quat(rel)[0] * frac
            norm = torch.norm(axis_angle)
            if float(norm.item()) > 1e-9:
                step_q = PoseUtils.quat_from_angle_axis(
                    norm.view(1), (axis_angle / norm).view(1, 3))
                self.quat = PoseUtils.quat_mul(step_q, cur)[0]
        return self.pos, self.quat

    def reached(self, goal_pos: torch.Tensor, tol: float) -> bool:
        return float(torch.norm(goal_pos.view(3) - self.pos).item()) <= tol

# Cube pose in link7's frame with the gripper WIDE OPEN and positioned to close, averaged over
# 12 recorded human grasps per arm (probe_grasp_offset.py). The USD exposes no end-effector
# body, so this is the only reliable way to know where the gripper actually closes.
#
# It must be measured wide open, not at the instant the action crosses to "shut": link7 is one
# of the fingers and its frame rotates with the gripper joint, so an offset taken mid-close
# describes a hand that is already half shut. A scripted grasp approaches wide open, and using
# the mid-close numbers put the fingers beside the cube instead of around it -- the arm hit its
# target to 3 mm and closed on nothing.
GRASP_OFFSET = {
    "left": (0.05209, 0.05799, -0.00505),
    "right": (0.06200, 0.05140, 0.00300),
}
# link7 orientation at that same moment, in the robot root frame with the approach azimuth
# rotated out so it can be re-applied at any azimuth. (w, x, y, z)
GRASP_QUAT_DEROT = {
    "left": (0.74378, -0.41194, 0.52438, -0.04603),
    "right": (0.73780, -0.20820, 0.59320, -0.24600),
}

# Extra wrist pitch applied on top of the measured orientation, in radians.
#
# The measured value alone picks the cube up only 1 time in 5 -- the fingers meet it at a bad
# angle and jam, which is what "the gripper never closes all the way" looked like on screen.
# probe_grasp_success.py drives the full approach-close-lift and scores how far the cube rose;
# for the left arm +5 and +10 deg both scored 5/5 (mean lift 12.1 cm) against 1/5 at 0 deg.
# Both swept with probe_grasp_success.py at the final motion profile, grasping where each arm
# actually grasps (the right arm off the platform, not off the spawn it cannot reach):
#   left   -10:0/3   0:2/3   +10:3/3   +20:2/3   +30:0/3
#   right  -20:3/4  -10:3/4    0:4/4   +10:0/4   +20:0/4   +30:0/4
# They differ because the right arm picks off the 2 cm platform, a different approach geometry.
# Re-swept after the platform moved to (-0.3127, 0.300) and grew to 8 cm tall. The optimum
# moves with the platform height -- at 2 cm the right arm wanted 0 deg, at 8 cm it wants -10,
# and +10 (which used to be fine) now fails outright:
#   right @ 8cm  -20:2/4  -10:4/4  0:3/4  +10:0/4  +20:0/4  +30:0/4
# Wrist pitch at the grasp, per arm. Swept against *tolerance* -- how far the cube may sit from
# where the hand aims and still be picked up -- not merely against success when it is dead centre.
#
# The right arm's -10 deg was swept when the platform was 2cm tall. Raising it to 8cm changed the
# approach angle, and the stale value left the hand tilted enough that one finger reached the cube
# first and shoved it: tolerance measured +-1cm in x, against a placement spread of 3.8cm, so the
# right arm missed nearly every time no matter how well the policy aimed. Widening the gripper did
# nothing (2.8 and 6.8 failed identically at 2cm) because the fingers were never the constraint.
#
# Measured at the 8cm platform, offsets in cm, 2-3 trials each:
# Right arm, off the 8cm platform:
#     -20 deg   x: 1cm
#     -10 deg   x: 1cm          <- what rounds 1-4 were generated with
#       0 deg   x: 4cm   y: >=5cm
#      +5 deg   x: 5cm   y: <4cm
#
# Left arm, off the table at the spawn zone:
#     -10 deg   x: ~0cm
#       0 deg   x: 2cm          <- covers the +-2cm spawn randomization
#      +5 deg   unstable (fails at 0cm, succeeds at 2cm)
#     +10 deg   succeeds only in a 1cm band, failing at 0cm   <- what rounds 1-5 used
#     +20 deg   never
#
# Both arms want 0. The left arm's +10 was set before the platform went to 8cm; it survived the
# redesign because the left arm still picks off the table and the value looked unrelated. It was
# not: the approach that follows changed, and the tilted hand clipped the cube at dead centre while
# succeeding 1cm off. That is why the left arm lifted the cube only 78% of the time on a motion
# task 1 performs at ~97%. Re-measure this whenever the geometry or the motion speed changes.
GRASP_PITCH_ADJUST = {
    "left": 0.0,
    "right": 0.0,
}


def dls_step(jacobian: torch.Tensor, error: torch.Tensor, damping: float) -> torch.Tensor:
    jt = jacobian.transpose(-1, -2)
    eye = torch.eye(jacobian.shape[0], device=jacobian.device, dtype=jacobian.dtype)
    inv = torch.linalg.solve(jacobian @ jt + (damping * damping) * eye, error.unsqueeze(-1))
    return (jt @ inv).squeeze(-1)


def rotation_error_axis_angle(current_rot: torch.Tensor, target_rot: torch.Tensor) -> torch.Tensor:
    delta_rot = target_rot @ current_rot.transpose(-1, -2)
    delta_quat = PoseUtils.quat_from_matrix(delta_rot)
    if delta_quat.ndim == 1:
        delta_quat = delta_quat.unsqueeze(0)
    return PoseUtils.axis_angle_from_quat(delta_quat)[0]


class ArmIK:
    """Turns a world-frame link7 target into the 5-D arm slice of the action vector."""

    def __init__(self, env, robot_name: str, clip_cfg: dict, device):
        self.robot = env.scene[robot_name]
        self.device = device
        self.body_id = int(self.robot.find_bodies(EEF_BODY)[0][0])
        self.joint_ids = torch.as_tensor(
            self.robot.find_joints(ARM_JOINT_PATTERN)[0], device=device, dtype=torch.long
        )
        names = ("joint1", "joint2", "joint3", "joint4", "joint5")
        self.lower = torch.tensor([clip_cfg[n][0] for n in names], device=device)
        self.upper = torch.tensor([clip_cfg[n][1] for n in names], device=device)

    def eef_pose_w(self, env_id: int):
        return (self.robot.data.body_pos_w[env_id, self.body_id, :3],
                self.robot.data.body_quat_w[env_id, self.body_id, :])

    def _jacobian(self, env_id: int) -> torch.Tensor:
        jid = self.body_id - 1 if self.robot.is_fixed_base else self.body_id
        jac = self.robot.root_physx_view.get_jacobians()
        jac = (torch.as_tensor(jac, device=self.device, dtype=torch.float32)
               if not isinstance(jac, torch.Tensor) else jac.to(self.device, torch.float32))
        jac = jac[env_id, jid, :, self.joint_ids].clone()
        root_rot_inv = PoseUtils.matrix_from_quat(
            PoseUtils.quat_inv(self.robot.data.root_quat_w[env_id:env_id + 1]))[0]
        jac[0:3, :] = root_rot_inv @ jac[0:3, :]
        jac[3:6, :] = root_rot_inv @ jac[3:6, :]
        return jac

    def action(self, target_pos_w, target_quat_w, env_id: int,
               orientation_weight: float = 0.03, damping: float = 0.06,
               max_delta: float = MAX_JOINT_DELTA) -> torch.Tensor:
        root_pos = self.robot.data.root_pos_w[env_id:env_id + 1]
        root_quat = self.robot.data.root_quat_w[env_id:env_id + 1]
        tgt_pos_b, tgt_quat_b = PoseUtils.subtract_frame_transforms(
            root_pos, root_quat, target_pos_w.view(1, 3), target_quat_w.view(1, 4))
        ee_pos_w, ee_quat_w = self.eef_pose_w(env_id)
        ee_pos_b, ee_quat_b = PoseUtils.subtract_frame_transforms(
            root_pos, root_quat, ee_pos_w.view(1, 3), ee_quat_w.view(1, 4))

        pos_error = tgt_pos_b[0] - ee_pos_b[0]
        cur_rot = PoseUtils.matrix_from_quat(ee_quat_b.view(1, 4))[0]
        tgt_rot = PoseUtils.matrix_from_quat(tgt_quat_b.view(1, 4))[0]
        rot_error = rotation_error_axis_angle(cur_rot, tgt_rot) * 0.5

        jac = self._jacobian(env_id)
        task_jac = torch.cat([jac[0:3, :], orientation_weight * jac[3:6, :]], dim=0)
        task_err = torch.cat([pos_error, orientation_weight * rot_error], dim=0)
        dq = torch.clamp(dls_step(task_jac, task_err, damping), -max_delta, max_delta)

        q_cur = self.robot.data.joint_pos[env_id, self.joint_ids]
        q_def = self.robot.data.default_joint_pos[env_id, self.joint_ids]
        q_des = torch.clamp(q_cur + dq, min=self.lower, max=self.upper)
        return (q_des - q_def) / ACTION_SCALE


def grasp_pose(ik: ArmIK, arm: str, cube_pos_w: torch.Tensor, env_id: int, device,
               pitch_adjust: float | None = None):
    """link7 pose that puts the gripper's closing point on `cube_pos_w`.

    `pitch_adjust` (radians) tilts the wrist within the vertical plane containing the reach
    direction. Defaults to the per-arm value in GRASP_PITCH_ADJUST; pass an explicit number
    to override (the probes sweep it).
    """
    if pitch_adjust is None:
        pitch_adjust = GRASP_PITCH_ADJUST[arm]
    root_pos = ik.robot.data.root_pos_w[env_id:env_id + 1]
    root_quat = ik.robot.data.root_quat_w[env_id:env_id + 1]
    identity = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=device)
    cube_b, _ = PoseUtils.subtract_frame_transforms(
        root_pos, root_quat, cube_pos_w.view(1, 3), identity)

    azim = torch.atan2(cube_b[0, 1], cube_b[0, 0]).view(1)
    z_axis = torch.tensor([[0.0, 0.0, 1.0]], device=device)
    quat_b = PoseUtils.quat_mul(
        PoseUtils.quat_from_angle_axis(azim, z_axis),
        torch.tensor([GRASP_QUAT_DEROT[arm]], device=device),
    )
    quat_w = PoseUtils.quat_mul(root_quat, quat_b)

    if pitch_adjust != 0.0:
        reach = (cube_pos_w.view(3) - root_pos[0]).clone()
        reach[2] = 0.0
        norm = torch.norm(reach)
        if float(norm.item()) > 1e-6:
            reach = reach / norm
            axis = torch.tensor([[-reach[1], reach[0], 0.0]], device=device)
            dq = PoseUtils.quat_from_angle_axis(
                torch.tensor([pitch_adjust], device=device), axis)
            quat_w = PoseUtils.quat_mul(dq, quat_w.view(1, 4))

    rot_w = PoseUtils.matrix_from_quat(quat_w.view(1, 4))[0]
    offset = torch.tensor(GRASP_OFFSET[arm], device=device, dtype=torch.float32)
    pos_w = cube_pos_w.view(3) - rot_w @ offset
    return pos_w, quat_w.view(4)
