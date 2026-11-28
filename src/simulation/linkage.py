"""Scratch linkage reconstruction and physical weld residual checks."""

import mujoco
import numpy as np

from .constants import CLOSURE_TOL
from .math3d import _angular_error, _hinge_angle, _matrix, _quaternion, _rotation


class LinkageMixin:
    def _set_ball(self, data, joint, parent_rotation, child_rotation):
        body = self.model.jnt_bodyid[joint]
        nominal = _matrix(self.model.body_quat[body])
        quat = _quaternion(nominal.T @ parent_rotation.T @ child_rotation)
        address = self.model.jnt_qposadr[joint]
        data.qpos[address:address + 4] = quat


    def reconstruct(self, result, live_data):
        """Build/validate full candidate configuration; live_data stays unchanged."""
        m, d = self.model, self.scratch
        mujoco.mj_copyData(d, m, live_data)
        # Reset robot coordinates only; unrelated ball/freejoint state is copied.
        for joint in list(self.motor_ids) + self.passive_ids:
            address = m.jnt_qposadr[joint]
            d.qpos[address] = m.qpos0[address]
        for joint in self.ball_ids:
            address = m.jnt_qposadr[joint]
            d.qpos[address:address + 4] = m.qpos0[address:address + 4]
        d.qpos[self.motor_addresses] = result.angles
        mujoco.mj_kinematics(m, d)
        site_rotation = _matrix(m.site_quat[self.site_id])
        plate_rotation = result.rotation @ site_rotation.T

        # Forward leg 3: motor -> upper link -> spherical plate joint.
        hinge = self.passive_ids[2]
        upper = self.upper_ids[2]
        motor_body = m.jnt_bodyid[self.motor_ids[2]]
        nominal_upper = d.xmat[motor_body].reshape(3, 3) @ _matrix(m.body_quat[upper])
        source = m.body_pos[self.plate_id]
        target = nominal_upper.T @ (result.attachments[2] - result.elbows[2])
        angle = _hinge_angle(m.jnt_axis[hinge], source, target)
        d.qpos[m.jnt_qposadr[hinge]] = angle + m.qpos0[m.jnt_qposadr[hinge]]
        upper_rotation = nominal_upper @ _rotation(m.jnt_axis[hinge], angle)
        self._set_ball(d, self.ball_ids[2], upper_rotation, plate_rotation)

        # Reverse-tree legs: motor + weld fixes lower body, then recover upper
        # orientation and the spherical joint that connects it to the plate.
        for index in (0, 1):
            weld = self.weld_ids[index]
            motor_body = m.jnt_bodyid[self.motor_ids[index]]
            lower = self.lower_ids[index]
            lower_rotation = d.xmat[motor_body].reshape(3, 3) @ _matrix(m.eq_data[weld, 6:10])
            hinge = self.passive_ids[index]
            nominal_lower = _matrix(m.body_quat[lower])
            source = -nominal_lower.T @ m.body_pos[lower]
            target = lower_rotation.T @ (result.attachments[index] - result.elbows[index])
            angle = -_hinge_angle(m.jnt_axis[hinge], source, target)
            upper_rotation = lower_rotation @ _rotation(m.jnt_axis[hinge], -angle) @ nominal_lower.T
            d.qpos[m.jnt_qposadr[hinge]] = angle + m.qpos0[m.jnt_qposadr[hinge]]
            self._set_ball(d, self.ball_ids[index], plate_rotation, upper_rotation)
        if not np.all(np.isfinite(d.qpos)):
            raise ValueError("Candidate contains nonfinite coordinates.")
        mujoco.mj_forward(m, d)
        if np.linalg.norm(d.site_xpos[self.site_id] - result.position) > CLOSURE_TOL:
            raise ValueError("Reconstructed plate position does not match IK target.")
        if _angular_error(d.site_xmat[self.site_id].reshape(3, 3), result.rotation) > CLOSURE_TOL:
            raise ValueError("Reconstructed plate orientation does not match IK target.")
        for index, (ball, passive) in enumerate(zip(self.ball_ids, self.passive_ids)):
            if (np.linalg.norm(d.xanchor[ball] - result.attachments[index]) > CLOSURE_TOL
                    or np.linalg.norm(d.xanchor[passive] - result.elbows[index]) > CLOSURE_TOL):
                raise ValueError("Reconstructed linkage anchors do not close.")
        self.check_welds(d)
        return d


    def weld_residuals(self, data):
        """Named physical residuals, independent of scaled equality solver rows."""
        m = self.model
        residuals = []
        for weld in self.weld_ids:
            first, second = m.eq_obj1id[weld], m.eq_obj2id[weld]
            first_rotation = data.xmat[first].reshape(3, 3)
            expected_position = data.xpos[first] + first_rotation @ m.eq_data[weld, 3:6]
            expected_rotation = first_rotation @ _matrix(m.eq_data[weld, 6:10])
            residuals.append((
                mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_EQUALITY, weld),
                float(np.linalg.norm(data.xpos[second] - expected_position)),
                _angular_error(data.xmat[second].reshape(3, 3), expected_rotation),
            ))
        return residuals


    def check_welds(self, data, tolerance=CLOSURE_TOL, angular_tolerance=None):
        angular_tolerance = tolerance if angular_tolerance is None else angular_tolerance
        for weld, (name, position_error, angle_error) in zip(self.weld_ids, self.weld_residuals(data)):
            if not data.eq_active[weld]:
                raise ValueError(
                    f"Loop-closing weld '{name}' is inactive at t={data.time:.6f}s. "
                    "Both loop welds must remain enabled; restart to restore defaults."
                )
            if position_error > tolerance or angle_error > angular_tolerance:
                raise ValueError(
                    f"Loop-closing weld '{name}' residual exceeds tolerance at t={data.time:.6f}s: "
                    f"position={position_error * 1000:.6f} mm (limit {tolerance * 1000:.6f}), "
                    f"angle={np.rad2deg(angle_error):.6f} deg "
                    f"(limit {np.rad2deg(angular_tolerance):.6f}); "
                    f"eq_active={data.eq_active[self.weld_ids].tolist()}, "
                    f"disableflags={int(self.model.opt.disableflags)}, "
                    f"dt={self.model.opt.timestep:.6f}, "
                    f"motor_q={self.measured_angles(data).tolist()}, "
                    f"ctrl={data.ctrl[self.actuator_ids].tolist()}"
                )

