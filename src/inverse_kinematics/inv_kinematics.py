"""Geometric inverse kinematics for this robot's three R-R-S legs.

Based on George Yuanji Wang, "Deriving 3-RRS Parallel Manipulator Inverse
Kinematics Solution", PDF pp. 2-7. The link-distance construction is retained,
but the independent A_i circle intersections on pp. 3-4 are replaced with a
single rigid plate pose: those intersections do not preserve pairwise anchor
distances under tilt. XML geometry also avoids the PDF's inconsistent leg
numbering, plane signs and L1/L2 labels.

Inputs use world coordinates, metres and a plate normal (NOT Euler angles).
Outputs are MuJoCo joint coordinates in radians, ordered coupler1/2/3.
The exported assembly pose has motor coordinates equal to the XML joint refs;
geometric crank rotations are measured relative to that unchanged CAD pose.
Height is the world Z of the top-surface plate_frame, not height above a motor.

The motor/passive axes in the CAD export are parallel to about 2e-6 radians.
The solver uses the parallel-axis RRS approximation with individual calibrated
axial offsets. It checks geometric closure and joint limits, not collisions,
passive-joint reconstruction, singularities of the full dynamic mechanism or
tracking performance. No MuJoCo dependency or simulation state mutation.
"""

from dataclasses import dataclass
from itertools import product
from pathlib import Path
import math
import xml.etree.ElementTree as ET

import numpy as np


MOTOR_NAMES = ("coupler1", "coupler2", "coupler3")
PASSIVE_NAMES = ("link3", "link2", "link1")
BALL_NAMES = ("rod1", "rod2", "rod3")
MODEL_PATH = Path(__file__).resolve().parents[2] / "mujoco_components/robot/robot.xml"
POSITION_TOL = 1e-7  # metres; rounded CAD coordinates
PASSIVE_TOL = 1e-6  # metres; near-parallel CAD hinge axes
ANGLE_TOL = 1e-9


class UnreachablePoseError(ValueError):
    """No geometric solution satisfies the motor joint limits."""


class SingularPoseError(ValueError):
    """The requested construction has no unique, well-conditioned solution."""


@dataclass(frozen=True)
class IKResult:
    angles: np.ndarray
    position: np.ndarray
    rotation: np.ndarray
    attachments: np.ndarray
    elbows: np.ndarray
    passive_residuals: np.ndarray
    motor_names: tuple = MOTOR_NAMES


def _vector(value, size, name):
    result = np.asarray(value, dtype=float)
    if result.shape != (size,) or not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must contain {size} finite numbers.")
    return result


def _quaternion_matrix(value):
    quaternion = _vector(value, 4, "quaternion")
    length = np.linalg.norm(quaternion)
    if length < 1e-12:
        raise ValueError("Quaternion cannot be zero.")
    w, x, y, z = quaternion / length
    return np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w)],
        [2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w)],
        [2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y)],
    ])


def _local_pose(element):
    if any(name in element.attrib for name in ("euler", "axisangle", "xyaxes", "zaxis")):
        raise ValueError("The XML geometry loader supports pos/quat poses only.")
    position = _vector(np.fromstring(element.get("pos", "0 0 0"), sep=" "), 3, "pos")
    rotation = _quaternion_matrix(np.fromstring(element.get("quat", "1 0 0 0"), sep=" "))
    return position, rotation


def _trig_roots(a, b, c):
    """All distinct roots of a*cos(q)+b*sin(q)=c, modulo 2*pi."""
    amplitude = math.hypot(a, b)
    if amplitude < 1e-14:
        if abs(c) < 1e-14:
            raise SingularPoseError("Angle is undetermined at this configuration.")
        raise UnreachablePoseError("No circle intersection at this configuration.")
    ratio = c / amplitude
    if abs(ratio) > 1 + 1e-10:
        raise UnreachablePoseError("Target lies outside the linkage workspace.")
    delta = math.acos(float(np.clip(ratio, -1, 1)))
    phase = math.atan2(b, a)
    roots = [math.atan2(math.sin(phase - delta), math.cos(phase - delta))]
    other = math.atan2(math.sin(phase + delta), math.cos(phase + delta))
    if abs(math.atan2(math.sin(other - roots[0]), math.cos(other - roots[0]))) > ANGLE_TOL:
        roots.append(other)
    return roots


class InverseKinematics:
    """Load the current robot geometry once, then solve successive targets.

    Example::

        ik = InverseKinematics.from_xml()
        target = ik.solve(normal=(0.02, -0.01, 1), height=0.070)
        # target.angles: coupler1, coupler2, coupler3; radians
        # Pass previous_angles=target.angles for the next target.

    A tilt at the default height may be unreachable: the CAD assembly pose
    need not be in the middle of the motor motion range. Infeasible requests raise
    UnreachablePoseError; they are never silently clipped to actuator limits.
    """

    @classmethod
    def from_xml(cls, path=None):
        """Read standalone MJCF geometry at its unchanged CAD/reference pose."""
        root = ET.parse(MODEL_PATH if path is None else path).getroot()
        if root.tag != "mujoco" or root.find("include") is not None:
            raise ValueError("Load the standalone robot.xml, not an including scene.")
        compiler = root.find("compiler")
        if compiler is None or compiler.get("angle", "degree") != "radian":
            raise ValueError("The geometry loader requires compiler angle='radian'.")
        if root.find("keyframe") is not None:
            raise ValueError("Keyframe calibration is not supported; use the CAD/reference pose.")
        poses, joints = {}, {}

        def visit(body, parent_position, parent_rotation):
            position, rotation = _local_pose(body)
            position = parent_position + parent_rotation @ position
            rotation = parent_rotation @ rotation
            poses[body.get("name")] = (position, rotation)
            for joint in body.findall("joint"):
                kind = joint.get("type", "hinge")
                reference = float(joint.get("ref", "0"))
                if kind not in ("hinge", "ball") or not math.isfinite(reference):
                    raise ValueError("Only hinge/ball joints with finite references are supported.")
                if reference != 0 and (joint.get("name") not in MOTOR_NAMES or kind != "hinge"):
                    raise ValueError("Only motor hinges may have nonzero references; passive references must be zero.")
                joint_pos = _vector(np.fromstring(joint.get("pos", "0 0 0"), sep=" "), 3, "joint pos")
                axis = _vector(np.fromstring(joint.get("axis", "0 0 1"), sep=" "), 3, "joint axis")
                if np.linalg.norm(axis) < 1e-12:
                    raise ValueError("Joint axis cannot be zero.")
                joints[joint.get("name")] = (
                    joint, position + rotation @ joint_pos,
                    rotation @ (axis / np.linalg.norm(axis)), body.get("name"),
                )
            for child in body.findall("body"):
                visit(child, position, rotation)

        world = root.find("worldbody")
        if world is None:
            raise ValueError("Robot has no worldbody.")
        for body in world.findall("body"):
            visit(body, np.zeros(3), np.eye(3))
        site_body = next((body for body in world.iter("body")
                          if body.find("site[@name='plate_frame']") is not None), None)
        if site_body is None:
            raise ValueError("Robot needs a plate_frame site attached to its plate.")
        site_pos, site_rot = _local_pose(site_body.find("site[@name='plate_frame']"))
        body_pos, body_rot = poses[site_body.get("name")]
        neutral_position = body_pos + body_rot @ site_pos
        neutral_rotation = body_rot @ site_rot

        # The closed-loop branches are calibrated from their actual hinge
        # centers. Validate the welds so an inconsistent export fails early.
        for name in ("coupler1_to_link3", "coupler2_to_link2"):
            weld = root.find(f"equality/weld[@name='{name}']")
            if weld is None:
                raise ValueError(f"Missing closing weld '{name}'.")
            relative = _vector(np.fromstring(weld.get("relpose", ""), sep=" "), 7, "weld relpose")
            p1, r1 = poses[weld.get("body1")]
            p2, r2 = poses[weld.get("body2")]
            if (np.linalg.norm(p2 - p1 - r1 @ relative[:3]) > POSITION_TOL or
                    not np.allclose(r1 @ _quaternion_matrix(relative[3:]), r2, atol=1e-6, rtol=0)):
                raise ValueError(f"Closing weld '{name}' is inconsistent with the CAD/reference pose.")

        base, axes, cranks, anchors, lengths, constants, limits = [], [], [], [], [], [], []
        passive_axes, passive_constants, references = [], [], []
        for motor_name, passive_name, ball_name in zip(MOTOR_NAMES, PASSIVE_NAMES, BALL_NAMES):
            try:
                motor, b, axis, _ = joints[motor_name]
                passive, c, passive_axis, _ = joints[passive_name]
                ball, a, _, _ = joints[ball_name]
            except KeyError as error:
                raise ValueError(f"Missing robot joint: {error.args[0]}") from error
            if motor.get("type", "hinge") != "hinge" or passive.get("type", "hinge") != "hinge" or ball.get("type") != "ball":
                raise ValueError("Expected R-R-S joints in each leg.")
            if np.linalg.norm(np.cross(axis, passive_axis)) > 1e-4:
                raise ValueError("Motor and passive axes must be nearly parallel.")
            joint_range = _vector(np.fromstring(motor.get("range", ""), sep=" "), 2, "motor range")
            reference = float(motor.get("ref", "0"))
            if joint_range[0] >= joint_range[1] or not joint_range[0] <= reference <= joint_range[1]:
                raise ValueError("Motor range must be ordered and include the reference/CAD pose.")
            references.append(reference)
            base.append(b)
            axes.append(axis)
            cranks.append(c - b)
            anchors.append(neutral_rotation.T @ (a - neutral_position))
            lengths.append(np.linalg.norm(a - c))
            constants.append(axis @ (a - b))
            limits.append(joint_range)
            passive_axes.append(passive_axis)
            passive_constants.append(passive_axis @ (a - c))

        self = cls()
        self.base_points = np.array(base)
        self.axes = np.array(axes)
        self.crank_vectors = np.array(cranks)
        self.plate_points = np.array(anchors)
        self.upper_lengths = np.array(lengths)
        self.plane_constants = np.array(constants)
        self.joint_limits = np.array(limits)
        self.motor_reference_angles = np.array(references)
        self.neutral_angles = self.motor_reference_angles.copy()
        self.passive_axes = np.array(passive_axes)
        self.passive_constants = np.array(passive_constants)
        self.neutral_position = neutral_position
        self.neutral_rotation = neutral_rotation
        self.motor_names = MOTOR_NAMES
        self._parallel = self.axes * np.sum(self.axes * self.crank_vectors, axis=1)[:, None]
        self._perpendicular = self.crank_vectors - self._parallel
        self._tangent = np.cross(self.axes, self._perpendicular)
        if np.any(np.linalg.norm(self._perpendicular, axis=1) < 1e-10) or np.any(self.upper_lengths < 1e-10):
            raise ValueError("Link lengths and crank radii must be positive.")
        u, singular_values, _ = np.linalg.svd(self.axes[:, :2], full_matrices=True)
        if singular_values[-1] < 1e-8:
            raise SingularPoseError("Motor planes cannot determine the plate X/Y position.")
        self._left_null = u[:, -1]
        return self

    def _pose_candidates(self, normal, height):
        # Minimal tilt maps world +Z to normal; local yaw is determined by the
        # three RRS plane constraints rather than independently commanded.
        x, y, z = normal
        tilt = np.array([
            [1 - x*x/(1+z), -x*y/(1+z), x],
            [-x*y/(1+z), 1 - y*y/(1+z), y],
            [-x, -y, z],
        ])
        a = self.plate_points
        cos_part = np.column_stack((a[:, 0], a[:, 1], np.zeros(3))) @ tilt.T
        sin_part = np.column_stack((-a[:, 1], a[:, 0], np.zeros(3))) @ tilt.T
        fixed_part = a[:, 2, None] * tilt[:, 2]
        rhs = (self.plane_constants + np.sum(self.axes * self.base_points, axis=1)
               - self.axes[:, 2] * height - np.sum(self.axes * fixed_part, axis=1))
        cos_coeff = np.sum(self.axes * cos_part, axis=1)
        sin_coeff = np.sum(self.axes * sin_part, axis=1)
        for yaw in _trig_roots(self._left_null @ cos_coeff, self._left_null @ sin_coeff, self._left_null @ rhs):
            cosine, sine = math.cos(yaw), math.sin(yaw)
            rotation = tilt @ np.array([[cosine, -sine, 0], [sine, cosine, 0], [0, 0, 1]])
            rotated = a @ rotation.T
            xy_rhs = (self.plane_constants + np.sum(self.axes * self.base_points, axis=1)
                      - self.axes[:, 2] * height - np.sum(self.axes * rotated, axis=1))
            xy, _, _, _ = np.linalg.lstsq(self.axes[:, :2], xy_rhs, rcond=None)
            position = np.r_[xy, height]
            attachments = position + rotated
            residual = np.sum(self.axes * (attachments - self.base_points), axis=1) - self.plane_constants
            if np.max(np.abs(residual)) <= POSITION_TOL:
                yield position, rotation, attachments

    def _motor_candidates(self, attachments):
        candidates = []
        for index, target in enumerate(attachments):
            displacement = target - self.base_points[index] - self._parallel[index]
            a = displacement @ self._perpendicular[index]
            b = displacement @ self._tangent[index]
            c = (displacement @ displacement + self._perpendicular[index] @ self._perpendicular[index]
                 - self.upper_lengths[index]**2) / 2
            roots = _trig_roots(a, b, c)
            lower, upper = self.joint_limits[index]
            feasible = []
            for relative_root in roots:
                root = relative_root + self.motor_reference_angles[index]
                first = math.ceil((lower - root - ANGLE_TOL) / (2 * math.pi))
                last = math.floor((upper - root + ANGLE_TOL) / (2 * math.pi))
                for turn in range(first, last + 1):
                    angle = root + turn * 2 * math.pi
                    # Only snap roundoff at the boundary, never an infeasible command.
                    feasible.append(float(np.clip(angle, lower, upper)))
            if not feasible:
                raise UnreachablePoseError(f"Target exceeds joint limits for {MOTOR_NAMES[index]}.")
            candidates.append(feasible)
        return product(*candidates)

    def solve(self, normal, height=None, previous_angles=None, feasibility=None):
        """Return a feasible rigid plate pose and motor qpos; raise on failure.

        normal is any nonzero upward world vector. Height defaults to the
        neutral top-surface Z; previous_angles chooses the nearest motor branch
        in MuJoCo joint coordinates and defaults to neutral_angles (XML refs).
        The plate's X/Y position and yaw are passive outputs, not fixed inputs.
        Optional feasibility(result) returns True or a rejection reason string;
        it filters candidates before branch selection without requiring MuJoCo.
        """
        normal = _vector(normal, 3, "normal")
        normal_scale = np.max(np.abs(normal))
        if normal_scale == 0:
            raise ValueError("normal cannot be zero.")
        normal = normal / normal_scale
        normal /= np.linalg.norm(normal)
        if normal[2] <= 1e-6:
            raise ValueError("normal must point upward and not be horizontal.")
        height = self.neutral_position[2] if height is None else float(height)
        if not math.isfinite(height):
            raise ValueError("height must be finite, in metres.")
        previous = self.neutral_angles if previous_angles is None else _vector(previous_angles, 3, "previous_angles")
        if np.any(previous < self.joint_limits[:, 0] - ANGLE_TOL) or np.any(previous > self.joint_limits[:, 1] + ANGLE_TOL):
            raise ValueError("previous_angles must be within the motor joint limits.")
        best, best_score = None, float("inf")
        failures = []
        for position, rotation, attachments in self._pose_candidates(normal, height):
            try:
                combinations = self._motor_candidates(attachments)
            except (UnreachablePoseError, SingularPoseError) as error:
                failures.append(str(error))
                continue
            for combination in combinations:
                angles = np.array(combination)
                relative_angles = angles - self.motor_reference_angles
                elbows = (self.base_points + self._parallel
                          + np.cos(relative_angles)[:, None] * self._perpendicular
                          + np.sin(relative_angles)[:, None] * self._tangent)
                error = np.abs(np.linalg.norm(attachments - elbows, axis=1) - self.upper_lengths)
                if np.max(error) > POSITION_TOL:
                    continue
                cosine, sine = np.cos(relative_angles)[:, None], np.sin(relative_angles)[:, None]
                passive_axes = (
                    cosine * self.passive_axes
                    + sine * np.cross(self.axes, self.passive_axes)
                    + (1 - cosine) * self.axes
                    * np.sum(self.axes * self.passive_axes, axis=1)[:, None]
                )
                passive_residuals = (
                    np.sum(passive_axes * (attachments - elbows), axis=1)
                    - self.passive_constants
                )
                if np.max(np.abs(passive_residuals)) > PASSIVE_TOL:
                    failures.append("Passive hinge closure exceeds CAD tolerance.")
                    continue
                candidate = IKResult(
                    angles, position.copy(), rotation.copy(), attachments.copy(),
                    elbows, passive_residuals,
                )
                if feasibility is not None:
                    verdict = feasibility(candidate)
                    if verdict is not True:
                        failures.append(str(verdict) if verdict else "Candidate rejected by feasibility check.")
                        continue
                score = np.sum((angles - previous)**2)
                if score < best_score:
                    best_score = score
                    best = candidate
        if best is None:
            detail = "; ".join(dict.fromkeys(failures)) or "No rigid plate closure found."
            raise UnreachablePoseError(detail)
        return best


if __name__ == "__main__":
    solver = InverseKinematics.from_xml()
    result = solver.solve((0, 0, 1))
    print("Motor order:", result.motor_names)
    print("Angles (rad):", result.angles)
    print("Angles (deg):", np.rad2deg(result.angles))
    print("Plate surface center (m):", result.position)
