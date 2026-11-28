"""Contact screening, sampled preflight and live simulation monitoring."""

import mujoco
import numpy as np

from .constants import DYNAMIC_WELD_ANGLE_TOL, DYNAMIC_WELD_POSITION_TOL, PENETRATION_TOL


class CollisionError(ValueError):
    pass


class CollisionMixin:
    def forbidden_contacts(self, data):
        """Return diagnostics for penetrations other than ball/surface or floor."""
        m = self.model
        failures = []
        allowed = {frozenset((self.ball_geom_id, self.surface_id)), frozenset((self.ball_geom_id, self.floor_id))}
        for contact in data.contact[:data.ncon]:
            first, second = int(contact.geom1), int(contact.geom2)
            if contact.dist >= -PENETRATION_TOL or frozenset((first, second)) in allowed:
                continue
            if int(m.geom_bodyid[first]) not in self.robot_bodies and int(m.geom_bodyid[second]) not in self.robot_bodies:
                continue
            names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, geom) or f"geom_{geom}" for geom in (first, second)]
            failures.append(f"{names[0]} / {names[1]}: {-contact.dist * 1000:.3f} mm penetration")
        return list(dict.fromkeys(failures))


    def feasibility(self, result, live_data):
        try:
            candidate = self.reconstruct(result, live_data)
            contacts = self.forbidden_contacts(candidate)
            return "; ".join(contacts) if contacts else True
        except ValueError as error:
            return str(error)


    def preflight(self, live_data, normal, height=None, samples=20):
        """Screen sampled plate-pose waypoints; not swept-volume collision proof."""
        if samples < 2:
            raise ValueError("Preflight needs at least two samples.")
        target = self.ik.solve(normal, height, feasibility=lambda result: self.feasibility(result, live_data))
        start_normal = self.ik.neutral_rotation[:, 2]
        start_height = self.ik.neutral_position[2]
        previous = self.ik.neutral_angles.copy()
        waypoints = []
        for fraction in np.linspace(0, 1, samples):
            n = (1 - fraction) * start_normal + fraction * target.rotation[:, 2]
            h = (1 - fraction) * start_height + fraction * target.position[2]
            waypoint = self.ik.solve(n, h, previous, feasibility=lambda result: self.feasibility(result, live_data))
            waypoints.append(waypoint)
            previous = waypoint.angles
        return waypoints


    def monitor(self, data):
        for flag in (mujoco.mjtDisableBit.mjDSBL_CONTACT, mujoco.mjtDisableBit.mjDSBL_EQUALITY,
                     mujoco.mjtDisableBit.mjDSBL_CONSTRAINT):
            if self.model.opt.disableflags & int(flag):
                raise CollisionError(f"Required physics disabled: {flag.name} at t={data.time:.6f}s.")
        if not np.all(np.isfinite(data.qpos)) or not np.all(np.isfinite(data.qvel)):
            raise CollisionError("Simulation contains nonfinite state.")
        for warning in (mujoco.mjtWarning.mjWARN_BADQPOS, mujoco.mjtWarning.mjWARN_BADQVEL,
                        mujoco.mjtWarning.mjWARN_BADQACC, mujoco.mjtWarning.mjWARN_BADCTRL):
            if data.warning[int(warning)].number:
                raise CollisionError(f"MuJoCo reported unstable state: {warning.name}.")
        contacts = self.forbidden_contacts(data)
        if contacts:
            raise CollisionError("; ".join(contacts))
        # Fast changing motor commands produce small transient residuals in
        # the soft weld solver. Keep a separate dynamic budget from CAD closure.
        self.check_welds(
            data,
            tolerance=DYNAMIC_WELD_POSITION_TOL,
            angular_tolerance=DYNAMIC_WELD_ANGLE_TOL,
        )

