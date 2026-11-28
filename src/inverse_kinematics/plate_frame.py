import mujoco
import numpy as np


class PlateFrame:
    """A frame rigidly attached to the plate's top surface and edges."""

    def __init__(self, model):
        self.site_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_SITE, "plate_frame"
        )
        if self.site_id == -1:
            raise ValueError("'plate_frame' was not found in the MJCF model.")

    def update(self, model, data):
        # mj_step integrates qpos after computing poses: refresh before reading.
        mujoco.mj_kinematics(model, data)
        origin = data.site_xpos[self.site_id].copy()
        rotation = data.site_xmat[self.site_id].reshape(3, 3).copy()
        return origin, rotation

    def draw_axes(self, scene, origin, rotation, length=0.04):
        """Draw only in viewer.user_scn; caller holds viewer.lock()."""
        if scene.maxgeom < 3:
            raise ValueError("The viewer scene needs space for three axis arrows.")
        scene.ngeom = 0
        colors = ((1, 0, 0, 1), (0, 1, 0, 1), (0, 0, 1, 1))
        for axis, color in zip(rotation.T, colors):
            geom = scene.geoms[scene.ngeom]
            mujoco.mjv_initGeom(
                geom, mujoco.mjtGeom.mjGEOM_ARROW,
                np.zeros(3), np.zeros(3), np.eye(3).ravel(), np.array(color),
            )
            mujoco.mjv_connector(
                geom, mujoco.mjtGeom.mjGEOM_ARROW, 0.0015,
                origin, origin + length * axis,
            )
            scene.ngeom += 1
