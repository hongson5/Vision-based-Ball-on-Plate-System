"""Derive legacy policy input units from nominal simulator geometry, not camera JSON."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np


def nominal_world_to_image(config):
    """Reproduce training's level-pose camera Jacobian without rendering/devices.

    Assumes real calibration XY axes agree with the simulated world XY axes.
    This preserves legacy checkpoint units; it is not physical calibration.
    """
    import mujoco
    from src.inverse_kinematics.inv_kinematics import InverseKinematics
    from src.simulation.controller import MuJoCoController
    from .camera import CameraSensor

    robot = Path(__file__).resolve().parents[2] / 'mujoco_components' / 'robot'
    model = mujoco.MjModel.from_xml_path(str(robot / 'scene.xml'))
    data = mujoco.MjData(model)
    ik = InverseKinematics.from_xml(robot / 'robot.xml')
    controller = MuJoCoController(model, ik)
    level = ik.solve((0, 0, 1), config['height'],
                     feasibility=lambda r: controller.feasibility(r, data))
    candidate = controller.reconstruct(level, data)
    mujoco.mj_copyData(data, model, candidate)
    data.ctrl[controller.actuator_ids] = level.angles
    for _ in range(200):
        mujoco.mj_step(model, data)
        mujoco.mj_forward(model, data)
    camera = CameraSensor(SimpleNamespace(config=SimpleNamespace(**config), model=model, data=data))
    camera.reset()
    return np.linalg.inv(camera.pixel_to_world)
