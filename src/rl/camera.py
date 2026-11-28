"""Image-only observations from the fixed ``plate_cam`` camera.

The default target is the nominal level ``plate_frame`` origin, projected ON
RESET only using camera extrinsics and fovy, then held fixed for the episode.
The parent must reset this sensor after initializing the level plate. Calibration
may instead supply ``config.target_px`` or ``config.camera_target_world``.
Neither calibration nor observations read ball, plate-normal, or joint state;
the reset-only site position is a fixed target calibration, not live feedback.
Pixel x points right and y points down; offsets are divided by half the image
width/height. Velocities are finite differences in these normalized units/sec.
The parent owns capture scheduling; reading an observation never renders.
"""
from collections import deque
import math

import cv2
import mujoco
import numpy as np

from src.computer_vision.tracker import detect_ball_measurement

VISION_ROW_SCHEMA = ('x', 'y', 'vx', 'vy', 'valid', 'age_seconds')
VISION_SCHEMA = 'camera-v1:oldest_first[xy/half_image,fd_velocity_per_second,valid,age_seconds]'
PIXEL_SCHEMA = 'camera-pixels-v1:oldest_first,grayscale,uint8,84x84'
PIXEL_SHAPE = (84, 84)


class CameraSensor:
    """A lazy renderer and independent zero-padded camera histories.

    Before the first detection xy and velocity are zero and valid is false.
    Missing detections hold the last image-derived xy; age is elapsed simulation
    time since that detection (or reset if none). Reacquisition velocity uses the
    elapsed time between valid detections, never an invented ground-truth sample.
    ``frame`` is the latest RGB image, or None after reset/close.
    """
    VISION_SCHEMA = VISION_SCHEMA
    PIXEL_SCHEMA = PIXEL_SCHEMA
    VISION_ROW_SCHEMA = VISION_ROW_SCHEMA

    def __init__(self, env):
        self.env = env
        config = env.config
        self.width = int(getattr(config, 'camera_width', 320))
        self.height = int(getattr(config, 'camera_height', 240))
        self.frame_stack = int(getattr(config, 'frame_stack', 4))
        self.camera_hz = float(getattr(config, 'camera_hz', 30.))
        if min(self.width, self.height, self.frame_stack) <= 0 or not math.isfinite(self.camera_hz) or self.camera_hz <= 0:
            raise ValueError('Camera dimensions, frame stack, and rate must be positive')
        self.renderer = None
        self._rows = deque(maxlen=self.frame_stack)
        self._images = deque(maxlen=self.frame_stack)
        # Construction may precede mj_forward/level initialization. The parent
        # calls reset after preparing the nominal level pose.
        self.target_px = np.array(((self.width - 1) / 2, (self.height - 1) / 2), dtype=float)
        self._clear_history()

    def reset(self):
        """Clear histories and freeze the target calibration; do not capture."""
        self.target_px = np.array(((self.width - 1) / 2, (self.height - 1) / 2), dtype=float)
        self.pixel_to_world=None
        configured = getattr(self.env.config, 'target_px', None)
        world = getattr(self.env.config, 'camera_target_world', None)
        if configured is not None:
            self.target_px = self._point(configured, 2, 'target_px')
        else:
            if world is None:
                sid = mujoco.mj_name2id(self.env.model, mujoco.mjtObj.mjOBJ_SITE, 'plate_frame')
                if sid < 0:
                    raise ValueError("Target site 'plate_frame' was not found")
                world = self.env.data.site_xpos[sid]
            point = self._point(world, 3, 'camera_target_world')
            cid = mujoco.mj_name2id(self.env.model, mujoco.mjtObj.mjOBJ_CAMERA, 'plate_cam')
            if cid < 0:
                raise ValueError("Camera 'plate_cam' was not found")
            rotation = self.env.data.cam_xmat[cid].reshape(3, 3)
            camera_point = rotation.T @ (point - self.env.data.cam_xpos[cid])
            fovy = float(self.env.model.cam_fovy[cid])
            if not 0 < fovy < 180 or camera_point[2] >= 0:
                raise ValueError('Nominal target must project in front of a perspective camera')
            focal = self.height / (2 * math.tan(math.radians(fovy) / 2))
            self.target_px += focal * np.array((camera_point[0], -camera_point[1])) / -camera_point[2]
            # Fixed calibration Jacobian: world-XY metres -> normalized image.
            jac=np.zeros((2,2))
            for axis in range(2):
                shifted=point.copy();shifted[axis]+=.001
                cp=rotation.T@(shifted-self.env.data.cam_xpos[cid])
                delta=focal*np.array((cp[0],-cp[1]))/-cp[2]-focal*np.array((camera_point[0],-camera_point[1]))/-camera_point[2]
                jac[:,axis]=delta/.001/np.array((self.width/2,self.height/2))
            self.pixel_to_world=np.linalg.inv(jac)
        self._clear_history()

    def _clear_history(self):
        self.measured_xy = np.zeros(2, dtype=np.float32)
        self.measured_velocity = np.zeros(2, dtype=np.float32)
        self.valid = False
        self.frame = None
        self._reset_time = float(self.env.data.time)
        self._last_detection_time = None
        self._last_capture_time = None
        self._rows.clear()
        self._images.clear()
        for _ in range(self.frame_stack):
            self._rows.append(np.zeros(len(VISION_ROW_SCHEMA), dtype=np.float32))
            self._images.append(np.zeros(PIXEL_SHAPE, dtype=np.uint8))

    @staticmethod
    def _point(value, size, name):
        point = np.asarray(value, dtype=float)
        if point.shape != (size,) or not np.all(np.isfinite(point)):
            raise ValueError(f'{name} must contain {size} finite coordinates')
        return point.copy()

    @property
    def age(self):
        """Current seconds since the last valid image (or reset)."""
        reference = self._reset_time if self._last_detection_time is None else self._last_detection_time
        return max(0., float(self.env.data.time) - reference)

    def capture(self):
        """Render one RGB frame and append its measured features and grayscale."""
        now = float(self.env.data.time)
        if not math.isfinite(now) or now < self._reset_time or (self._last_capture_time is not None and now < self._last_capture_time):
            raise ValueError('Camera time must be finite and monotonic; reset after resetting simulation')
        if self.renderer is None:
            self.renderer = mujoco.Renderer(self.env.model, height=self.height, width=self.width)
        self.renderer.update_scene(self.env.data, camera='plate_cam')
        frame = np.asarray(self.renderer.render())
        if frame.shape != (self.height, self.width, 3) or frame.dtype != np.uint8:
            raise ValueError('Renderer must return an RGB uint8 camera image')
        self.frame = frame.copy()
        # The existing detector takes BGR; preserve exposed RGB without overlays.
        measurement = detect_ball_measurement(cv2.cvtColor(self.frame, cv2.COLOR_RGB2BGR))
        velocity = np.zeros(2, dtype=np.float32)
        self.valid = False
        if measurement is not None:
            center, radius = measurement
            center = np.asarray(center, dtype=float)
            if (center.shape == (2,) and np.isfinite(center).all() and np.isfinite(radius) and radius > 0
                    and 0 <= center[0] < self.width and 0 <= center[1] < self.height):
                xy = ((center - self.target_px) / np.array((self.width / 2, self.height / 2))).astype(np.float32)
                if self._last_detection_time is not None and now > self._last_detection_time:
                    velocity = (xy - self.measured_xy) / (now - self._last_detection_time)
                self.measured_xy = xy
                self.measured_velocity = velocity
                self._last_detection_time = now
                self.valid = True
        row = np.concatenate((self.measured_xy, velocity, (float(self.valid), self.age))).astype(np.float32)
        self._rows.append(row)
        gray = cv2.cvtColor(self.frame, cv2.COLOR_RGB2GRAY)
        self._images.append(cv2.resize(gray, PIXEL_SHAPE[::-1], interpolation=cv2.INTER_AREA))
        self._last_capture_time = now
        return self.frame

    def vision(self):
        """Return stacked feature rows flattened to float32 (24 by default).

        The latest row's age reflects the current clock even between captures;
        older rows retain their original timestamps/ages. No synthetic frames
        are inserted between captures.
        """
        rows = np.stack(self._rows)
        rows[-1, -1] = self.age
        return rows.reshape(-1).astype(np.float32, copy=False)

    def pixels(self):
        """Return an owned uint8 (frame_stack, 84, 84) grayscale stack."""
        return np.stack(self._images)

    def close(self):
        """Release the renderer; safe to call more than once."""
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None
        self.frame = None
