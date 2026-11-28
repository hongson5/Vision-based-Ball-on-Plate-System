"""Image-to-plate projection for the calibrated MuJoCo camera."""

import math

import numpy as np


def _camera_ray(pixel_xy, image_shape, camera_rotation, vertical_fov_deg):
    pixel = np.asarray(pixel_xy, dtype=float)
    camera_rotation = np.asarray(camera_rotation, dtype=float).reshape(3, 3)
    if pixel.shape != (2,) or not np.all(np.isfinite(pixel)):
        raise ValueError("pixel_xy must contain two finite coordinates.")
    if len(image_shape) < 2:
        raise ValueError("image_shape must include height and width.")
    height, width = int(image_shape[0]), int(image_shape[1])
    if height <= 0 or width <= 0:
        raise ValueError("Image dimensions must be positive.")
    if not math.isfinite(vertical_fov_deg) or not 0 < vertical_fov_deg < 180:
        raise ValueError("Vertical field of view is invalid.")

    focal = height / (2 * math.tan(math.radians(vertical_fov_deg) / 2))
    center_x, center_y = (width - 1) / 2, (height - 1) / 2
    ray_camera = np.array(((pixel[0] - center_x) / focal,
                           (center_y - pixel[1]) / focal,
                           -1.0))
    return focal, ray_camera, camera_rotation @ ray_camera


def ball_pixel_to_plate_xy(pixel_xy, pixel_radius, image_shape, camera_position,
                           camera_rotation, vertical_fov_deg, plate_origin,
                           plate_rotation, ball_radius=0.01):
    """Estimate ball center from its apparent size, then return plate-frame XY.

    The sphere radius supplies the camera depth estimate, so this remains
    correct while the ball is above the plate instead of assuming contact.
    """
    camera_position = np.asarray(camera_position, dtype=float)
    camera_rotation = np.asarray(camera_rotation, dtype=float).reshape(3, 3)
    plate_origin = np.asarray(plate_origin, dtype=float)
    plate_rotation = np.asarray(plate_rotation, dtype=float).reshape(3, 3)
    if camera_position.shape != (3,) or plate_origin.shape != (3,):
        raise ValueError("Camera and plate positions must be 3D vectors.")
    if not np.all(np.isfinite(camera_position)) or not np.all(np.isfinite(plate_origin)):
        raise ValueError("Camera and plate positions must be finite.")
    if not math.isfinite(pixel_radius) or pixel_radius <= 0:
        raise ValueError("pixel_radius must be positive and finite.")
    if not math.isfinite(ball_radius) or ball_radius <= 0:
        raise ValueError("ball_radius must be positive and finite.")

    focal, ray_camera, _ = _camera_ray(
        pixel_xy, image_shape, camera_rotation, vertical_fov_deg,
    )
    depth = ball_radius * math.sqrt(1 + (focal / pixel_radius) ** 2)
    ball_center_world = camera_position + camera_rotation @ (depth * ray_camera)
    local_position = plate_rotation.T @ (ball_center_world - plate_origin)
    return local_position[:2]


def pixel_to_plate_xy(pixel_xy, image_shape, camera_position, camera_rotation,
                      vertical_fov_deg, plate_origin, plate_rotation,
                      ball_radius=0.01):
    """Intersect a pixel ray with the known ball-center height over the plate."""
    camera_position = np.asarray(camera_position, dtype=float)
    plate_origin = np.asarray(plate_origin, dtype=float)
    plate_rotation = np.asarray(plate_rotation, dtype=float).reshape(3, 3)
    if camera_position.shape != (3,) or plate_origin.shape != (3,):
        raise ValueError("Camera and plate positions must be 3D vectors.")
    if not np.all(np.isfinite(camera_position)) or not np.all(np.isfinite(plate_origin)):
        raise ValueError("Camera and plate positions must be finite.")
    if not math.isfinite(ball_radius) or ball_radius < 0:
        raise ValueError("ball_radius must be nonnegative and finite.")

    _, _, ray_world = _camera_ray(
        pixel_xy, image_shape, camera_rotation, vertical_fov_deg,
    )
    normal = plate_rotation[:, 2]
    ball_plane_origin = plate_origin + ball_radius * normal
    denominator = float(normal @ ray_world)
    if abs(denominator) < 1e-10:
        raise ValueError("Camera ray is parallel to the plate.")
    distance = float(normal @ (ball_plane_origin - camera_position) / denominator)
    if distance <= 0:
        raise ValueError("Plate is behind the camera ray.")
    world_point = camera_position + distance * ray_world
    local_point = plate_rotation.T @ (world_point - ball_plane_origin)
    return local_point[:2]
