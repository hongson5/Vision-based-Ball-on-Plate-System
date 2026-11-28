import numpy as np

"""transform direction to normal vector"""

def direction_to_normal(direction_xy, tilt_angle_rad):
    _direction = np.asarray(direction_xy, dtype=float)

    if _direction.shape != (2,):
        raise ValueError("Shape direction incorrect")
    if not np.all(np.isfinite(_direction)) or not np.isfinite(tilt_angle_rad):
        raise ValueError("Infinite value")
    if not 0 <= tilt_angle_rad < np.pi / 2:
        raise ValueError("Tilt angle incorrect")

    if tilt_angle_rad == 0:
        return np.array([0., 0., 1.])

    length = np.linalg.norm(_direction)
    if length < 1e-12:
        raise ValueError("Tilt angle must be nonzero")

    direction = _direction / length
    return np.array([np.sin(tilt_angle_rad) * direction[0],
                     np.sin(tilt_angle_rad) * direction[1],
                     np.cos(tilt_angle_rad)])

if __name__ == '__main__':
    res = direction_to_normal((1.0, 0.), np.deg2rad(5.0))
    print(res)
