"""Calibrate a level plate from four measured points and a camera image.

Coordinates must use the IK world XY axes and metres. Click the corresponding
points on the full camera frame in the same order as --world-mm.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from .camera_reader import CameraReader


def make_calibration(pixel_points, world_points_m, frame_size, target_world_xy):
    pixels = np.asarray(pixel_points, dtype=np.float64)
    world = np.asarray(world_points_m, dtype=np.float64)
    target = np.asarray(target_world_xy, dtype=np.float64)
    if pixels.shape != (4, 2) or world.shape != (4, 2) or target.shape != (2,):
        raise ValueError('Expected four pixel points, four world points, and a 2D target.')
    if not all(np.isfinite(a).all() for a in (pixels, world, target)):
        raise ValueError('Calibration points and target must be finite.')
    width, height = frame_size
    if width <= 0 or height <= 0 or np.any(pixels < 0) or np.any(pixels[:, 0] >= width) or np.any(pixels[:, 1] >= height):
        raise ValueError('Pixel points must be inside the captured frame.')
    for points, name in ((pixels, 'pixels'), (world, 'world points')):
        hull = cv2.convexHull(points.astype(np.float32))
        if len(hull) != 4 or cv2.contourArea(hull) < (10 if name == 'pixels' else 1e-8):
            raise ValueError(f'{name} must be four distinct, non-collinear outer points.')
    matrix, _ = cv2.findHomography(pixels, world, method=0)
    if matrix is None or not np.isfinite(matrix).all() or abs(np.linalg.det(matrix)) < 1e-15:
        raise ValueError('Cannot compute a nonsingular homography.')
    # Reject crossed orderings and mappings with a pole inside the quadrilateral.
    denominators = np.column_stack((pixels, np.ones(4))) @ matrix[2]
    if np.any(np.abs(denominators) < 1e-10) or not (np.all(denominators > 0) or np.all(denominators < 0)):
        raise ValueError('Point correspondence crosses or projects through infinity; check click order.')
    projected = cv2.perspectiveTransform(pixels.reshape(1, -1, 2), matrix).reshape(-1, 2)
    if not np.allclose(projected, world, atol=1e-6, rtol=1e-6):
        raise ValueError('Homography does not reproduce the specified points.')
    return {'frame_size': [int(width), int(height)],
            'pixel_to_world': matrix.tolist(), 'target_world_xy': target.tolist(),
            'pixel_points': pixels.tolist(), 'world_points_m': world.tolist()}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--world-mm', nargs=8, type=float, required=True,
                        metavar=('X1', 'Y1', 'X2', 'Y2', 'X3', 'Y3', 'X4', 'Y4'),
                        help='Four measured IK-world XY points in mm, in click order')
    parser.add_argument('--target-mm', nargs=2, type=float, required=True, metavar=('X', 'Y'))
    parser.add_argument('--width', type=int, default=1280)
    parser.add_argument('--height', type=int, default=720)
    parser.add_argument('--fps', type=float, default=60)
    parser.add_argument('--output', type=Path, default=Path('camera_calibration.json'))
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args(argv)
    if args.output.exists() and not args.overwrite:
        parser.error(f'{args.output} exists; use --overwrite to replace it')
    world = np.asarray(args.world_mm, dtype=float).reshape(4, 2) / 1000
    points = []
    window = 'Click 4 measured points in order; Enter saves, R resets, Esc cancels'
    try:
        with CameraReader(width=args.width, height=args.height, fps=args.fps) as camera:
            frame = camera.read().image
        print('Frozen frame size:', frame.shape[1], 'x', frame.shape[0], flush=True)
        print('Click points in this IK-world order (mm):', np.asarray(args.world_mm).reshape(4, 2).tolist(), flush=True)
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)
        def click(event, x, y, flags, userdata):
            if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
                points.append((x, y))
        cv2.setMouseCallback(window, click)
        while True:
            display = frame.copy()
            for index, point in enumerate(points):
                cv2.circle(display, point, 5, (0, 255, 255), -1)
                cv2.putText(display, str(index + 1), (point[0] + 8, point[1] - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            cv2.imshow(window, display)
            key = cv2.waitKey(20) & 0xff
            if key == 27:
                print('Calibration cancelled; no file written.', flush=True)
                return
            if key in (ord('r'), ord('R')):
                points.clear()
            if key in (10, 13, 32) and len(points) == 4:
                result = make_calibration(points, world, (frame.shape[1], frame.shape[0]),
                                          np.asarray(args.target_mm) / 1000)
                with args.output.open('w' if args.overwrite else 'x', encoding='utf-8') as output:
                    json.dump(result, output, indent=2, allow_nan=False)
                    output.write('\n')
                print('Saved:', args.output, flush=True)
                return
    finally:
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
