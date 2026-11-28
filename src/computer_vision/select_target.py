"""Select the real plate target on an EMEET frame and save it to calibration."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from .camera_reader import CameraReader


def project_target(pixel, matrix):
    matrix = np.asarray(matrix, dtype=float)
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all() or abs(np.linalg.det(matrix)) < 1e-15:
        raise ValueError('Invalid calibration homography.')
    point = matrix @ np.array([pixel[0], pixel[1], 1.0])
    if abs(point[2]) < 1e-12:
        raise ValueError('Target projects to infinity.')
    return (point[:2] / point[2]).tolist()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--calibration', type=Path, required=True)
    parser.add_argument('--fps', type=float, default=60)
    args = parser.parse_args(argv)
    data = json.loads(args.calibration.read_text(encoding='utf-8'))
    width, height = data['frame_size']
    roi = data.get('roi')
    with CameraReader(width=width, height=height, fps=args.fps) as camera:
        for _ in range(8):
            image = camera.read().image
    if (image.shape[1], image.shape[0]) != (width, height):
        raise ValueError('Actual camera frame does not match calibration resolution.')
    selected = []
    window = 'Click real plate center, Enter to save, Esc to cancel'
    def click(event, x, y, flags, userdata):
        if event == cv2.EVENT_LBUTTONDOWN:
            selected[:] = [(x, y)]
    try:
        cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(window, click)
        print('Click the real plate target in the full frame; Enter saves, Esc cancels.', flush=True)
        while True:
            display = image.copy()
            if roi is not None:
                x, y, w, h = roi
                cv2.rectangle(display, (x, y), (x + w - 1, y + h - 1), (0, 180, 0), 2)
            if selected:
                cv2.drawMarker(display, selected[0], (0, 0, 255), cv2.MARKER_CROSS, 22, 2)
            cv2.imshow(window, display)
            key = cv2.waitKey(20) & 0xff
            if key == 27 or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                print('Cancelled; calibration not changed.', flush=True)
                return
            if key in (10, 13, 32) and selected:
                px, py = selected[0]
                if roi is not None and not (roi[0] <= px < roi[0] + roi[2] and roi[1] <= py < roi[1] + roi[3]):
                    print('Selected point is outside ROI; select again.', flush=True)
                    continue
                xy = project_target((px, py), data['pixel_to_world'])
                data['target_world_xy'] = xy
                data['target_pixel'] = [px, py]
                data['target_source'] = 'user-selected point on actual camera frame'
                args.calibration.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
                print(f'Saved target pixel {(px, py)}; world XY {xy}; file {args.calibration}', flush=True)
                return
    finally:
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
