"""Choose and save the camera ROI in an existing calibration file."""
import argparse
import json
from pathlib import Path

import cv2

from .camera_reader import CameraReader


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--calibration', type=Path, required=True)
    args = parser.parse_args(argv)
    data = json.loads(args.calibration.read_text(encoding='utf-8'))
    width, height = data['frame_size']
    with CameraReader(width=width, height=height) as camera:
        for _ in range(8):
            image = camera.read().image
    if (image.shape[1], image.shape[0]) != (width, height):
        raise ValueError('Actual frame resolution does not match calibration.')
    window = 'Select camera region - Enter to save, Esc to cancel'
    print('Drag the full camera region and press Enter or Space; Esc cancels.', flush=True)
    try:
        roi = tuple(int(value) for value in cv2.selectROI(window, image, showCrosshair=True, fromCenter=False))
        if roi[2] == 0 or roi[3] == 0:
            print('Selection cancelled; calibration unchanged.', flush=True)
            return
        target = data.get('target_pixel')
        if target and not (roi[0] <= target[0] < roi[0] + roi[2] and roi[1] <= target[1] < roi[1] + roi[3]):
            print('Warning: the saved target is outside the new region; select the target again.', flush=True)
        data['roi'] = list(roi)
        args.calibration.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        print('Saved ROI:', roi, 'to', args.calibration, flush=True)
    finally:
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
