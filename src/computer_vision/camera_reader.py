"""Read BGR frames from a physical camera without opening it on import.

Run from the project root: python -m src.computer_vision.camera_reader
The timestamp is host monotonic time just after read(), not camera exposure time.
"""

import argparse
from dataclasses import dataclass
import math
import time

import cv2
import numpy as np

DEFAULT_CAMERA = '/dev/v4l/by-id/usb-EMEET_EMEET_SmartCam_C100_4K_HHW001-video-index0'


@dataclass(frozen=True)
class CameraFrame:
    image: np.ndarray
    timestamp: float


class CameraReader:
    """Explicitly opened camera producing BGR frames and monotonic timestamps."""

    def __init__(self, device=DEFAULT_CAMERA, *, width=1280, height=720, fps=60, fourcc='MJPG', denoise='gaussian', roi=None):
        for name, value in (('width', width), ('height', height)):
            if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value <= 0):
                raise ValueError(f'{name} must be a positive integer')
        if fps is not None and (isinstance(fps, bool) or not math.isfinite(fps) or fps <= 0):
            raise ValueError('fps must be positive and finite')
        if fourcc is not None and (not isinstance(fourcc, str) or len(fourcc) != 4 or not fourcc.isascii()):
            raise ValueError('fourcc must be four ASCII characters or None')
        if denoise not in ('gaussian', 'none'):
            raise ValueError("denoise must be 'gaussian' or 'none'")
        self.device, self.width, self.height, self.fps, self.fourcc = device, width, height, fps, fourcc
        self.denoise = denoise
        self.set_roi(roi)
        self._capture = None

    def set_roi(self, roi):
        """Select (x, y, width, height) in the original camera frame, or None."""
        if roi is not None:
            if (not isinstance(roi, (tuple, list)) or len(roi) != 4
                    or any(isinstance(v, bool) or not isinstance(v, int) for v in roi)
                    or roi[0] < 0 or roi[1] < 0 or roi[2] <= 0 or roi[3] <= 0):
                raise ValueError('ROI must be (x, y, width, height) with nonnegative origin and positive size')
            roi = tuple(roi)
        self.roi = roi

    def open(self):
        if self._capture is not None:
            raise RuntimeError('Camera is already open')
        capture = cv2.VideoCapture(self.device)
        try:
            if not capture.isOpened():
                raise OSError(f'Cannot open camera {self.device!r}')
            if self.fourcc is not None:
                capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*self.fourcc))
            for prop, value in ((cv2.CAP_PROP_FRAME_WIDTH, self.width),
                                (cv2.CAP_PROP_FRAME_HEIGHT, self.height),
                                (cv2.CAP_PROP_FPS, self.fps)):
                if value is not None:
                    capture.set(prop, value)  # Device may negotiate a different value.
            self._capture = capture
        except Exception:
            capture.release()
            raise
        return self

    def read(self):
        if self._capture is None:
            raise RuntimeError('Open the camera before reading')
        ok, image = self._capture.read()
        timestamp = time.monotonic()
        if not ok or image is None or image.ndim != 3 or image.shape[2] != 3:
            raise OSError(f'Failed to read a BGR frame from camera {self.device!r}')
        if self.roi is not None:
            x, y, width, height = self.roi
            if x + width > image.shape[1] or y + height > image.shape[0]:
                raise ValueError(f'ROI {self.roi} exceeds actual frame size {image.shape[1]}x{image.shape[0]}')
            image = image[y:y + height, x:x + width].copy()
        if self.denoise == 'gaussian':
            image = cv2.GaussianBlur(image, (3, 3), 0)
        return CameraFrame(image=image, timestamp=timestamp)

    def settings(self):
        """Reported capture properties; actual frame dimensions come from image.shape."""
        if self._capture is None:
            raise RuntimeError('Open the camera before reading settings')
        return {'width': self._capture.get(cv2.CAP_PROP_FRAME_WIDTH),
                'height': self._capture.get(cv2.CAP_PROP_FRAME_HEIGHT),
                'fps': self._capture.get(cv2.CAP_PROP_FPS)}

    def close(self):
        capture, self._capture = self._capture, None
        if capture is not None:
            capture.release()

    def __enter__(self):
        return self.open()

    def __exit__(self, exc_type, exc, traceback):
        self.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default=DEFAULT_CAMERA, help='Camera index or path; defaults to the EMEET camera')
    parser.add_argument('--width', type=int, default=1280)
    parser.add_argument('--height', type=int, default=720)
    parser.add_argument('--fps', type=float, default=60, help='Requested capture FPS (not guaranteed)')
    parser.add_argument('--fourcc', default='MJPG', help='Requested four-character video format')
    parser.add_argument('--denoise', choices=('gaussian', 'none'), default='gaussian',
                        help='Light spatial denoising (default: gaussian); none keeps the original frame')
    roi_group = parser.add_mutually_exclusive_group()
    roi_group.add_argument('--roi', type=int, nargs=4, metavar=('X', 'Y', 'WIDTH', 'HEIGHT'),
                           help='Crop this rectangle from the original frame in pixels')
    roi_group.add_argument('--select-roi', action='store_true',
                           help='Select a rectangle with the mouse on the first frame')
    parser.add_argument('--headless', action='store_true', help='Read frames without opening a preview window')
    parser.add_argument('--frames', type=int, default=None, help='Stop after this many frames; default unlimited')
    args = parser.parse_args(argv)
    if args.frames is not None and args.frames <= 0:
        parser.error('--frames must be positive')
    if args.select_roi and args.headless:
        parser.error('--select-roi requires a graphical display')
    device = int(args.device) if args.device.isdecimal() else args.device
    window = 'Real camera (Esc or Q to quit)'
    try:
        with CameraReader(device, width=args.width, height=args.height, fps=args.fps, fourcc=args.fourcc,
                          denoise=args.denoise, roi=args.roi) as camera:
            settings = camera.settings()
            print(f'Camera {device!r}, reported settings: {settings}', flush=True)
            if settings['fps'] <= 0 or settings['fps'] < args.fps * 0.95:
                print(f'Warning: requested {args.fps:g} FPS; device reports {settings["fps"]:g} FPS.', flush=True)
            if args.select_roi:
                selection_window = 'Select ROI (Enter to confirm, Esc to cancel)'
                print('Drag a rectangle around the plate, then press Enter or Space; Esc cancels.', flush=True)
                selection = tuple(int(v) for v in cv2.selectROI(selection_window, camera.read().image,
                                                                 showCrosshair=True, fromCenter=False))
                cv2.destroyWindow(selection_window)
                if selection[2] == 0 or selection[3] == 0:
                    raise ValueError('ROI selection cancelled')
                camera.set_roi(selection)
                print(f'Selected ROI: {selection}; reuse with --roi ' + ' '.join(map(str, selection)), flush=True)
            count = 0
            first_time = last_time = None
            while args.frames is None or count < args.frames:
                frame = camera.read()
                count += 1
                if count == 1:
                    first_time = frame.timestamp
                    print(f'First frame: {frame.image.shape[1]}x{frame.image.shape[0]} BGR', flush=True)
                last_time = frame.timestamp
                if not args.headless:
                    cv2.imshow(window, frame.image)
                    if cv2.waitKey(1) & 0xFF in (27, ord('q')):
                        break
            measured = ((count - 1) / (last_time - first_time)
                        if count > 1 and last_time > first_time else None)
            print(f'Read {count} frame(s).' + (f' Delivered FPS: {measured:.2f}' if measured else ''), flush=True)
    except (OSError, ValueError, cv2.error) as error:
        parser.exit(1, f'Camera error: {error}\n')
    finally:
        if not args.headless:
            cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
