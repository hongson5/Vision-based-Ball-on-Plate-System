"""Continuously drain camera frames while a synchronous motor command runs."""
import threading
import time


class LatestFrame:
    def __init__(self, camera):
        self.camera = camera
        self._condition = threading.Condition()
        self._frame = None
        self._error = None
        self._stopped = False
        self._captured = 0
        self._capture_started = None
        self._capture_last = None
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self._thread.start()
        return self

    def _run(self):
        try:
            while True:
                with self._condition:
                    if self._stopped:
                        return
                frame = self.camera.read()
                with self._condition:
                    self._frame = frame
                    self._captured += 1
                    if self._capture_started is None:self._capture_started = frame.timestamp
                    self._capture_last = frame.timestamp
                    self._condition.notify_all()
        except Exception as error:
            with self._condition:
                self._error = error
                self._condition.notify_all()

    def read_after(self, timestamp, timeout=2.0):
        deadline = time.monotonic() + timeout
        with self._condition:
            while self._frame is None or self._frame.timestamp <= timestamp:
                if self._error is not None:
                    raise RuntimeError('Camera capture failed') from self._error
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError('No new camera frame after motion.')
                self._condition.wait(remaining)
            return self._frame

    def capture_stats(self):
        with self._condition:
            duration = (0. if self._capture_started is None else self._capture_last-self._capture_started)
            return {'captured_frames':self._captured,
                    'capture_fps_average':(self._captured-1)/duration if duration>0 else None}

    def close(self):
        with self._condition:
            self._stopped = True
        self._thread.join(timeout=2)
        if self._thread.is_alive():
            raise RuntimeError('Camera capture did not stop cleanly.')
