"""Real-camera PID/MPC/RL preview by default; opt-in motor control."""
import argparse
import json
import math
from pathlib import Path
import time

import cv2
import numpy as np

from src.computer_vision.camera_reader import CameraReader
from src.computer_vision.latest_frame import LatestFrame
from src.computer_vision.ball_tracker import BallTracker
from src.pid.ball_pid import BallPIDController
from src.logging_jsonl import AsyncLog
from src.inverse_kinematics.acceleration_mapping import normal_for_acceleration
from src.inverse_kinematics.inv_kinematics import InverseKinematics


# Never permit a settings file to select hardware or declare physical safety.
CLI_ONLY = frozenset({'config', 'help', 'help_all', 'execute', 'port',
                      'reference_pulses', 'declare_reference',
                      'motor_directions_verified', 'all_motors_connected', 'rl_mapping_verified'})
ESSENTIAL = frozenset({'config', 'help', 'help_all', 'calibration', 'execute', 'port',
                       'declare_reference', 'motor_directions_verified',
                       'all_motors_connected', 'kp', 'ki', 'kd', 'motor_vmax',
                       'motor_accel', 'max_tilt_deg',
                       'controller', 'model', 'rl_log', 'rl_mapping_verified'})


class _HelpAll(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        parser.print_help_all()
        parser.exit()


class RuntimeArgumentParser(argparse.ArgumentParser):
    """Parse typed JSON defaults followed by explicit CLI overrides."""

    def __init__(self, *args, help_all=False, **kwargs):
        self.help_all = help_all
        super().__init__(*args, **kwargs)
        self.register('action', 'help_all', _HelpAll)

    def add_argument(self, *args, **kwargs):
        if kwargs.get('action') == 'help_all':
            kwargs['nargs'] = 0
        action = super().add_argument(*args, **kwargs)
        action.full_help = action.help
        if not self.help_all and action.dest not in ESSENTIAL:
            action.help = argparse.SUPPRESS
        return action

    def print_help_all(self):
        for action in self._actions:
            action.help = action.full_help
        self.print_help()

    def parse_args(self, args=None, namespace=None):
        # Reject unknown CLI flags and missing declarations before settings reads.
        cli = super().parse_args(args, namespace)
        validate_safety(cli)
        config = Path(cli.config)
        try:
            settings = json.loads(config.read_text(encoding='utf-8'))
        except (OSError, ValueError) as exc:
            self.error(f'cannot load --config {config}: {exc}')
        if not isinstance(settings, dict):
            self.error('--config must contain a flat JSON object')
        actions = {a.dest: a for a in self._actions if a.dest not in CLI_ONLY}
        typed = {}
        for key, value in settings.items():
            if key not in actions:
                self.error(f'unknown or CLI-only config key: {key}')
            try:
                typed[key] = _config_value(actions[key], value)
            except (TypeError, ValueError, argparse.ArgumentTypeError) as exc:
                self.error(f'invalid config key {key}: {exc}')
        # Explicit CLI options override JSON without mutating parser defaults.
        defaults = vars(cli).copy()
        defaults.update(typed)
        return super().parse_args(args, argparse.Namespace(**defaults))


def _config_value(action, value):
    """Validate JSON's own types, not permissive string/bool coercions."""
    if isinstance(action, (argparse._StoreTrueAction, argparse._StoreFalseAction)):
        if type(value) is not bool:
            raise ValueError('expected a JSON boolean')
        return value
    if value is None:
        if action.default is None:
            return None
        raise ValueError('null is not allowed for this setting')
    if action.nargs is not None:
        if not isinstance(value, list) or (isinstance(action.nargs, int) and len(value) != action.nargs):
            raise ValueError(f'expected an array of {action.nargs} values')
        return [_config_scalar(action, item) for item in value]
    return _config_scalar(action, value)


def _config_scalar(action, value):
    expected = action.type or str
    if expected is int and type(value) is not int:
        raise ValueError('expected a JSON integer')
    if expected is float and (type(value) not in (int, float) or not math.isfinite(value)):
        raise ValueError('expected a finite JSON number')
    if expected is str and not isinstance(value, str):
        raise ValueError('expected a JSON string')
    result = expected(value)
    if action.choices is not None and result not in action.choices:
        raise ValueError(f'expected one of {action.choices}')
    return result


def parser(*, help_all=False):
    p = RuntimeArgumentParser(
        description=__doc__,
        help_all=help_all,
        epilog='Real motors: startup moves to zero before tracking; Q/Esc/window close and normal trial '
               'completion return to zero before disarming. Faults stop/disarm without a return move.')
    p.add_argument('--config', default='src/pid/pid_real.json', help='Flat JSON runtime defaults (CLI overrides settings)')
    p.add_argument('--help-all', action='help_all', help='Show advanced options as well')
    p.add_argument('--calibration', default='camera_calibration_provisional.json', help='JSON with target_world_xy in metres and static pixel_to_world (default) or plate_tracking')
    p.add_argument('--controller', choices=('pid', 'rl', 'mpc'), default='pid', help='Controller (default: PID; RL defaults to shadow preview)')
    p.add_argument('--monitor', action='store_true', help='Record common PID/RL/MPC response and show live response plot')
    p.add_argument('--monitor-no-display', action='store_true', help='Record response without extra plot window')
    p.add_argument('--monitor-dir', default='motor_logs', help='Response telemetry directory')
    p.add_argument('--monitor-band-mm', type=float, default=10., help='Radial settling band mm')
    p.add_argument('--monitor-speed-mm-s', type=float, default=30., help='Common filtered speed threshold mm/s')
    p.add_argument('--monitor-hold-s', type=float, default=1., help='Continuous stable observation duration to qualify settling')
    p.add_argument('--mpc-dt', type=float, default=.04, help='MPC control interval seconds')
    p.add_argument('--mpc-horizon', type=int, default=20, help='MPC prediction steps')
    p.add_argument('--mpc-command-delay', type=float, default=.025, help='Estimated solve/IK/worker/serial delay seconds, not measured motor lag')
    p.add_argument('--mpc-tau', type=float, default=.15, help='Estimated effective plate response lag seconds')
    p.add_argument('--mpc-tilt-rate', type=float, default=30., help='Equivalent tilt-command slew deg/s; not motor speed')
    p.add_argument('--model', help='Local policy checkpoint; required for --controller rl')
    p.add_argument('--rl-device', default='cpu', help='Advanced: RL inference device (default: cpu)')
    p.add_argument('--rl-mapping-verified', action='store_true', help=argparse.SUPPRESS)  # deprecated no-op; --execute is the opt-in
    p.add_argument('--rl-log', help='Exclusive RL JSONL log (default: motor_logs/rl-shadow-TIMESTAMP.jsonl; rl-execute prefix with --execute)')
    p.add_argument('--track-plate', action='store_true',
                   help='Explicitly opt in to per-frame plate homography using calibration plate_tracking; '
                        'missing markers pause control, never fall back to static calibration. '
                        'Default: STATIC level-plate homography (not tilt compensated).')
    p.add_argument('--roi', nargs=4, type=int, metavar=('X', 'Y', 'WIDTH', 'HEIGHT'))
    p.add_argument('--select-roi', action='store_true')
    p.add_argument('--width', type=int, default=1280)
    p.add_argument('--height', type=int, default=720)
    p.add_argument('--fps', type=float, default=60)
    p.add_argument('--plate-height', type=float, default=0.070, help='IK target height in metres')
    p.add_argument('--kp', type=float, default=10.1)
    p.add_argument('--ki', type=float, default=1.0)
    p.add_argument('--kd', type=float, default=2.75)
    p.add_argument('--max-tilt-deg', type=float, default=5.0)
    p.add_argument('--tilt-sign', type=int, choices=(-1, 1), default=-1,
                   help='Real-camera mounting polarity (default: -1, verified inward response on this rig); +1 overrides for another mounting; simulation/PID gains unchanged')
    p.add_argument('--ball-color', choices=('yellow', 'red'), default='yellow')
    p.add_argument('--execute', action='store_true',
                   help='Enable real full-plate motor control (requires explicit --port)')
    p.add_argument('--port', help='Explicit serial port; required with --execute')
    p.add_argument('--reference-pulses', nargs=3, type=int, metavar=('X', 'Y', 'Z'),
                   help='Override pulse coordinates only after physical homing/reset establishes them; '
                        'default reuses the stopped board Q pulse counter, never forces zero')
    p.add_argument('--declare-reference', action='store_true', default=True,
                   help='Accept by default the stopped board pulse counter (or supplied reference override) '
                        'as the physical coordinate declaration; does not perform homing')
    p.add_argument('--motor-directions-verified', action='store_true', help=argparse.SUPPRESS)  # legacy no-op
    p.add_argument('--all-motors-connected', action='store_true', default=True,
                   help='Assume all three motors connected (default); no automatic wiring detection')
    p.add_argument('--motor-vmax', type=int, default=450)
    p.add_argument('--motor-accel', type=int, default=1000)
    p.add_argument('--target-max-age', type=float, default=0.15)
    p.add_argument('--motor-ttl-ms', type=int, default=200)
    p.add_argument('--trial-start-radius', type=float, help='Wait until ball is within this distance of target, in metres')
    p.add_argument('--trial-stop-on-loss', action='store_true',
                   help='End the trial on ball loss instead of waiting for fresh detection')
    return p


def validate_safety(args):
    # Fail closed before reading calibration, creating logs, or opening devices.
    if args.execute:
        required = {'--port': bool(args.port and args.port.strip()),
                    '--declare-reference': args.declare_reference,
                    '--all-motors-connected': args.all_motors_connected}
        missing = [name for name, supplied in required.items() if not supplied]
        if missing:
            raise SystemExit('--execute requires ' + ', '.join(missing))


def validate_args(args):
    """Reject invalid limits before calibration, logs or device creation."""
    validate_safety(args)
    if args.monitor:
        from src.monitoring.metrics import ResponseMetrics
        ResponseMetrics(position_band_m=args.monitor_band_mm/1000,
                        speed_band_m_s=args.monitor_speed_mm_s/1000, hold_s=args.monitor_hold_s)
    if args.controller == 'rl' and not (args.model and args.model.strip()):
        raise ValueError('--controller rl requires --model.')
    if args.controller == 'mpc':
        from src.mpc.config import MPCConfig
        MPCConfig(control_dt=args.mpc_dt, horizon_steps=args.mpc_horizon,
                  actuator_tau_s=args.mpc_tau, max_tilt_deg=args.max_tilt_deg,
                  max_tilt_rate_deg_s=args.mpc_tilt_rate)
        if not math.isfinite(args.mpc_command_delay) or not 0 <= args.mpc_command_delay <= .1:
            raise ValueError('MPC command delay must be finite in 0..0.1 seconds')
        if args.motor_ttl_ms / 1000 <= args.mpc_dt:
            raise ValueError('Motor TTL must exceed MPC control interval')
        if args.mpc_dt * 2 > args.target_max_age:
            raise ValueError('MPC interval must leave camera age margin (2*dt <= target-max-age)')
        if args.track_plate:
            raise ValueError('MPC currently requires static IK-world XY calibration; moving plate coordinates unsupported')
    if not math.isfinite(args.plate_height) or args.plate_height <= 0:
        raise ValueError('--plate-height must be positive and finite.')
    if not math.isfinite(args.target_max_age) or not 0 < args.target_max_age <= .2:
        raise ValueError('--target-max-age must be positive and at most 0.2 seconds.')
    if not 1 <= args.motor_vmax <= 889 or not 1 <= args.motor_accel <= 5000:
        raise ValueError('Motor vmax must be 1..889 and acceleration 1..5000.')
    if not 50 <= args.motor_ttl_ms <= 250:
        raise ValueError('--motor-ttl-ms must be 50..250.')
    if args.reference_pulses is not None and any(not -266 <= p <= 533 for p in args.reference_pulses):
        raise ValueError('--reference-pulses must each be -266..533.')
    if args.trial_start_radius is not None and (not math.isfinite(args.trial_start_radius) or args.trial_start_radius <= 0):
        raise ValueError('--trial-start-radius must be positive and finite.')
    if args.roi and args.select_roi:
        raise ValueError('Use --roi or --select-roi, not both.')


def pixel_to_world(pixel, homography):
    """Map an original-frame pixel to level-plate world XY metres."""
    matrix = np.asarray(homography, dtype=float)
    point = np.asarray(pixel, dtype=float)
    if matrix.shape != (3, 3) or point.shape != (2,) or not np.isfinite(matrix).all() or not np.isfinite(point).all():
        raise ValueError('Expected finite 3x3 homography and 2D pixel.')
    if abs(np.linalg.det(matrix)) < 1e-15:
        raise ValueError('Camera homography is singular.')
    result = matrix @ np.array([point[0], point[1], 1.0])
    if abs(result[2]) < 1e-12:
        raise ValueError('Pixel projects to infinity.')
    return result[:2] / result[2]


def world_to_pixel(world_xy, homography):
    """Map the calibrated target back to original-frame pixel coordinates."""
    matrix = np.asarray(homography, dtype=float)
    point = np.asarray(world_xy, dtype=float)
    if matrix.shape != (3, 3) or point.shape != (2,) or not np.isfinite(matrix).all() or not np.isfinite(point).all():
        raise ValueError('Expected finite 3x3 homography and 2D target.')
    if abs(np.linalg.det(matrix)) < 1e-15:
        raise ValueError('Camera homography is singular.')
    projected = np.linalg.solve(matrix, np.array([point[0], point[1], 1.0]))
    if abs(projected[2]) < 1e-12:
        raise ValueError('Target projects to infinity.')
    return projected[:2] / projected[2]


def padded_camera_roi(roi, frame_size, margin=48):
    """Keep a context border around the selected plate, preserving pixel offsets.

    This is a detection crop, not proof that the detected ball is on the plate.
    """
    if roi is None:
        return None
    x, y, width, height = map(int, roi)
    fw, fh = map(int, frame_size)
    if x < 0 or y < 0 or width <= 0 or height <= 0 or x + width > fw or y + height > fh:
        raise ValueError('ROI must lie within the calibrated frame.')
    left, top = max(0, x - margin), max(0, y - margin)
    right, bottom = min(fw, x + width + margin), min(fh, y + height + margin)
    return (left, top, right - left, bottom - top)


def main(argv=None):
    args = parser().parse_args(argv)
    validate_args(args)
    with open(args.calibration, encoding='utf-8') as source:
        calibration = json.load(source)
    target = np.asarray(calibration['target_world_xy'], dtype=float)
    if target.shape != (2,) or not np.isfinite(target).all():
        raise ValueError('target_world_xy must contain two finite values in metres.')
    plate_tracker = None
    if args.track_plate:
        if 'plate_tracking' not in calibration:
            raise ValueError('--track-plate requires calibration plate_tracking configuration.')
        # Validate tracking configuration/dependencies before opening any devices.
        from src.computer_vision.plate_tracking import PlateTracker
        plate_tracker = PlateTracker(calibration['plate_tracking'])
        matrix = target_pixel = None
        print('DYNAMIC plate tracking: fresh per-frame homography required; marker loss waits without static fallback.', flush=True)
    else:
        matrix = np.asarray(calibration['pixel_to_world'], dtype=float)
        pixel_to_world((0, 0), matrix)
        target_pixel = world_to_pixel(target, matrix)
        print('STATIC level-plate homography: default mode; not tilt compensated.', flush=True)
        if args.execute:
            print('WARNING: --execute uses STATIC level-plate calibration; tilted-plate perspective is not compensated. '
                  'Use --track-plate with configured plate markers for dynamic homography.', flush=True)
    if tuple(calibration['frame_size']) != (args.width, args.height):
        raise ValueError('Calibration frame_size does not match requested camera resolution.')
    ik = InverseKinematics.from_xml()
    policy = mpc = None
    if args.controller == 'rl':
        # Lazy import preserves the PID path without any RL framework dependency.
        from src.rl.real_policy import RealVisionPolicy
        policy = RealVisionPolicy(args.model, calibration, args.max_tilt_deg, args.tilt_sign,
                                  device=args.rl_device)
    if args.controller == 'mpc':
        from src.mpc.config import MPCConfig
        from src.mpc.camera_control import CameraMPC
        from src.mpc.estimator import ObservationJump
        mpc = CameraMPC(MPCConfig(control_dt=args.mpc_dt, horizon_steps=args.mpc_horizon,
                                  actuator_tau_s=args.mpc_tau, max_tilt_deg=args.max_tilt_deg,
                                  max_tilt_rate_deg_s=args.mpc_tilt_rate), tilt_sign=args.tilt_sign)
        print('EXPERIMENTAL MPC: lag is estimated, not encoder feedback; solver failure stops session.', flush=True)
    pid = BallPIDController(kp=args.kp, ki=args.ki, kd=args.kd, max_tilt_deg=args.max_tilt_deg) if args.controller == 'pid' else None
    active_controller = policy if policy is not None else mpc if mpc is not None else pid
    previous = ik.neutral_angles.copy()
    observation_commands = np.zeros(3)  # Startup is zero, not the IK branch's neutral angles.
    controller_label = args.controller.upper() + (' shadow' if not args.execute and args.controller != 'pid' else '')
    print('REAL MOTORS: declared board counter (unless reference overridden); startup moves to zero; '
          'Q/Esc/window close and normal trial completion return to zero; faults stop without returning; '
          'ball loss pauses in WAITING until fresh detection.'
          if args.execute else
          f'PREVIEW ONLY: camera and {controller_label}/IK active; no serial connection or motor motion.', flush=True)
    ball_seen = False
    return_previewed = False
    lost_since = None
    ball_tracker = BallTracker(color=args.ball_color, profile=calibration.get('ball_profile'))
    roi = args.roi if args.roi is not None else (None if args.select_roi else calibration.get('roi'))
    # The saved ROI outlines the plate; include ball-radius context outside it.
    roi = padded_camera_roi(roi, calibration['frame_size'])
    motor = stream = rl_log = monitor = None
    control_active = False
    graceful = False
    trial_start = None
    try:
        if policy is not None:
            mode = 'execute' if args.execute else 'shadow'
            log_path = Path(args.rl_log) if args.rl_log else Path('motor_logs') / f'rl-{mode}-{time.time_ns()}.jsonl'
            header = json.dumps({'event': 'metadata', 'policy': policy.metadata,
                                 'shadow': not args.execute, 'arguments': vars(args),
                                 'calibration_snapshot': calibration, 'effective_detection_roi': roi,
                                  'commands_evidence': 'action angles are proposals before submission; ACK log proves acceptance, not physical position'},
                                allow_nan=False)
            log_path.parent.mkdir(parents=True, exist_ok=True)
            rl_log = AsyncLog(log_path)
            rl_log.write(header + '\n')
            rl_log.flush()
            print('RL policy log:', log_path, flush=True)
        with CameraReader(width=args.width, height=args.height, fps=args.fps, roi=roi) as camera:
            if args.select_roi:
                first = camera.read().image
                selected = tuple(int(x) for x in cv2.selectROI('Select plate', first, fromCenter=False))
                cv2.destroyWindow('Select plate')
                if selected[2] == 0 or selected[3] == 0:
                    raise ValueError('ROI selection cancelled.')
                camera.set_roi(padded_camera_roi(selected, calibration['frame_size']))
                print('Plate ROI:', selected, 'Detection ROI:', camera.roi, flush=True)
            settings = camera.settings()
            if (int(settings['width']), int(settings['height'])) != tuple(calibration['frame_size']):
                raise ValueError('Camera reported resolution does not match calibration.')
            if args.monitor:
                from src.monitoring import ResponseMonitor
                monitor = ResponseMonitor(args.controller, args.execute, vars(args), calibration,
                    directory=args.monitor_dir, display=not args.monitor_no_display,
                    position_band_m=args.monitor_band_mm/1000,
                    speed_band_m_s=args.monitor_speed_mm_s/1000, hold_s=args.monitor_hold_s)
                monitor.event('camera_configuration', effective_roi=camera.roi, camera_settings=settings)
                if policy is not None:
                    monitor.event('controller_configuration', policy=policy.metadata)
                elif mpc is not None:
                    from dataclasses import asdict
                    monitor.event('controller_configuration', mpc=asdict(mpc.config))
                print('Response telemetry:', monitor.path, flush=True)
            stream = LatestFrame(camera)
            after = time.monotonic()
            fps_start, fps_count, display_fps = time.monotonic(), 0, 0.0
            try:
                stream.start()
                if args.execute:
                    from src.command_to_motor.camera_session import CameraMotorSession
                    motor = CameraMotorSession(args.port, args.reference_pulses,
                                               vmax=args.motor_vmax, accel=args.motor_accel,
                                               ttl_ms=args.motor_ttl_ms, max_age=args.target_max_age,
                                               controller_name=args.controller)
                    motor.start()
                    if monitor is not None:
                        monitor.event('motor_log', path=str(motor.command_log_path))
                while True:
                    if motor is not None:
                        motor.check()
                    frame = stream.read_after(after)
                    frame_processing_started = time.perf_counter()
                    stage_ms = {}
                    if motor is not None:
                        motor.check()
                    if motor is not None or policy is not None or mpc is not None:
                        age = time.monotonic() - frame.timestamp
                        if not math.isfinite(age) or not 0 <= age <= args.target_max_age:
                            active_controller.reset()
                            if motor is not None:
                                motor.hold()
                            raise RuntimeError('Camera frame is stale or has an invalid monotonic timestamp.')
                    after = frame.timestamp
                    image = frame.image
                    if camera.roi:
                        x, y, _, _ = camera.roi
                        # Crop size is not the capture size; settings are negotiated separately.
                    else:
                        x = y = 0
                        if (image.shape[1], image.shape[0]) != tuple(calibration['frame_size']):
                            raise ValueError('Actual frame size does not match camera calibration.')
                    settings = camera.settings()
                    if (int(settings['width']), int(settings['height'])) != tuple(calibration['frame_size']):
                        raise ValueError('Camera reported resolution does not match calibration.')
                    # Detect plate geometry on the untouched frame, before ball overlays.
                    # A missing estimate deliberately replaces (never retains) the old H.
                    if plate_tracker is not None:
                        matrix = plate_tracker.update(image, pixel_offset=(x, y))
                    plate_lost = plate_tracker is not None and matrix is None
                    target_pixel = None if matrix is None else world_to_pixel(target, matrix)
                    detect_started = time.perf_counter()
                    measurement = ball_tracker.update(image, frame.timestamp, view=True)
                    stage_ms['detect_ms'] = (time.perf_counter()-detect_started)*1000
                    if plate_lost:
                        measurement = None
                    loss_event = 'plate_tracking_lost' if plate_lost else 'ball_lost'
                    raw_measurement = measurement
                    raw_position = (None if raw_measurement is None else
                                    pixel_to_world((measurement[0][0]+x, measurement[0][1]+y), matrix))
                    waiting_start = False
                    result = None
                    mpc_lines = []
                    if measurement is not None and trial_start is None and args.trial_start_radius is not None:
                        point = measurement[0]
                        current_xy = pixel_to_world((point[0] + x, point[1] + y), matrix)
                        if np.linalg.norm(current_xy - target) > args.trial_start_radius:
                            measurement = None
                            waiting_start = True
                    monitor_started = time.perf_counter()
                    if monitor is not None:
                        monitor.record(frame.timestamp, None if raw_position is None else (raw_position-target).tolist(),
                            eligible=measurement is not None, detected=raw_measurement is not None,
                            position_xy_m=None if raw_position is None else raw_position.tolist(),
                            pixel_xy=None if raw_measurement is None else [raw_measurement[0][0]+x, raw_measurement[0][1]+y],
                            reason='waiting_start' if waiting_start else loss_event if measurement is None else 'observed',
                            frame_age_s=time.monotonic()-frame.timestamp,
                            tracker_state=str(ball_tracker.state))
                    stage_ms['monitor_record_ms'] = (time.perf_counter()-monitor_started)*1000
                    if measurement is None:
                        active_controller.reset()
                        if motor is not None and control_active:
                            motor.pause()
                            control_active = False
                            print(('Plate tracking lost' if plate_lost else 'Ball lost') +
                                  ': motors paused; waiting for fresh detection; no automatic return.', flush=True)
                            if args.trial_stop_on_loss:
                                graceful = True
                                break
                        lost_since = frame.timestamp if lost_since is None else lost_since
                        status = ('Plate tracking lost: WAITING for fresh homography' if plate_lost else
                                  'Place ball near target to start trial' if waiting_start else 'Ball not found: waiting')
                        if pid is not None and motor is None and ball_seen and not return_previewed and frame.timestamp - lost_since >= 0.5:
                            print(('Plate tracking lost' if plate_lost else 'Ball lost') +
                                  '; preview target reset to zero (no motor motion).', flush=True)
                            previous = ik.neutral_angles.copy()
                            if args.trial_stop_on_loss:
                                graceful = True
                                break
                            return_previewed = True
                    else:
                        if trial_start is None:
                            trial_start = frame.timestamp
                        lost_since = None
                        ball_seen = True
                        return_previewed = False
                        center, _ = measurement
                        position = pixel_to_world((center[0] + x, center[1] + y), matrix)
                        feedback = None
                        decision_started = time.perf_counter()
                        mpc_rejected = False
                        if mpc is not None:
                            try:
                                mpc_decision_time = time.monotonic()
                                normal = mpc.step(position - target, frame.timestamp,
                                                  decision_timestamp=mpc_decision_time,
                                                  actuation_delay_s=args.mpc_command_delay)
                            except ObservationJump as error:
                                # Never send the rejected observation to IK. H is
                                # ordered before any later reacquisition target.
                                if motor is not None:
                                    motor.pause()
                                control_active = False
                                ball_tracker.reset()
                                print(f'MPC WAITING: {error}', flush=True)
                                if monitor is not None:
                                    monitor.event('observation_rejected', timestamp=frame.timestamp, frame_id=monitor.frame_id, error=str(error))
                                mpc.reject_observation()
                                normal = None
                                mpc_rejected = True
                        elif pid is not None:
                            feedback = pid.update(position - target, frame.timestamp)
                            normal = normal_for_acceleration(args.tilt_sign * feedback.acceleration_xy, pid.max_tilt_rad)
                        else:
                            accepted = motor.last_angles if motor is not None else None
                            commands = (np.radians(accepted) if accepted is not None else np.zeros(3)
                                        if motor is not None else observation_commands)
                            normal = policy.step(position - target, frame.timestamp, commands)
                            if normal is not None:
                                normal = np.asarray(normal, dtype=float)
                                if (normal.shape != (3,) or not np.isfinite(normal).all() or normal[2] <= 0
                                        or math.atan2(np.linalg.norm(normal[:2]), normal[2]) > math.radians(args.max_tilt_deg) + 1e-9):
                                    raise ValueError('RL normal must be finite, upward and within the tilt limit.')
                        decision_elapsed = time.perf_counter()-decision_started
                        stage_ms['controller_ms'] = decision_elapsed*1000
                        if normal is not None:
                            normal = np.asarray(normal, dtype=float)
                            if (normal.shape != (3,) or not np.isfinite(normal).all() or normal[2] <= 0
                                    or abs(np.linalg.norm(normal) - 1.) > 1e-6
                                    or math.atan2(np.linalg.norm(normal[:2]), normal[2]) > math.radians(args.max_tilt_deg) + 1e-9):
                                raise ValueError('Controller normal must be finite, unit, upward and within tilt limit')
                            if mpc is not None and time.monotonic() - frame.timestamp > args.target_max_age:
                                raise RuntimeError('MPC result became stale before motor submission')
                            ik_started=time.perf_counter()
                            result = ik.solve(normal, args.plate_height, previous_angles=previous)
                            stage_ms['ik_ms']=(time.perf_counter()-ik_started)*1000
                            if (mpc is not None and args.mpc_command_delay > 0
                                    and time.monotonic() >= mpc_decision_time + args.mpc_command_delay):
                                raise RuntimeError('MPC missed estimated application time before submission')
                            angles = np.asarray(result.angles, dtype=float)
                            if angles.shape != (3,) or not np.isfinite(angles).all():
                                raise ValueError('IK target must contain three finite angles.')
                            previous = angles.copy()
                            if rl_log is not None:
                                rl_log.write(json.dumps({'event': 'action', 'timestamp': frame.timestamp,
                                                        'angles_rad': angles.tolist(), 'shadow': not args.execute,
                                                        'diagnostics': policy.last_diagnostics}, allow_nan=False) + '\n')
                                rl_log.flush()
                            if motor is not None:
                                motor.submit(np.degrees(angles), frame.timestamp)
                                control_active = True
                                motor.check()
                            elif policy is not None:
                                observation_commands = angles.copy()
                        if monitor is not None:
                            monitor.event('decision', timestamp=frame.timestamp, frame_id=monitor.frame_id,
                                compute_s=decision_elapsed, new_command=normal is not None,
                                status='observation_rejected' if mpc_rejected else 'submitted_to_worker' if normal is not None and motor is not None else 'shadow_proposal' if normal is not None else 'interval_hold',
                                normal=None if normal is None else np.asarray(normal).tolist(),
                                angles_rad=None if result is None else np.asarray(result.angles).tolist(),
                                mpc_feedback=(None if mpc is None or normal is None else {
                                    'velocity_estimate_m_s':mpc.last_feedback.velocity_xy,
                                    'acceleration_request_m_s2':mpc.last_feedback.acceleration_xy,
                                    'update_s':mpc.last_feedback.solve_time_s,
                                    'iterations':mpc.last_feedback.iterations,
                                    'grid_dt_s':mpc.last_feedback.grid_dt_s,
                                    'prediction_lead_s':mpc.last_feedback.prediction_lead_s}),
                                rl_diagnostics=None if policy is None else policy.last_diagnostics)
                        line = ('last accepted motor target (not measured position)' if motor is not None else
                                'hypothetical IK target only; no motor command')
                        status = f'{controller_label}: ball ({position[0]:.3f}, {position[1]:.3f}) m'
                        if mpc is not None:
                            if mpc_rejected:
                                mpc_lines = ['MPC observation rejected: motor paused; waiting for confirmed ball']
                            else:
                                mpc_lines = mpc.diagnostic_lines(position - target, frame.timestamp)
                        if normal is None:
                            status += ('; WAITING for confirmed ball after observation rejection'
                                       if mpc_rejected else '; waiting for controller interval')
                    fps_count += 1
                    now = time.monotonic()
                    if now - fps_start >= 1:
                        display_fps = fps_count / (now - fps_start)
                        details = (f'; IK deg {np.degrees(result.angles).round(2)}; {line}'
                                   if result is not None else '')
                        print(f'Vision FPS: {display_fps:.1f}; {status}{details}', flush=True)
                        for diagnostic in mpc_lines:
                            print('  ' + diagnostic, flush=True)
                        if monitor is not None:
                            for diagnostic in monitor.lines():
                                print('  '+diagnostic, flush=True)
                        fps_start, fps_count = now, 0
                    plot_started=time.perf_counter()
                    if monitor is not None:
                        monitor.show(frame.timestamp)
                    stage_ms['response_plot_ms']=(time.perf_counter()-plot_started)*1000
                    if target_pixel is not None:
                        marker = (int(round(target_pixel[0] - x)), int(round(target_pixel[1] - y)))
                        if 0 <= marker[0] < image.shape[1] and 0 <= marker[1] < image.shape[0]:
                            cv2.drawMarker(image, marker, (255, 0, 0), cv2.MARKER_CROSS, 24, 2)
                            cv2.circle(image, marker, 12, (255, 0, 0), 2)
                            cv2.putText(image, 'Target', (marker[0] + 15, max(18, marker[1] - 10)),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
                    cv2.putText(image, status, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                    cv2.putText(image, f'Vision FPS: {display_fps:.1f}', (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                    window = (f'Real-camera {controller_label} motor control (Q to stop)' if args.execute else
                              f'Real-camera {controller_label} preview (Q to quit)')
                    ui_started=time.perf_counter()
                    cv2.imshow(window, image)
                    key = cv2.waitKey(1) & 0xff
                    stage_ms['camera_ui_ms']=(time.perf_counter()-ui_started)*1000
                    stage_ms['processing_ms']=(time.perf_counter()-frame_processing_started)*1000
                    if monitor is not None:
                        monitor.event('performance',timestamp=frame.timestamp,frame_id=monitor.frame_id,**stage_ms)
                    if fps_count == 0:
                        capture=stream.capture_stats()
                        capture_fps=capture.get('capture_fps_average')
                        if isinstance(capture_fps,(float,int)):
                            print(f'Capture FPS(avg): {capture_fps:.1f}; processed FPS: {display_fps:.1f}; stage ms: {stage_ms}',flush=True)
                    if (key in (27, ord('q')) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1
                            or (monitor is not None and monitor.window_closed())):
                        graceful = True
                        break
            finally:
                # Return only on an explicit normal exit; faults use stop/disarm.
                # Finish motor shutdown before waiting on camera shutdown, and
                # still run every later cleanup if motor shutdown reports a fault.
                try:
                    if motor is not None:
                        if graceful:
                            print('Normal exit: returning to zero before disarming motors.', flush=True)
                            motor.close(return_to_zero=True)
                        else:
                            motor.close()
                finally:
                    stream.close()
    except BaseException as exc:
        if monitor is not None:
            try:monitor.finish('fault', str(exc))
            except Exception:pass
        if rl_log is not None:
            try:
                rl_log.write(json.dumps({'event': 'fault', 'timestamp': time.monotonic(),
                                         'shadow': not args.execute, 'error': str(exc),
                                         'diagnostics': policy.last_diagnostics}, default=str) + '\n')
                rl_log.flush()
            except Exception:
                pass  # A failed log sink must not replace the control fault.
        raise
    finally:
        try:
            if monitor is not None:
                import sys
                primary_error = sys.exc_info()[1]
                try:
                    if not monitor.finished:
                        monitor.finish('normal' if graceful else 'incomplete')
                    monitor.close()
                except Exception as monitor_error:
                    if primary_error is None:raise
                    if hasattr(primary_error, 'add_note'):primary_error.add_note(f'Monitor close failed: {monitor_error}')
        finally:
            try:
                if rl_log is not None:
                    import sys
                    primary_error = sys.exc_info()[1]
                    try:
                        rl_log.close()
                    except Exception as log_error:
                        if primary_error is None:
                            raise
                        if hasattr(primary_error, 'add_note'):
                            primary_error.add_note(f'Log close also failed: {log_error}')
            finally:
                cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
