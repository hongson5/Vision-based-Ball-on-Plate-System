"""IK pose tests and optional camera-feedback ball balancing in MuJoCo."""

import argparse
import json
import os
from pathlib import Path
import time

import mujoco
import numpy as np

from src.inverse_kinematics.inv_kinematics import InverseKinematics
from src.inverse_kinematics.plate_frame import PlateFrame
from src.inverse_kinematics.tilt_mapping import direction_to_normal
from src.simulation.controller import MuJoCoController
from src.pid.ball_pid import BallPIDController
from src.simulation.disturbance import BallDisturbance
from src.simulation.ball_state import initialize_ball_state
from src.inverse_kinematics.acceleration_mapping import normal_for_acceleration
from src.computer_vision.camera_geometry import ball_pixel_to_plate_xy


ROBOT_DIR = Path(__file__).resolve().parent / "mujoco_components" / "robot"


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    target = result.add_mutually_exclusive_group()
    target.add_argument("--normal", type=float, nargs=3, metavar=("NX", "NY", "NZ"),
                        help="Plate normal in world coordinates, not Euler angles")
    target.add_argument("--ball-direction", type=float, nargs=2, metavar=("DX", "DY"),
                        help="XY direction in which the ball should accelerate")
    result.add_argument("--tilt-deg", type=float, default=None,
                        help="Plate tilt magnitude in degrees; requires --ball-direction")
    result.add_argument("--height", type=float, default=None, help="World Z of top-surface center (metres)")
    result.add_argument("--speed", type=float, default=1.0, help="Motor command rate limit (rad/s)")
    result.add_argument("--realtime", type=float, default=1.0,
                        help="Target simulated seconds per wall second (1.0 = real time)")
    result.add_argument("--headless", action="store_true", help="Run without viewer/camera windows")
    result.add_argument("--camera-control", action="store_true",
                        help="Use the rendered camera to balance the ball at plate center")
    result.add_argument("--kp", type=float, default=8.0, help="Ball position gain for camera PID control")
    result.add_argument("--kd", type=float, default=2.8, help="Ball velocity gain for camera PID control")
    result.add_argument("--ki", type=float, default=0.0,
                        help="Ball integral gain for camera PID control (default: 0)")
    result.add_argument("--integral-limit", type=float, default=0.05,
                        help="Maximum accumulated ball position error in metre-seconds")
    result.add_argument("--max-tilt-deg", type=float, default=5.0,
                        help="Maximum plate tilt during camera control")
    result.add_argument("--ball-offset", type=float, nargs=2, default=None,
                        metavar=("DX", "DY"),
                        help="Initial ball offset in plate-frame metres; starts near the plate")
    result.add_argument("--ball-velocity", type=float, nargs=2, default=None,
                        metavar=("VX", "VY"),
                        help="Initial ball velocity in plate-frame metres/second")
    result.add_argument("--kick-force", type=float, default=0.03,
                        help="Manual ball disturbance force in newtons (W/A/S/D)")
    result.add_argument("--kick-duration", type=float, default=0.06,
                        help="Duration of each manual ball disturbance pulse in seconds")
    result.add_argument("--kick-time", type=float, default=None,
                        help="Simulated time at which to apply one scheduled ball kick")
    result.add_argument("--kick-direction", type=float, nargs=2, default=(1.0, 0.0),
                        metavar=("DX", "DY"),
                        help="Plate-frame direction for --kick-time (default +X)")
    result.add_argument('--target-log', help='Exclusive-create JSONL PID target replacement evidence')
    result.add_argument("--duration", type=float, default=None, help="Simulated seconds; headless default 5")
    return result


def sync_checked(viewer, model, data, controller):
    """Diagnose state changes at the native passive-viewer synchronization boundary."""
    with viewer.lock():
        before = (data.time, data.qpos.copy(), data.ctrl.copy(), data.eq_active.copy(),
                  int(model.opt.disableflags), model.opt.timestep)
    viewer.sync()
    with viewer.lock():
        changed = []
        if data.time != before[0]:
            changed.append(f"time {before[0]:.6f}->{data.time:.6f}")
        for name, current, original in (("qpos", data.qpos, before[1]),
                                        ("ctrl", data.ctrl, before[2]),
                                        ("eq_active", data.eq_active, before[3])):
            differs = (not np.allclose(current, original, atol=1e-6, rtol=0)
                       if name == "ctrl" else not np.array_equal(current, original))
            if differs:
                changed.append(f"{name} changed")
        if int(model.opt.disableflags) != before[4]:
            changed.append(f"disableflags {before[4]}->{int(model.opt.disableflags)}")
        if model.opt.timestep != before[5]:
            changed.append(f"timestep {before[5]}->{model.opt.timestep}")
        if changed:
            print("Viewer sync state change:", "; ".join(changed), flush=True)
        mujoco.mj_forward(model, data)
        try:
            controller.monitor(data)
        except ValueError as error:
            raise ValueError(f"After viewer.sync: {error}") from error
        reset = data.time < before[0] or (data.time == 0 and not np.array_equal(data.qpos, before[1]))
        if reset:
            if not np.allclose(data.qpos, model.qpos0, atol=1e-8):
                raise ValueError("Viewer restored a non-neutral state; restart for a screened path.")
            controller.stop(data)
            print("Neutral reset detected: restarting rate-limited pose path.", flush=True)
        return reset


def run(args):
    if not np.isfinite(args.speed) or args.speed <= 0:
        raise ValueError("--speed must be positive and finite.")
    if not np.isfinite(args.realtime) or args.realtime <= 0:
        raise ValueError("--realtime must be positive and finite.")
    duration = args.duration if args.duration is not None else (5.0 if args.headless else float("inf"))
    if duration <= 0 or (args.duration is not None and not np.isfinite(duration)):
        raise ValueError("--duration must be positive and finite.")
    if args.camera_control and args.headless:
        raise ValueError("--camera-control requires the rendered camera; remove --headless.")
    if args.camera_control and (args.normal is not None or args.ball_direction is not None
                                 or args.tilt_deg is not None):
        raise ValueError("--camera-control cannot be combined with a fixed plate pose.")
    if args.camera_control and not (np.isfinite(args.kp) and np.isfinite(args.kd)
                                    and np.isfinite(args.ki) and np.isfinite(args.max_tilt_deg)
                                    and np.isfinite(args.integral_limit)):
        raise ValueError("Camera-control PID gains and limits must be finite.")
    if args.camera_control and (args.kp < 0 or args.kd < 0 or args.ki < 0
                                or args.kp + args.kd + args.ki == 0):
        raise ValueError("--kp, --kd and --ki must be nonnegative and not all zero.")
    if args.camera_control and args.integral_limit <= 0:
        raise ValueError("--integral-limit must be positive.")
    if args.camera_control and not 0 < args.max_tilt_deg < 15:
        raise ValueError("--max-tilt-deg must be between 0 and 15 degrees.")
    for name in ("ball_offset", "ball_velocity"):
        value = getattr(args, name)
        if value is not None and (len(value) != 2 or not np.all(np.isfinite(value))):
            raise ValueError(f"--{name.replace('_', '-')} must contain two finite values.")
    if not np.isfinite(args.kick_force) or args.kick_force <= 0:
        raise ValueError("--kick-force must be positive and finite.")
    if not np.isfinite(args.kick_duration) or args.kick_duration <= 0:
        raise ValueError("--kick-duration must be positive and finite.")
    if args.kick_time is not None:
        if not np.isfinite(args.kick_time) or args.kick_time < 0:
            raise ValueError("--kick-time must be finite and nonnegative.")
        if (len(args.kick_direction) != 2 or not np.all(np.isfinite(args.kick_direction))
                or np.linalg.norm(args.kick_direction) < 1e-12):
            raise ValueError("--kick-direction must contain two finite, nonzero values.")
    if args.ball_direction is not None:
        if args.tilt_deg is None:
            raise ValueError("--ball-direction requires --tilt-deg.")
        normal = direction_to_normal(args.ball_direction, np.deg2rad(args.tilt_deg))
    else:
        if args.tilt_deg is not None:
            raise ValueError("--tilt-deg requires --ball-direction.")
        normal = (0, 0, 1) if args.normal is None else args.normal
    target_height = args.height
    if args.camera_control and target_height is None:
        target_height = 0.070
    model = mujoco.MjModel.from_xml_path(str(ROBOT_DIR / "scene.xml"))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    frame = PlateFrame(model)
    disturbance_requested = args.ball_offset is not None or args.ball_velocity is not None
    offset = (0.0, 0.0) if args.ball_offset is None else args.ball_offset
    velocity = (0.0, 0.0) if args.ball_velocity is None else args.ball_velocity
    if disturbance_requested:
        initial_position, initial_velocity = initialize_ball_state(
            model, data, frame, offset_xy=offset, velocity_xy=velocity,
        )
    ik = InverseKinematics.from_xml(ROBOT_DIR / "robot.xml")
    controller = MuJoCoController(model, ik)
    # Position servos must hold the reference coordinates, not default ctrl=0.
    controller.stop(data)
    controller.monitor(data)
    waypoints = controller.preflight(data, normal, target_height)
    target = waypoints[-1]
    if args.ball_direction is not None:
        print("Ball acceleration direction (XY):", args.ball_direction)
        print(f"Requested plate tilt: {args.tilt_deg:.3f} deg")
        print("Mapped target normal (world):", np.asarray(normal).round(6).tolist())
    print("Motor order:", target.motor_names)
    print("Target angles (deg):", np.rad2deg(target.angles))
    print("Target plate center (m):", target.position)
    print("Collision preflight passed for", len(waypoints), "sampled poses.")
    if disturbance_requested:
        print("Initial ball position (m):", np.round(initial_position, 6).tolist())
        print("Initial ball velocity (m/s):", np.round(initial_velocity, 6).tolist())
    waypoint_index = 0
    ball_controller = (BallPIDController(
        kp=args.kp, kd=args.kd, ki=args.ki, max_tilt_deg=args.max_tilt_deg,
        integral_limit=args.integral_limit,
    ) if args.camera_control else None)
    ball_disturbance = BallDisturbance(model, args.kick_force, args.kick_duration)
    scheduled_kick_started = False
    camera_target_angles = None
    # The viewer renders far slower than the 1 ms physics timestep, so pacing
    # per frame would run the mechanism in slow motion. Chase simulated time
    # instead: each frame runs however many steps the elapsed wall time needs.
    simulated_clock = data.time

    def step():
        nonlocal waypoint_index, scheduled_kick_started
        mujoco.mj_forward(model, data)
        try:
            controller.monitor(data)
        except ValueError as error:
            raise ValueError(f"Before physics step: {error}") from error
        if args.camera_control and camera_target_angles is not None:
            target_angles = camera_target_angles
        else:
            waypoint = waypoints[waypoint_index]
            target_angles = waypoint.angles
        command = controller.command(data, target_angles, args.speed)
        if (not args.camera_control or camera_target_angles is None) and \
                np.max(np.abs(command - target_angles)) < 1e-9 and waypoint_index < len(waypoints) - 1:
            waypoint_index += 1
        if (args.kick_time is not None and not scheduled_kick_started
                and data.time >= args.kick_time):
            ball_disturbance.kick(args.kick_direction, data.time)
            scheduled_kick_started = True
            print(f"Scheduled ball kick at t={data.time:.3f}s, direction="
                  f"{tuple(args.kick_direction)}, force={args.kick_force:.3f}N, "
                  f"duration={args.kick_duration:.3f}s", flush=True)
        _, plate_rotation = frame.update(model, data)
        ball_disturbance.apply(data, plate_rotation)
        try:
            mujoco.mj_step(model, data)
        finally:
            ball_disturbance.clear_force(data)
        # mj_step leaves derived poses at the pre-integration state.
        mujoco.mj_forward(model, data)
        controller.monitor(data)

    def advance(seconds):
        """Catch simulated time up with elapsed wall time."""
        nonlocal simulated_clock
        simulated_clock += seconds
        while data.time < simulated_clock and data.time < duration:
            step()
        if data.time < simulated_clock:
            simulated_clock = data.time

    try:
        if args.headless:
            while data.time < duration:
                step()
        else:
            system_fonts = Path("/usr/share/fonts/truetype/dejavu")
            if system_fonts.is_dir():
                os.environ.setdefault("QT_QPA_FONTDIR", str(system_fonts))
            import cv2
            from mujoco import viewer as mujoco_viewer
            from src.computer_vision.tracker import detect_ball_measurement

            camera_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "plate_cam")
            if camera_id < 0:
                raise ValueError("Camera 'plate_cam' was not found.")
            ball_geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "ball_geom")
            if (ball_geom_id < 0
                    or model.geom_type[ball_geom_id] != mujoco.mjtGeom.mjGEOM_SPHERE):
                raise ValueError("Ball camera control requires spherical geom 'ball_geom'.")
            ball_radius = float(model.geom_size[ball_geom_id, 0])
            options = mujoco.MjvOption()
            options.sitegroup[5] = 0
            renderer = mujoco.Renderer(model, height=480, width=640)
            last_ball_time = None
            lost_since = None
            camera_status = "waiting for ball" if args.camera_control else "tracking only"
            disturbance_status = "keys: W/A/S/D push ball; Space clears"
            try:
                with mujoco_viewer.launch_passive(model, data) as viewer:
                    with viewer.lock():
                        viewer.opt.sitegroup[5] = 0
                    next_image_time = 0.0
                    last_wall_time = time.monotonic()
                    while viewer.is_running() and data.time < duration:
                        now = time.monotonic()
                        elapsed = now - last_wall_time
                        last_wall_time = now
                        with viewer.lock():
                            advance(args.realtime * elapsed)
                            origin, rotation = frame.update(model, data)
                            frame.draw_axes(viewer.user_scn, origin, rotation)
                            camera_position = data.cam_xpos[camera_id].copy()
                            camera_rotation = data.cam_xmat[camera_id].reshape(3, 3).copy()
                            image_time = data.time
                        if data.time >= next_image_time:
                            renderer.update_scene(data, camera=camera_id, scene_option=options)
                            bgr = cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)
                            ball_measurement = detect_ball_measurement(bgr, view=True)
                            if args.camera_control and ball_measurement is not None:
                                try:
                                    ball_pixel, pixel_radius = ball_measurement
                                    ball_xy = ball_pixel_to_plate_xy(
                                        ball_pixel, pixel_radius, bgr.shape,
                                        camera_position, camera_rotation,
                                        model.cam_fovy[camera_id], origin, rotation,
                                        ball_radius=ball_radius,
                                    )
                                    with viewer.lock():
                                        feedback = ball_controller.update(ball_xy, image_time)
                                        world_acceleration = (
                                            rotation[:, 0] * feedback.acceleration_xy[0]
                                            + rotation[:, 1] * feedback.acceleration_xy[1]
                                        )
                                        requested_normal = normal_for_acceleration(
                                            world_acceleration[:2], ball_controller.max_tilt_rad,
                                        )
                                        previous_angles = controller.measured_angles(data)
                                        candidate = None
                                        current_normal = rotation[:, 2]
                                        for fraction in np.linspace(0.25, 1.0, 4):
                                            path_normal = ((1 - fraction) * current_normal
                                                           + fraction * requested_normal)
                                            path_normal /= np.linalg.norm(path_normal)
                                            candidate = ik.solve(
                                                path_normal, target_height,
                                                previous_angles=previous_angles,
                                                feasibility=lambda result: controller.feasibility(result, data),
                                            )
                                            previous_angles = candidate.angles
                                        if getattr(args, 'target_log', None):
                                            actual = controller.measured_angles(data)
                                            old = camera_target_angles
                                            record = dict(sim_time=float(image_time), wall_time=time.monotonic(),
                                                target_deg=np.degrees(candidate.angles).tolist(),
                                                previous_target_deg=None if old is None else np.degrees(old).tolist(),
                                                servo_command_deg=np.degrees(controller.last_command).tolist(),
                                                measured_deg=np.degrees(actual).tolist(),
                                                previous_error_deg=None if old is None else float(np.max(np.abs(np.degrees(old-actual)))),
                                                previous_command_error_deg=None if old is None else float(np.max(np.abs(np.degrees(old-controller.last_command)))),
                                                ball_xy_m=ball_xy.tolist())
                                            with open(args.target_log, 'a', encoding='utf-8') as log:
                                                log.write(json.dumps(record, allow_nan=False)+'\n')
                                        camera_target_angles = candidate.angles.copy()
                                        target = candidate
                                    last_ball_time = image_time
                                    lost_since = None
                                    camera_status = (
                                        f"ball {ball_xy[0] * 100:.1f}, {ball_xy[1] * 100:.1f} cm"
                                    )
                                except ValueError as error:
                                    camera_status = f"control hold: {str(error)[:50]}"
                            elif args.camera_control:
                                if camera_target_angles is not None and last_ball_time is not None:
                                    if lost_since is None:
                                        lost_since = image_time
                                    if image_time - lost_since >= 0.2:
                                        with viewer.lock():
                                            camera_target_angles = controller.measured_angles(data)
                                        ball_controller.reset()
                                        last_ball_time = None
                                        camera_status = "ball lost; holding motors"
                            if args.camera_control:
                                cv2.putText(bgr, camera_status, (10, 25), cv2.FONT_HERSHEY_SIMPLEX,
                                            0.55, (0, 255, 255), 2)
                            cv2.putText(bgr, disturbance_status, (10, bgr.shape[0] - 12),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1)
                            window_name = "Camera ball control" if args.camera_control else "Plate camera"
                            cv2.imshow(window_name, bgr)
                            key = cv2.waitKey(1) & 0xFF
                            if key == 27:
                                break
                            key_directions = {
                                ord("w"): (0, 1),
                                ord("a"): (-1, 0),
                                ord("s"): (0, -1),
                                ord("d"): (1, 0),
                            }
                            if key in key_directions:
                                with viewer.lock():
                                    ball_disturbance.kick(key_directions[key], data.time)
                                disturbance_status = (
                                    f"kick {key_directions[key]}: {args.kick_force:.3f} N "
                                    f"for {args.kick_duration:.3f} s"
                                )
                            elif key == ord(" "):
                                with viewer.lock():
                                    ball_disturbance.clear(data)
                                disturbance_status = "disturbance cleared"
                            next_image_time = image_time + 1/30
                        if sync_checked(viewer, model, data, controller):
                            with viewer.lock():
                                if disturbance_requested:
                                    initialize_ball_state(
                                        model, data, frame,
                                        offset_xy=offset, velocity_xy=velocity,
                                    )
                                    print("Reset detected: reapplied initial ball disturbance.", flush=True)
                                waypoints = controller.preflight(data, normal, target_height)
                                waypoint_index = 0
                                camera_target_angles = None
                                target = waypoints[-1]
                                if ball_controller is not None:
                                    ball_controller.reset()
                                ball_disturbance.clear(data)
                                scheduled_kick_started = False
                                last_ball_time = None
                                lost_since = None
                                next_image_time = 0.0
                                simulated_clock = data.time
            finally:
                renderer.close()
                cv2.destroyAllWindows()
    except (ValueError, RuntimeError):
        controller.stop(data)
        raise
    actual_position, actual_rotation = frame.update(model, data)
    position_error = np.linalg.norm(actual_position - target.position)
    normal_error = np.rad2deg(np.arccos(np.clip(actual_rotation[:, 2] @ target.rotation[:, 2], -1, 1)))
    print(f"Simulated time: {data.time:.3f} s")
    print("Actual plate center (m):", actual_position)
    print(f"Position error: {position_error * 1000:.3f} mm; normal error: {normal_error:.3f} deg")
    return data, target


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        if args.target_log:
            with open(args.target_log,'x',encoding='utf-8') as log:
                log.write(json.dumps({'event':'start','args':vars(args)})+'\n')
        run(args)
    except mujoco.FatalError as error:
        detail = str(error)
        if "gladLoadGL" in detail or "GLFW" in detail or "display" in detail.lower():
            print(
                "Simulation stopped: MuJoCo could not initialize the OpenGL/GLFW "
                "display. Check DISPLAY/XAUTHORITY and run from the active desktop "
                "session; --camera-control requires a working graphical display. "
                f"Original error: {detail}"
            )
        else:
            print(f"Simulation stopped: {detail}")
        return 1
    except (ValueError, RuntimeError) as error:
        print(f"Simulation stopped: {error}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
