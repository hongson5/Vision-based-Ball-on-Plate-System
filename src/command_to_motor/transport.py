"""Explicit three-axis Monster8 STREAM1 host. Import and CLI dry runs never open USB.

Reference is an operator declaration, NOT homing. No automatic reference, arm,
retry, replay, or return to zero. An ACK means accepted, not arrived.
"""
import argparse
from dataclasses import asdict, dataclass
import json
import math
import re
import secrets
import time

from .protocol import angles_to_pulses, encode_target

CAP = 'MCAP V1 BOARDMONSTER8V2 MCUF407VE OUTPUT1 TICK2000 SCALE3200 STANDALONE1 STREAM1'
MIN_PULSE, MAX_PULSE = -266, 533
UINT32_MAX = 0xffffffff


class ProtocolError(RuntimeError):
    """An untrusted, incomplete, or inconsistent reply; command outcome unknown."""


class CommandRejected(RuntimeError):
    """Firmware explicitly rejected a command (complete reply consumed)."""


@dataclass(frozen=True)
class Status:
    session: int
    sequence: int
    pulses: tuple
    stopped: bool
    referenced: bool
    active: bool
    fault: bool
    isr_us: int


def _integer(value, low, high, name):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f'{name} must be an integer in [{low}, {high}]')
    return value


def _pulses(values):
    values = tuple(values)
    if len(values) != 3:
        raise ValueError('Exactly three pulse positions required')
    return tuple(_integer(v, MIN_PULSE, MAX_PULSE, 'pulse') for v in values)


def degrees_to_pulses(angles):
    angles = tuple(angles)
    if len(angles) != 3 or any(isinstance(v, bool) or not isinstance(v, (int, float))
                              or not math.isfinite(v) or not -30 <= v <= 60 for v in angles):
        raise ValueError('Exactly three finite angles in [-30, 60] degrees required')
    return _pulses(angles_to_pulses(angles, 3200))


def parse_reply(lines, query=False):
    """Parse the entire ordered reply, including diagnostics, atomically."""
    if len(lines) != 3 or (lines[0] != CAP if query else lines[0] not in ('MACK 0', 'MACK 1')):
        raise ProtocolError('Unexpected identity/ACK; require exact three-axis STREAM1 firmware')
    row = lines[1].split(' ')
    if len(row) != 10 or row[0] != 'MSTAT' or any(not re.fullmatch(r'-?(0|[1-9][0-9]*)', x) for x in row[1:]):
        raise ProtocolError('Malformed MSTAT')
    v = [int(x) for x in row[1:]]
    if not all(0 <= x <= UINT32_MAX for x in v[:2]) or not all(MIN_PULSE <= x <= MAX_PULSE for x in v[2:5]) or any(x not in (0, 1) for x in v[5:]):
        raise ProtocolError('Out-of-bounds status')
    diag = re.fullmatch(r'MDIAG ISR_US(0|[1-9][0-9]*) CLOCKHW1 DIRVALID0', lines[2])
    if not diag or int(diag[1]) > UINT32_MAX:
        raise ProtocolError('Malformed hardware diagnostics')
    status = Status(v[0], v[1], tuple(v[2:5]), *(bool(x) for x in v[5:]), int(diag[1]))
    return status, query or lines[0] == 'MACK 1'


class StandaloneStream:
    """Synchronous, single-owner serial client; never use concurrently.

    Construction is inert. ``open()`` or a context opens the port, but does not
    query/reference/arm. After any I/O or protocol failure, close and reopen,
    query identity, inspect the board and explicitly reference/arm again.
    """
    def __init__(self, port, *, baudrate=250000, timeout=1.0, max_line_bytes=256,
                 serial_factory=None):
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError('Positive finite deadline required')
        _integer(max_line_bytes, 64, 4096, 'max_line_bytes')
        self.port, self.baudrate = port, baudrate
        self.timeout, self.max_line_bytes = timeout, max_line_bytes
        self.serial_factory = serial_factory
        self._link = None
        self._identity = False
        self._failed = False
        self._sequence = 0
        self.status = None

    @property
    def faulted(self):
        return self._failed

    def open(self):
        if self._link is not None:
            raise RuntimeError('Already open')
        factory = self.serial_factory
        if factory is None:
            import serial
            factory = serial.Serial
        self._link = factory(self.port, self.baudrate, timeout=min(.05, self.timeout),
                             write_timeout=min(.2, self.timeout), exclusive=True)
        self._identity, self._failed, self._sequence, self.status = False, False, 0, None
        return self

    def close(self):
        link, self._link = self._link, None
        self._identity = False
        if link is not None:
            link.close()

    def __enter__(self):
        return self.open()

    def __exit__(self, *exc):
        self.close()

    def _ready(self, safety=False):
        if self._link is None:
            raise RuntimeError('Explicitly open the client first')
        if not self._identity:
            raise RuntimeError('Query and verify STREAM1 identity first')
        if self._failed and not safety:
            raise RuntimeError('Client faulted; manual close/reopen and recovery required')

    def _exchange(self, packet, *, query=False, safety=False, expected=None):
        if query:
            if self._link is None:
                raise RuntimeError('Explicitly open the client first')
            if self._failed:
                raise RuntimeError('Client faulted; manual recovery required')
        else:
            self._ready(safety)
        deadline = time.monotonic() + self.timeout
        try:
            if self._link.write(packet) != len(packet):
                raise ProtocolError('Short write; outcome unknown, no replay')
            # No unbounded flush(): write_timeout bounds serial writes.
            lines = []
            for _ in range(3):
                raw = bytearray()
                while not raw.endswith(b'\n'):
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError('Reply deadline; outcome unknown, no replay; watchdog brakes')
                    self._link.timeout = min(.05, remaining)
                    part = self._link.read(1)
                    if not isinstance(part, bytes) or len(part) > 1:
                        raise ProtocolError('Invalid serial read')
                    raw.extend(part)
                    if len(raw) > self.max_line_bytes:
                        raise ProtocolError('Oversized reply line')
                lines.append(raw[:-1].removesuffix(b'\r').decode('ascii'))
            status, accepted = parse_reply(lines, query)
            if accepted and expected is not None and not expected(status):
                raise ProtocolError('Accepted command has inconsistent status')
            self.status = status
            if query:
                self._identity = True
            if not accepted:
                raise CommandRejected('Command rejected by firmware')
            return status
        except CommandRejected:
            raise
        except Exception:
            self._failed = True
            raise

    def query(self):
        return self._exchange(b'Q\n', query=True)

    def _motion_ready(self):
        self._ready()
        if self.status.fault:
            raise RuntimeError('Sticky firmware fault; hardware reset and manual recovery required')

    def configure(self, vmax, accel):
        _integer(vmax, 1, 889, 'vmax')
        _integer(accel, 1, 5000, 'accel')
        self._motion_ready()
        if not self.status.stopped or self.status.session:
            raise RuntimeError('LIMITS requires stopped and unarmed')
        return self._exchange(f'LIMITS {vmax} {accel}\n'.encode(), expected=lambda s: not s.referenced and not s.session and s.stopped)

    def reference(self, pulses):
        p = _pulses(pulses)
        self._motion_ready()
        if not self.status.stopped or self.status.session:
            raise RuntimeError('REFERENCE requires stopped and unarmed; operator declaration, not homing')
        return self._exchange(('REFERENCE %d %d %d\n' % p).encode(), expected=lambda s: s.referenced and s.stopped and not s.session and s.pulses == p)

    def arm(self, session):
        _integer(session, 1, UINT32_MAX, 'session')
        self._motion_ready()
        if not self.status.stopped or not self.status.referenced or self.status.session:
            raise RuntimeError('ARM requires stopped, referenced and unarmed')
        status = self._exchange(f'ARM {session}\n'.encode(), expected=lambda s: s.session == session and s.sequence == 0 and s.referenced)
        self._sequence = 0
        return status

    def send_target(self, pulses, ttl_ms=150):
        p = _pulses(pulses)
        _integer(ttl_ms, 20, 250, 'ttl_ms')
        self._motion_ready()
        if not self.status.session or not self.status.referenced:
            raise RuntimeError('Explicit reference and ARM required')
        if self._sequence == UINT32_MAX:
            raise RuntimeError('Sequence exhausted; disarm and explicitly start a new session')
        # Reserve BEFORE write, even when a write/ACK is lost. Never replay.
        self._sequence += 1
        sequence, session = self._sequence, self.status.session
        packet = b'T ' + encode_target(session, sequence, p, ttl_ms)
        return self._exchange(packet, expected=lambda s: s.session == session and s.sequence == sequence and s.referenced)

    def send_angles(self, angles, ttl_ms=150):
        return self.send_target(degrees_to_pulses(angles), ttl_ms)

    def move_relative(self, delta_pulses, ttl_ms=150):
        """Move from freshly queried emitted position; never from last target.

        One-shot TTL command: caller must refresh the returned absolute target
        for longer moves. This method never retries/replays or waits for arrival.
        """
        delta=tuple(delta_pulses)
        if len(delta)!=3 or any(type(v)is not int for v in delta):
            raise ValueError('Expected three integer pulse offsets')
        state=self.query()
        return self.send_target(tuple(p+d for p,d in zip(state.pulses,delta)),ttl_ms)

    def set_zero(self):
        """Declare current stopped/unarmed position zero, WITHOUT motor motion.

        Changes the coordinate frame; not homing. Use only when that physical
        pose actually represents the intended IK zero.
        """
        self.query()
        return self.reference((0,0,0))

    def go_zero(self, ttl_ms=150):
        """Send an absolute zero target, WITH motor motion; caller refreshes TTL."""
        return self.send_target((0,0,0),ttl_ms)

    def halt(self):
        return self._exchange(b'H\n', safety=True)

    def disarm(self):
        # During controlled braking session/reference may persist until stopped.
        return self._exchange(b'D\n', safety=True)

    def estop(self):
        # Safety commands remain available despite firmware OR client fault.
        return self._exchange(b'ESTOP\n', safety=True, expected=lambda s: s.fault)


def run_demo(args, serial_factory=None):
    targets = [degrees_to_pulses(a) for a in (getattr(args, 'waypoint_deg', None) or [args.targets_deg])]
    reference = _pulses(args.reference)
    records = []
    with StandaloneStream(args.port, serial_factory=serial_factory) as client:
        status = client.query()
        if status.fault or not status.stopped or status.session:
            raise RuntimeError('Require healthy stopped/unarmed firmware before operator reference')
        try:
            client.reference(reference)
            client.arm(secrets.randbelow(UINT32_MAX) + 1)
            for target in targets:
                until, next_tick = time.monotonic() + args.duration, time.monotonic()
                while time.monotonic() < until:
                    records.append(asdict(client.send_target(target, args.ttl_ms)))
                    next_tick += 1 / args.rate
                    pause = min(next_tick, until) - time.monotonic()
                    if pause > 0:
                        time.sleep(pause)
        finally:
            # Only after exact identity verification. Never return implicitly to zero.
            client.disarm()
            deadline = time.monotonic() + 3
            while True:
                state = client.query()
                if state.stopped and not state.session and not state.referenced:
                    break
                if time.monotonic() >= deadline:
                    raise TimeoutError('Braking stop not confirmed; inspect board')
                time.sleep(.02)
    return records


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--port')
    parser.add_argument('--declare-reference', action='store_true')
    parser.add_argument('--reference', nargs=3, type=int, metavar=('P0', 'P1', 'P2'))
    parser.add_argument('--targets-deg', nargs=3, type=float, default=(0, 0, 0))
    parser.add_argument('--waypoint-deg', nargs=3, type=float, action='append',
                        help='Repeat for changing atomic targets; duration applies to each waypoint')
    parser.add_argument('--duration', type=float, default=1)
    parser.add_argument('--rate', type=float, default=20)
    parser.add_argument('--ttl-ms', type=int, default=150)
    args = parser.parse_args(argv)
    try:
        target = degrees_to_pulses(args.targets_deg)
        waypoints = [degrees_to_pulses(a) for a in (args.waypoint_deg or [])]
        _integer(args.ttl_ms, 20, 250, 'ttl_ms')
        if not math.isfinite(args.duration) or not 0 < args.duration <= 60:
            raise ValueError('duration must be in (0, 60] seconds')
        if not math.isfinite(args.rate) or not 1 <= args.rate <= 100 or 1000 / args.rate >= args.ttl_ms:
            raise ValueError('rate must be 1..100 Hz with interval shorter than TTL')
        if args.reference is not None:
            _pulses(args.reference)
    except ValueError as exc:
        parser.error(str(exc))
    if not args.execute:
        print(json.dumps(dict(dry_run=True, reference_pulses=args.reference,
                              target_pulses=waypoints or [target], duration_per_target=args.duration, rate=args.rate,
                              ttl_ms=args.ttl_ms, plan=['Q (verify identity/stopped/unarmed)',
                              'REFERENCE (operator declaration)', 'ARM (fresh session)',
                              'T RT1 (atomic three-axis TTL refresh)', 'D', 'Q until stopped'])))
        return
    if not args.port or not args.declare_reference or args.reference is None:
        parser.error('--execute requires --port --declare-reference --reference P0 P1 P2')
    print(json.dumps(run_demo(args), indent=2))


if __name__ == '__main__':
    main()
