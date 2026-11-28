"""Latest-only camera target delivery. One worker owns serial; no stale replay."""
import math
import json
from pathlib import Path
import secrets
import threading
import time
from .transport import StandaloneStream, degrees_to_pulses
from src.logging_jsonl import AsyncLog

class CameraMotorSession:
    def __init__(self,port,reference_pulses=None,*,vmax=450,accel=1000,ttl_ms=200,max_age=.15,client_factory=StandaloneStream,command_log_dir='motor_logs',controller_name='pid'):
        if not math.isfinite(max_age)or not 0<max_age<=.2:raise ValueError('max_age must be0..0.2s')
        if type(ttl_ms)is not int or not 50<=ttl_ms<=250:raise ValueError('TTL50..250ms')
        if type(vmax)is not int or not 1<=vmax<=889 or type(accel)is not int or not 1<=accel<=5000:raise ValueError('Invalid motor limits')
        self.port=port;self.reference=None if reference_pulses is None else tuple(reference_pulses)
        if self.reference is not None and (len(self.reference)!=3 or any(type(p)is not int or not -266<=p<=533 for p in self.reference)):raise ValueError('Invalid reference pulses')
        if controller_name not in ('pid','rl','mpc'):raise ValueError('Invalid controller_name')
        self.controller_name=controller_name
        self.command_log_dir=Path(command_log_dir)if command_log_dir is not None else None
        self.command_log_path=None
        self._command_log=None
        self._previous_target=None
        self.vmax=vmax;self.accel=accel;self.ttl_ms=ttl_ms;self.max_age=max_age;self.factory=client_factory
        self._lock=threading.Lock();self._stop=threading.Event();self._ready=threading.Event()
        self._thread=None;self._target=None;self._error=None;self._last_angles=None
        self._pause_requested=False;self._last_stamp=None
        self._return_requested=False
        self._last_submit_time=None
        self._last_submit_gap=None
        self._last_ack_print=-math.inf
        self._zero_timeout=max(5.,2*799/vmax+2*vmax/accel+3.)
    @property
    def last_angles(self):
        with self._lock:return self._last_angles
    def start(self):
        if self._thread is not None:raise RuntimeError('Session is single-use')
        self._thread=threading.Thread(target=self._run,name='camera-stream1',daemon=True);self._thread.start()
        if not self._ready.wait(self._zero_timeout+2):self._stop.set();raise TimeoutError('Motor startup/return-zero not confirmed')
        self.check();return self
    def check(self):
        with self._lock:error=self._error
        if error is not None:raise RuntimeError('Motor session stopped: '+str(error))from error
        if self._stop.is_set():raise RuntimeError('Motor session stopped; explicit restart required')
    def submit(self,angles_deg,timestamp):
        angles=tuple(float(a)for a in angles_deg);degrees_to_pulses(angles)
        now=time.monotonic()
        if not math.isfinite(timestamp)or timestamp>now+.005 or now-timestamp>self.max_age:raise ValueError('Stale or future camera target')
        self.check()
        with self._lock:
            if self._last_stamp is not None and timestamp<=self._last_stamp:raise ValueError('Out-of-order camera target')
            self._last_submit_gap=None if self._last_submit_time is None else now-self._last_submit_time
            self._last_submit_time=now
            self._last_stamp=timestamp
            self._target=(angles,timestamp)
    def pause(self):
        """Normal ball loss: discard target and request H, preserving reference.

        The serial owner orders H before any newly submitted reacquisition target.
        A transport/watchdog failure still faults the session; never auto-rearm.
        """
        self.check()
        with self._lock:
            self._target=None
            self._pause_requested=True
    def hold(self):
        # Latched: no image reacquisition may restart motion automatically.
        self._stop.set()
    def close(self, *, return_to_zero=False):
        with self._lock:self._return_requested=return_to_zero
        self._stop.set()
        if self._thread is not None:
            self._thread.join(self._zero_timeout+5 if return_to_zero else 5)
            if self._thread.is_alive():raise TimeoutError('Serial worker shutdown unconfirmed; firmware TTL must brake')
            with self._lock:error=self._error
            if error is not None:raise RuntimeError('Motor shutdown/session error: '+str(error))from error
    def _log_event(self,event,**fields):
        if self._command_log is not None:
            row={'event':event,'monotonic':time.monotonic(),'controller':self.controller_name,**fields}
            self._command_log.write(json.dumps(row,allow_nan=False)+'\n')
            self._command_log.flush()

    def _expired_target_error(self,stamp):
        now=time.monotonic()
        with self._lock:
            since_submit=None if self._last_submit_time is None else (now-self._last_submit_time)*1000
            gap=None if self._last_submit_gap is None else self._last_submit_gap*1000
        return TimeoutError(f'Camera target expired; no stale refresh: age_ms={(now-stamp)*1000:.1f}, '
                            f'limit_ms={self.max_age*1000:.1f}, since_submit_ms={since_submit}, '
                            f'last_submit_gap_ms={gap}')

    def _send_logged(self,client,pulses,*,phase,angles=None,stamp=None):
        # Q observes pending motion before T, not the exact acceptance instant.
        query_started=time.monotonic()
        before=client.query()
        old=self._previous_target
        changed=old is not None and tuple(pulses)!=old
        pending=old is not None and tuple(before.pulses)!=old
        started=time.monotonic()
        if stamp is not None and started-stamp>self.max_age:
            raise self._expired_target_error(stamp)
        after=client.send_target(pulses,self.ttl_ms)
        ack_time=time.monotonic()
        row={'event':'target_ack','phase':phase,'monotonic':started,
             'session':after.session,'sequence':after.sequence,
             'old_target_pulses':old,'new_target_pulses':tuple(pulses),
             'new_target_deg':angles,'before_pulses':tuple(before.pulses),
             'before_stopped':before.stopped,'after_pulses':tuple(after.pulses),
             'after_stopped':after.stopped,'target_changed':changed,
             'old_target_not_reached_before_send':pending,
             'accepted_while_moving_before_old_arrival':bool(changed and pending and not before.stopped),
             'ack_ms':(ack_time-started)*1000,
              'query_ms':(started-query_started)*1000,
              'query_and_target_ms':(ack_time-query_started)*1000,
              'frame_timestamp':stamp,'ack_monotonic':ack_time,
              'retarget_evidence':'moving/pending observed by Q before T; not measured at acceptance',
              'target_age_at_ack_ms':None if stamp is None else (ack_time-stamp)*1000,
             'target_age_ms':None if stamp is None else (started-stamp)*1000}
        # Record transport acceptance in memory before logging can fail. A disk
        # error does not mean the board rejected a target already acknowledged.
        self._previous_target=tuple(pulses)
        if angles is not None:
            with self._lock:self._last_angles=tuple(angles)
        self._log_event('target_ack',**{k:v for k,v in row.items() if k!='event'})
        if row['accepted_while_moving_before_old_arrival'] and started-self._last_ack_print>=1.:
            self._last_ack_print=started
            print(f"RETARGET ACK seq={after.sequence}: old={old} pos_before={tuple(before.pulses)} new={tuple(pulses)} moving=1 old_not_reached=1 ack_ms={row['ack_ms']:.1f}",flush=True)
        return after
    def _go_zero(self,client,*,startup=False):
        deadline=time.monotonic()+self._zero_timeout
        while True:
            if startup and self._stop.is_set():raise RuntimeError('Startup return cancelled')
            state=self._send_logged(client,(0,0,0),phase='startup_zero'if startup else 'exit_zero')
            if state.fault or not state.session or not state.referenced:
                raise RuntimeError('Return-zero lost reference/session')
            if state.stopped and tuple(state.pulses)==(0,0,0):
                # H cancels TTL without dropping the established reference.
                state=client.halt()
                if state.fault or not state.session or not state.referenced or not state.stopped or tuple(state.pulses)!=(0,0,0):
                    raise RuntimeError('Return-zero completion not confirmed')
                self._previous_target=None
                return
            if time.monotonic()>deadline:raise TimeoutError('Return-zero timed out')
            time.sleep(.02)
    def _run(self):
        client=None;armed=False
        try:
            with self.factory(self.port,timeout=.3)as client:
                try:
                    if self.command_log_dir is not None:
                        self.command_log_dir.mkdir(parents=True,exist_ok=True)
                        self.command_log_path=self.command_log_dir/('targets-'+time.strftime('%Y%m%d-%H%M%S')+'-'+secrets.token_hex(3)+'.jsonl')
                        self._command_log=AsyncLog(self.command_log_path)
                        print('Motor target ACK log:',self.command_log_path,flush=True)
                        self._log_event('metadata',schema_version=1,started_at_unix=time.time(),
                            port=self.port,vmax=self.vmax,accel=self.accel,ttl_ms=self.ttl_ms,
                            max_age_s=self.max_age,reference_override=self.reference,
                            position_evidence='firmware emitted-pulse counters; not encoder measurements')
                    state=client.query()
                    if state.fault or not state.stopped or state.session:raise RuntimeError('Require healthy stopped unarmed board')
                    self._log_event('board_initial',pulses=list(state.pulses),stopped=state.stopped)
                    reference=tuple(state.pulses)if self.reference is None else self.reference
                    # LIMITS invalidates the reference, not the emitted position.
                    # Reassert the existing coordinates instead of blindly zeroing.
                    client.configure(self.vmax,self.accel);client.reference(reference)
                    client.arm(secrets.randbelow(0xffffffff)+1);armed=True
                    self._go_zero(client,startup=True)
                    self._ready.set()
                    while not self._stop.is_set():
                        if self._command_log is not None:self._command_log.check()
                        with self._lock:
                            pause=self._pause_requested
                            self._pause_requested=False
                            target=self._target
                        if pause:
                            state=client.halt()
                            self._log_event('pause_ack',session=state.session,referenced=state.referenced,stopped=state.stopped)
                            self._previous_target=None
                            if state.fault or not state.session or not state.referenced:
                                raise RuntimeError('Pause could not preserve reference/session; manual recovery required')
                            # Re-read next iteration so a target captured before H
                            # cannot be replayed after a newer pause request.
                            self._stop.wait(.002)
                            continue
                        if target is not None:
                            angles,stamp=target
                            if time.monotonic()-stamp>self.max_age:
                                # A fresh submit/pause may have replaced the local
                                # snapshot while this worker was descheduled.
                                with self._lock:
                                    replaced=self._pause_requested or self._target is None or self._target[1]!=stamp
                                if replaced:continue
                                raise self._expired_target_error(stamp)
                            self._send_logged(client,degrees_to_pulses(angles),phase=self.controller_name,angles=angles,stamp=stamp)
                            with self._lock:self._last_angles=angles
                        self._stop.wait(.02)
                    # Only explicit graceful exit requests this motion. Exceptions
                    # skip this block and go straight to brake/disarm.
                    with self._lock:return_requested=self._return_requested
                    if return_requested:self._go_zero(client)
                finally:
                    import sys
                    primary_error=sys.exc_info()[1]
                    if armed:
                        client.disarm();deadline=time.monotonic()+3
                        while True:
                            state=client.query()
                            if state.stopped and not state.session and not state.referenced:
                                try:self._log_event('disarm_confirmed',pulses=list(state.pulses),stopped=True,session=state.session,referenced=state.referenced)
                                except Exception as log_error:
                                    if primary_error is None:raise
                                    if hasattr(primary_error,'add_note'):primary_error.add_note(f'Final-state log failed: {log_error}')
                                break
                            if time.monotonic()>deadline:raise TimeoutError('Motor stop not confirmed')
                            time.sleep(.02)
        except BaseException as error:
            try:self._log_event('fault',error_type=type(error).__name__,error=str(error))
            except Exception:pass  # Never replace the motor/transport fault with a log fault.
            with self._lock:self._error=error
            self._stop.set()
        finally:
            try:
                if self._command_log is not None:self._command_log.close()
            except Exception as log_error:
                with self._lock:
                    if self._error is None:self._error=log_error
            finally:
                self._ready.set()
