"""Temporal association of observed ball candidates; never output predictions.

Reacquisition requires several consistent observations. Missing/rejected frames
return None, so a motor controller cannot treat a prediction as a measurement.
"""
import math
import cv2
import numpy as np
from .tracker import detect_ball_measurement


class BallTracker:
    def __init__(self, *, color='yellow', profile=None, confirmations=3,
                 max_speed_px_s=1800., lost_after_s=.3):
        if confirmations < 2 or max_speed_px_s <= 0 or lost_after_s <= 0:
            raise ValueError('Invalid temporal tracker settings.')
        self.color, self.profile = color, profile
        self.confirmations = confirmations
        self.max_speed = max_speed_px_s
        self.lost_after = lost_after_s
        self.reset()

    def reset(self):
        self._last = None
        self._last_time = None
        self._velocity = np.zeros(2)
        self._hits = 0
        self.state = 'searching'
        self.candidate_count = 0

    def update(self, image, timestamp, *, view=False):
        timestamp = float(timestamp)
        if not math.isfinite(timestamp):
            raise ValueError('Timestamp must be finite.')
        if self._last_time is not None and (timestamp <= self._last_time or
                timestamp-self._last_time > self.lost_after):
            self.reset()
        candidates = detect_ball_measurement(image, color=self.color,
                         profile=self.profile, _return_candidates=True)
        self.candidate_count = len(candidates)
        selected = None
        if self._last is not None:
            dt = timestamp-self._last_time
            previous = np.array(self._last[1:3])
            predicted = previous + self._velocity*min(dt,.08)
            radius = self._last[3]
            eligible = []
            for c in candidates:
                point = np.array(c[1:3])
                displacement = np.linalg.norm(point-previous)
                # Include a small localization allowance but reject teleports.
                if displacement > self.max_speed*dt + max(5.,radius*.2):continue
                if not .70 <= c[3]/radius <= 1.40:continue
                cost = np.linalg.norm(point-predicted)/max(radius,1) + 2*abs(math.log(c[3]/radius))
                eligible.append((cost,c))
            if eligible:selected=min(eligible,key=lambda item:item[0])[1]
        elif candidates:
            if self.profile is not None:
                expected=(self.profile['radius_min']+self.profile['radius_max'])/2
                # Start with size/shape, not largest colored object.
                selected=max(candidates,key=lambda c:c[0]/max(c[3]**2,1)/(1+4*abs(math.log(c[3]/expected))))
            else:selected=max(candidates,key=lambda c:c[0])
        if selected is None:
            if self._hits < self.confirmations:
                self._hits=0
            self.state='lost' if self._last is not None else 'searching'
            return None
        if self._last is not None:
            dt=timestamp-self._last_time
            measured=(np.array(selected[1:3])-np.array(self._last[1:3]))/dt
            self._velocity=.5*self._velocity+.5*measured
        self._last=selected
        self._last_time=timestamp
        self._hits+=1
        center=tuple(int(round(v)) for v in selected[1:3])
        self.state='tracking' if self._hits>=self.confirmations else 'confirming'
        if view:
            paint=(0,255,0) if self.state=='tracking' else (0,165,255)
            if selected[4] is not None:cv2.ellipse(image,selected[4],paint,2)
            else:cv2.circle(image,center,int(round(selected[3])),paint,2)
            cv2.circle(image,center,3,paint,-1)
            cv2.putText(image,self.state,(center[0]+8,center[1]),cv2.FONT_HERSHEY_SIMPLEX,.5,paint,1)
        if self.state!='tracking':return None
        return center,float(selected[3])
