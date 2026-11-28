"""Detect red simulated or yellow real balls using color and shape checks."""

import cv2
import numpy as np


def detect_ball_measurement(frame, view=False, *, color='red', profile=None,
                            _return_candidates=False):
    """Return the ball center and apparent radius in image pixels."""
    if frame is None or frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError("frame must be a BGR image with three channels.")

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    if color == 'red':
        mask = cv2.inRange(hsv, np.array((0, 90, 45)), np.array((12, 255, 255)))
        mask |= cv2.inRange(hsv, np.array((168, 90, 45)), np.array((180, 255, 255)))
    elif color == 'yellow':
        # Relax S/V for shadows and pale yellow, but require a stronger yellow
        # core below so gray/white reflections alone cannot become a ball.
        mask = cv2.inRange(hsv, np.array((14, 45, 40)), np.array((42, 255, 255)))
        core = cv2.inRange(hsv, np.array((16, 90, 65)), np.array((40, 255, 255)))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    else:
        raise ValueError("color must be 'red' or 'yellow'.")
    if profile is not None:
        hue = float(profile['hue'])
        tolerance = float(profile['hue_tolerance'])
        s_min, v_min = float(profile['saturation_min']), float(profile['value_min'])
        r_min, r_max = float(profile['radius_min']), float(profile['radius_max'])
        if not (np.isfinite([hue, tolerance, s_min, v_min, r_min, r_max]).all()
                and 0 <= hue < 180 and 0 < tolerance <= 30
                and 0 <= s_min <= 255 and 0 <= v_min <= 255 and 0 < r_min < r_max):
            raise ValueError('Invalid ball appearance profile.')
        distance = np.abs(hsv[:, :, 0].astype(float) - hue)
        distance = np.minimum(distance, 180 - distance)
        mask = ((distance <= tolerance) & (hsv[:,:,1] >= s_min) & (hsv[:,:,2] >= v_min)).astype(np.uint8)*255
        core = mask.copy()
        # Remove thin color bridges/shadow streaks before closing holes. Scale
        # the elliptical kernel with the measured ball, not the frame size.
        size = max(3, min(15, int(round(r_min * .4)) | 1))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,
                               cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    image_area = frame.shape[0] * frame.shape[1]
    candidates = []
    for contour in contours:
        area = cv2.contourArea(contour)
        # A close real camera can make the ball cover more of the cropped ROI
        # than in the simulated full-frame image.
        if area < 8 or area > image_area * (0.10 if color == 'yellow' or profile is not None else 0.03):
            continue
        x0, y0, width, height = cv2.boundingRect(contour)
        if x0 == 0 or y0 == 0 or x0 + width >= frame.shape[1] or y0 + height >= frame.shape[0]:
            continue  # A clipped ball has an unreliable center.
        perimeter = cv2.arcLength(contour, True)
        if perimeter <= 0:
            continue
        circularity = 4 * np.pi * area / (perimeter * perimeter)
        if circularity < 0.45:
            continue
        (x, y), radius = cv2.minEnclosingCircle(contour)
        if profile is not None and not r_min <= radius <= r_max:
            continue
        if color == 'yellow' or profile is not None:
            aspect = min(width, height) / max(width, height)
            fill = area / (np.pi * radius * radius) if radius > 0 else 0
            if aspect < 0.55 or fill < 0.50:
                continue
            # Evaluate only the candidate's bounding box, not a full-frame
            # temporary mask for every contour. Fill holes left by highlights.
            local = np.zeros((height, width), dtype=np.uint8)
            shifted = contour - np.array([[[x0, y0]]], dtype=contour.dtype)
            cv2.drawContours(local, [shifted], -1, 255, cv2.FILLED)
            core_pixels = cv2.countNonZero(cv2.bitwise_and(core[y0:y0 + height, x0:x0 + width], local))
            if core_pixels < max(5, 0.08 * area):
                continue
        ellipse = None
        if profile is not None and len(contour) >= 5:
            # A ball near the image edge can appear elliptical. An enclosing
            # circle is pulled outward by a few noisy/shadow boundary pixels.
            fitted = cv2.fitEllipse(contour)
            (ex, ey), (minor, major), _ = fitted
            if min(minor, major) / max(minor, major) >= 0.65:
                x, y = ex, ey
                radius = (minor + major) / 4
                ellipse = fitted
        candidates.append((area * circularity, x, y, radius, ellipse))

    if profile is not None and profile.get('hough_fallback', False) and not candidates:
        # Opt-in geometric fallback, inspired by parallel_manipulator. Color
        # occupancy still gates Hough proposals; do not accept the first circle.
        gray = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (9, 9), 2)
        circles = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, dp=1.2,
                                  minDist=max(10, r_min), param1=102, param2=25,
                                  minRadius=max(2, int(r_min)), maxRadius=int(r_max))
        if circles is not None:
            for cx, cy, radius in circles[0]:
                # Never reconstruct a ball genuinely outside the image.
                if cx-radius < 1 or cy-radius < 1 or cx+radius >= frame.shape[1]-1 or cy+radius >= frame.shape[0]-1:
                    continue
                x0, y0 = int(cx-radius), int(cy-radius)
                x1, y1 = int(cx+radius)+1, int(cy+radius)+1
                yy, xx = np.ogrid[y0:y1, x0:x1]
                inner = (xx-cx)**2 + (yy-cy)**2 <= (radius*.8)**2
                occupancy = np.mean(core[y0:y1, x0:x1][inner] > 0)
                if occupancy < .70:
                    continue
                candidates.append((float(np.pi*radius**2*occupancy),float(cx),float(cy),float(radius),None))
    if _return_candidates:
        return candidates
    if not candidates:
        return None

    _, x, y, radius, ellipse = max(candidates, key=lambda candidate: candidate[0])
    center = (int(round(x)), int(round(y)))
    if view:
        if ellipse is not None:
            cv2.ellipse(frame, ellipse, (0, 255, 255), 2)
        else:
            cv2.circle(frame, center, max(2, int(round(radius))), (0, 255, 255), 2)
        cv2.circle(frame, center, 3, (255, 0, 255), -1)
    return center, float(radius)


def detect_ball(frame, view=False):
    """Return only the detected ball center as an image pixel pair."""
    measurement = detect_ball_measurement(frame, view=view)
    return None if measurement is None else measurement[0]


def track_objects(frame, view=False):
    """Keep the former two-item API; plate position is no longer estimated."""
    return None, detect_ball(frame, view=view)
