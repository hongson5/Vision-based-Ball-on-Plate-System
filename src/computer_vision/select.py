"""Select camera ROI, target and ball appearance; never opens motor serial."""
import argparse
import copy
import json
from pathlib import Path
import cv2
import numpy as np
from .camera_reader import CameraReader


def profile_from_selection(image, roi):
    x, y, w, h = map(int, roi)
    if w < 8 or h < 8 or x < 0 or y < 0 or x+w > image.shape[1] or y+h > image.shape[0]:
        raise ValueError('Select a tight rectangle enclosing the whole ball (at least 8 pixels).')
    if min(w, h) / max(w, h) < 0.65:
        raise ValueError('Selection must enclose a round ball, not a long rectangle.')
    hsv = cv2.cvtColor(image[y:y+h, x:x+w], cv2.COLOR_BGR2HSV)
    yy, xx = np.ogrid[:h, :w]
    interior = ((xx-(w-1)/2)/(w*.32))**2 + ((yy-(h-1)/2)/(h*.32))**2 <= 1
    pixels = hsv[interior & (hsv[:,:,1] >= 60) & (hsv[:,:,2] >= 45)]
    if len(pixels) < 20:
        raise ValueError('Not enough colored ball pixels; avoid white glare and select again.')
    # Circular hue mean handles wraparound at red hue 0/179.
    radians = pixels[:,0].astype(float)*2*np.pi/180
    vector = np.mean(np.exp(1j*radians))
    if abs(vector) < .85:
        raise ValueError('Selection contains mixed colors; select the ball more tightly.')
    hue = float(np.angle(vector)*180/(2*np.pi) % 180)
    radius = (w+h)/4
    return {'hue': hue, 'hue_tolerance': 12.0,
            'saturation_min': int(max(45, np.percentile(pixels[:,1],10)*.55)),
            'value_min': int(max(35, np.percentile(pixels[:,2],10)*.5)),
            'radius_min': radius*.65, 'radius_max': radius*1.45,
            'selection': [x,y,w,h], 'status': 'user-selected appearance; not tracking validation'}


def project_target(pixel, matrix):
    matrix = np.asarray(matrix, dtype=float)
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all() or abs(np.linalg.det(matrix)) < 1e-15:
        raise ValueError('Invalid calibration homography.')
    point = matrix @ np.array([pixel[0], pixel[1], 1.0])
    if abs(point[2]) < 1e-12:
        raise ValueError('Target projects to infinity.')
    return (point[:2] / point[2]).tolist()



def select_roi(image, data):
    window = 'Select ROI - Enter/Space confirms, Esc cancels'
    roi = tuple(int(v) for v in cv2.selectROI(window, image, showCrosshair=True, fromCenter=False))
    cv2.destroyWindow(window)
    if not roi[2] or not roi[3]:
        return False
    data['roi'] = list(roi)
    old_target = data.get('target_pixel')
    if old_target and not inside(old_target, roi):
        print('Warning: saved target is outside ROI; select target again.', flush=True)
    return True


def inside(point, roi):
    x, y, w, h = roi
    return x <= point[0] < x+w and y <= point[1] < y+h


def select_target(image, data):
    window = 'Select target - Click, Enter/Space confirms, Esc cancels'
    selected = []
    def click(event, x, y, flags, userdata):
        if event == cv2.EVENT_LBUTTONDOWN:
            selected[:] = [(x, y)]
    cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(window, click)
    try:
        while True:
            display = image.copy()
            roi = data.get('roi')
            if roi is not None:
                x,y,w,h=roi
                cv2.rectangle(display,(x,y),(x+w-1,y+h-1),(0,180,0),2)
            if selected:
                cv2.drawMarker(display,selected[0],(0,0,255),cv2.MARKER_CROSS,22,2)
            cv2.imshow(window,display)
            key=cv2.waitKey(20)&0xff
            if key == 27 or cv2.getWindowProperty(window,cv2.WND_PROP_VISIBLE)<1:
                return False
            if key in (10,13,32) and selected:
                if roi is not None and not inside(selected[0],roi):
                    print('Target must be inside ROI.',flush=True)
                    continue
                data['target_world_xy']=project_target(selected[0],data['pixel_to_world'])
                data['target_pixel']=list(selected[0])
                data['target_source']='user-selected point on actual camera frame'
                return True
    finally:
        cv2.destroyWindow(window)


def select_ball(image, data):
    window='Select BALL only - Enter confirms, Esc cancels'
    try:
        while True:
            roi=cv2.selectROI(window,image,showCrosshair=True,fromCenter=False)
            if not roi[2] or not roi[3]:
                return False
            try:
                profile=profile_from_selection(image,roi)
            except ValueError as error:
                print(error,flush=True)
                continue
            data['ball_profile']=profile
            return True
    finally:
        cv2.destroyWindow(window)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--calibration',type=Path,required=True)
    parser.add_argument('--mode',choices=('roi','target','ball','all'),default='all')
    parser.add_argument('--fps',type=float,default=60.)
    args=parser.parse_args(argv)
    data=json.loads(args.calibration.read_text(encoding='utf-8'))
    updated=copy.deepcopy(data)
    width,height=data['frame_size']
    try:
        with CameraReader(width=width,height=height,fps=args.fps) as camera:
            for _ in range(8):
                image=camera.read().image
        if image.shape[:2] != (height,width):
            raise ValueError('Camera resolution does not match calibration.')
        steps=('roi','target','ball') if args.mode=='all' else (args.mode,)
        selectors={'roi':select_roi,'target':select_target,'ball':select_ball}
        print('CAMERA ONLY. Select ROI, target and/or ball; Esc cancels without saving.',flush=True)
        for step in steps:
            print('Selection:',step,flush=True)
            if not selectors[step](image,updated):
                print('Cancelled; calibration unchanged.',flush=True)
                return 0
        args.calibration.write_text(json.dumps(updated,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        print('Saved selections:',', '.join(steps),'to',args.calibration,flush=True)
        return 0
    finally:
        cv2.destroyAllWindows()


if __name__=='__main__':
    raise SystemExit(main())
