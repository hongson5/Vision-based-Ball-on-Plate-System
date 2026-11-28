"""Select a tight ball rectangle and save a color/size profile; no motor I/O."""
import argparse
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


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--calibration',type=Path,required=True)
    args=p.parse_args()
    data=json.loads(args.calibration.read_text())
    width,height=data['frame_size']
    try:
        with CameraReader(width=width,height=height) as camera:
            for _ in range(8): image=camera.read().image
        if image.shape[:2] != (height,width): raise ValueError('Camera resolution mismatch.')
        print('Select ONLY the whole ball with a tight rectangle. Enter confirms; Esc cancels. No motors.',flush=True)
        while True:
            roi=cv2.selectROI('Select BALL only - Enter confirm, Esc cancel',image,showCrosshair=True,fromCenter=False)
            if not roi[2] or not roi[3]:
                print('Cancelled; calibration unchanged.',flush=True);return
            try: profile=profile_from_selection(image,roi)
            except ValueError as error:
                print(error,flush=True);continue
            data['ball_profile']=profile
            args.calibration.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
            print('Saved ball profile:',profile,flush=True)
            return
    finally: cv2.destroyAllWindows()


if __name__=='__main__':main()
