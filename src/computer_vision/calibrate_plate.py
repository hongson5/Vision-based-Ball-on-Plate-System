"""Interactive plate marker registration. Camera only; never opens motor serial.

Hold the plate at the SAME pose used for the existing homography. This derives
marker coordinates from that calibration; it does not measure metric geometry
or fix an inaccurate old calibration. Press S to save, Q/Esc to cancel.
"""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from .plate_tracking import PlateTracker
from .camera_reader import DEFAULT_CAMERA


def register_markers(calibration,corners,ids,required_ids=(0,1)):
    h=np.asarray(calibration['pixel_to_world'],dtype=float)
    if h.shape!=(3,3)or not np.isfinite(h).all()or abs(np.linalg.det(h))<1e-15:
        raise ValueError('Invalid existing pixel_to_world calibration')
    detected={}
    if ids is not None:
        for corner,raw in zip(corners,np.asarray(ids).reshape(-1)):
            key=int(raw)
            if key in detected:raise ValueError('Duplicate ArUco ID')
            detected[key]=np.asarray(corner,dtype=float).reshape(4,2)
    missing=set(required_ids)-set(detected)
    if missing:raise ValueError('Missing marker IDs: '+str(sorted(missing)))
    markers={}
    for key in required_ids:
        p=detected[key]
        if not np.isfinite(p).all():raise ValueError('Invalid marker corners')
        homogeneous=np.column_stack((p,np.ones(4)))@h.T
        if np.any(np.abs(homogeneous[:,2])<1e-10):raise ValueError('Marker projects to infinity')
        world=homogeneous[:,:2]/homogeneous[:,2,None]
        if abs(cv2.contourArea(world.astype(np.float32)))<1e-8:raise ValueError('Degenerate marker geometry')
        markers[str(key)]=world.tolist()
    result=json.loads(json.dumps(calibration))
    result['plate_tracking']={'dictionary':'DICT_4X4_50','min_markers':len(required_ids),
                              'max_reprojection_px':3.0,'markers':markers}
    result['plate_tracking_registration']={'method':'existing_homography_at_same_plate_pose',
        'status':'provisional: inherits original calibration accuracy; verify marker dimensions and axis orientation',
        'registration_pixel_corners':{str(k):detected[k].tolist()for k in required_ids}}
    return result


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base',default='camera_calibration_provisional.json')
    p.add_argument('--output',default='camera_calibration_tracked.json')
    p.add_argument('--camera',default=DEFAULT_CAMERA,help='Camera device path or numeric index; defaults to the same EMEET camera as main')
    p.add_argument('--ids',nargs='+',type=int,default=[0,1])
    args=p.parse_args(argv)
    if len(args.ids)<2 or len(set(args.ids))!=len(args.ids)or any(i<0 or i>=50 for i in args.ids):p.error('Use at least two unique IDs0..49')
    output=Path(args.output)
    if output.exists():p.error('Output already exists; choose another --output to preserve calibration')
    with Path(args.base).open()as f:base=json.load(f)
    width,height=map(int,base['frame_size'])
    aruco=getattr(cv2,'aruco',None)
    if aruco is None:raise RuntimeError('OpenCV ArUco unavailable')
    dictionary=aruco.getPredefinedDictionary(aruco.DICT_4X4_50)
    detector=aruco.ArucoDetector(dictionary)
    device=int(args.camera)if args.camera.isdecimal()else args.camera
    print('Calibration camera:',device,flush=True)
    capture=cv2.VideoCapture(device)
    capture.set(cv2.CAP_PROP_FOURCC,cv2.VideoWriter_fourcc(*'MJPG'))
    selected=[None]
    def click(event,x,y,flags,param):
        if event==cv2.EVENT_LBUTTONDOWN:selected[0]=(x,y)
    window='Register plate markers - SAME calibration pose - S save / Q cancel'
    try:
        if not capture.isOpened():raise RuntimeError('Cannot open camera')
        capture.set(cv2.CAP_PROP_FRAME_WIDTH,width);capture.set(cv2.CAP_PROP_FRAME_HEIGHT,height)
        cv2.namedWindow(window);cv2.setMouseCallback(window,click)
        print('Camera only. Keep motor power off; hold plate at original calibrated pose.')
        print('Mount markers0/1 on plate. Click optional target point. S saves; Q cancels.')
        while True:
            ok,image=capture.read()
            if not ok:raise RuntimeError('Camera read failed')
            if (image.shape[1],image.shape[0])!=(width,height):raise ValueError('Camera resolution does not match base calibration')
            corners,ids,_=detector.detectMarkers(image)
            candidate=None
            try:
                candidate=register_markers(base,corners,ids,tuple(args.ids))
                tracker=PlateTracker(candidate['plate_tracking'])
                if tracker.from_detections(corners,ids)is None:raise ValueError('Invalid marker geometry')
                message='READY: keep plate fixed, S saves; click to change target'
            except ValueError as error:
                candidate=None;message=str(error)
            if ids is not None:aruco.drawDetectedMarkers(image,corners,ids)
            if selected[0]is not None:cv2.drawMarker(image,selected[0],(255,0,0),cv2.MARKER_CROSS,24,2)
            cv2.putText(image,message,(15,30),cv2.FONT_HERSHEY_SIMPLEX,.55,(0,180,0)if candidate else(0,0,255),2)
            cv2.imshow(window,image);key=cv2.waitKey(1)&0xff
            if key in(27,ord('q'))or cv2.getWindowProperty(window,cv2.WND_PROP_VISIBLE)<1:break
            if key==ord('s'):
                if candidate is None:
                    print('Not saved: all required markers must be visible');continue
                if selected[0]is not None:
                    point=np.asarray([[selected[0]]],dtype=float)
                    candidate['target_world_xy']=cv2.perspectiveTransform(point,np.asarray(base['pixel_to_world'],dtype=float))[0,0].tolist()
                    candidate['target_pixel']=list(selected[0]);candidate['target_source']='clicked during plate registration'
                # Full image needed so a narrow old ball ROI cannot hide markers.
                candidate.pop('roi',None)
                with output.open('x')as f:json.dump(candidate,f,indent=2);f.write('\n')
                print('Saved:',output)
                print('Preview: conda run -n ball_plate --no-capture-output python main.py --calibration '+str(output)+' --track-plate --ball-color yellow')
                break
    finally:
        capture.release();cv2.destroyAllWindows()

if __name__=='__main__':main()
