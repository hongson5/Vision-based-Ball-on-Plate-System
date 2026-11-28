"""Per-frame planar ArUco registration; no stale homography fallback.

Config: dictionary='DICT_4X4_50', markers={'0': [[x,y], ... four corners]}
Marker corner world points must follow OpenCV detected corner order (TL,TR,BR,BL
as seen in the marker's canonical printed orientation), measured in metres in
exactly the same plate coordinate system as target/IK calibration.
"""
import numpy as np
import cv2

class PlateTracker:
    def __init__(self, config):
        self.config=config
        self.min_markers=int(config.get('min_markers',2))
        self.max_error=float(config.get('max_reprojection_px',3.0))
        if self.min_markers<1 or not np.isfinite(self.max_error)or self.max_error<=0:
            raise ValueError('Invalid plate tracker thresholds')
        self.markers={}
        for key,points in config.get('markers',{}).items():
            marker_id=int(key);p=np.asarray(points,dtype=float)
            if marker_id<0 or p.shape!=(4,2)or not np.isfinite(p).all():raise ValueError('Each marker needs four finite world XY corners')
            if abs(cv2.contourArea(p.astype(np.float32)))<1e-8:raise ValueError('Degenerate marker geometry')
            self.markers[marker_id]=p
        if len(self.markers)<self.min_markers:raise ValueError('Not enough measured marker geometries')
        aruco=getattr(cv2,'aruco',None)
        if aruco is None:raise RuntimeError('ArUco requires OpenCV contrib; install opencv-contrib-python in the project environment')
        name=config.get('dictionary','DICT_4X4_50')
        if not name.startswith('DICT_')or not hasattr(aruco,name):raise ValueError('Unknown ArUco dictionary')
        self.dictionary=aruco.getPredefinedDictionary(getattr(aruco,name))
        params=aruco.DetectorParameters()if hasattr(aruco,'DetectorParameters')else aruco.DetectorParameters_create()
        self.detector=aruco.ArucoDetector(self.dictionary,params)if hasattr(aruco,'ArucoDetector')else None
        self.params=params;self.last_status='waiting for plate markers'
    def update(self,image,pixel_offset=(0,0)):
        if self.detector is not None:corners,ids,_=self.detector.detectMarkers(image)
        else:corners,ids,_=cv2.aruco.detectMarkers(image,self.dictionary,parameters=self.params)
        return self.from_detections(corners,ids,pixel_offset)
    def from_detections(self,corners,ids,pixel_offset=(0,0)):
        self.last_status='plate markers missing'
        if ids is None:return None
        world=[];pixels=[];seen=set()
        offset=np.asarray(pixel_offset,dtype=float)
        for corner,raw in zip(corners,np.asarray(ids).reshape(-1)):
            key=int(raw)
            if key not in self.markers:continue
            if key in seen:
                self.last_status='duplicate plate marker ID';return None
            seen.add(key);p=np.asarray(corner,dtype=float).reshape(4,2)+offset
            if not np.isfinite(p).all():return None
            pixels.extend(p);world.extend(self.markers[key])
        if len(seen)<self.min_markers:return None
        pixels=np.asarray(pixels,dtype=float);world=np.asarray(world,dtype=float)
        if abs(cv2.contourArea(cv2.convexHull(pixels.astype(np.float32))))<100:return None
        # Fit all configured visible corners; rejecting inconsistent geometry is
        # preferable to retaining a single accidental RANSAC marker in control.
        projection,_=cv2.findHomography(world,pixels,0)
        if projection is None or not np.isfinite(projection).all():return None
        projected=cv2.perspectiveTransform(world.reshape(1,-1,2),projection)[0]
        error=np.linalg.norm(projected-pixels,axis=1)
        if max(error)>self.max_error:
            self.last_status='plate marker reprojection error';return None
        try:inverse=np.linalg.inv(projection)
        except np.linalg.LinAlgError:return None
        if not np.isfinite(inverse).all()or abs(inverse[2,2])<1e-12:return None
        self.last_status=f'plate tracked: {len(seen)} markers, max error {max(error):.2f}px'
        return inverse/inverse[2,2]
