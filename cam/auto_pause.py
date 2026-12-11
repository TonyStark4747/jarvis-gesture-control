"""
Face detection and auto-pause module
"""

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import subprocess
from config import Config

class AutoPause:
    def __init__(self):
        self.FaceDetector = mp.tasks.vision.FaceDetector
        self.FaceDetectorOptions = mp.tasks.vision.FaceDetectorOptions
        self.BaseOptions = mp.tasks.BaseOptions
        self.VisionRunningMode = mp.tasks.vision.RunningMode
        
        options = self.FaceDetectorOptions(
            base_options=self.BaseOptions(model_asset_path=Config.FACE_MODEL_PATH),
            running_mode=self.VisionRunningMode.VIDEO,
            min_detection_confidence=Config.FACE_DETECTION_CONFIDENCE
        )
        
        try:
            self.detector = self.FaceDetector.create_from_options(options)
            print("✓ Face detector initialized")
        except:
            print("Downloading face model...")
            import urllib.request
            urllib.request.urlretrieve(Config.FACE_MODEL_URL, Config.FACE_MODEL_PATH)
            self.detector = self.FaceDetector.create_from_options(options)
            print("✓ Face model ready")
        
        self.enabled = True
        self.face_not_detected_frames = 0
        self.media_paused_by_system = False
        self.last_face_detected = False
    
    def detect_face(self, frame, timestamp_ms):
        """Detect if face is present in frame"""
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        result = self.detector.detect_for_video(mp_image, timestamp_ms)
        return len(result.detections) > 0
    
    def handle(self, face_detected, annotated_frame):
        """Handle auto-pause logic"""
        if not self.enabled:
            return annotated_frame
        
        if face_detected:
            self.face_not_detected_frames = 0
            
            if self.media_paused_by_system:
                subprocess.run(["playerctl", "play"], 
                             check=False, stderr=subprocess.DEVNULL)
                print("→ AUTO-RESUME")
                self.media_paused_by_system = False
            
            cv2.putText(annotated_frame, "Watching [OK]",
                       (annotated_frame.shape[1] - 180, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        else:
            self.face_not_detected_frames += 1
            remaining = Config.FACE_ABSENCE_THRESHOLD - self.face_not_detected_frames
            
            cv2.putText(annotated_frame, f"Not watching! {remaining}",
                       (annotated_frame.shape[1] - 280, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)
            
            if (self.face_not_detected_frames >= Config.FACE_ABSENCE_THRESHOLD 
                and not self.media_paused_by_system):
                subprocess.run(["playerctl", "pause"], 
                             check=False, stderr=subprocess.DEVNULL)
                print("→ AUTO-PAUSE")
                self.media_paused_by_system = True
        
        return annotated_frame
    
    def toggle(self):
        """Toggle auto-pause on/off"""
        self.enabled = not self.enabled
        status = "ENABLED" if self.enabled else "DISABLED"
        print(f"→ Auto-Pause {status}")
        
        if not self.enabled and self.media_paused_by_system:
            subprocess.run(["playerctl", "play"], 
                         check=False, stderr=subprocess.DEVNULL)
            self.media_paused_by_system = False
            self.face_not_detected_frames = 0
        
        return self.enabled

