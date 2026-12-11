"""
Hand gesture recognition module
Handles MediaPipe hand detection and gesture classification
"""

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import math
from config import Config

class GestureRecognizer:
    def __init__(self):
        self.BaseOptions = mp.tasks.BaseOptions
        self.HandLandmarker = mp.tasks.vision.HandLandmarker
        self.HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
        self.VisionRunningMode = mp.tasks.vision.RunningMode
        
        self.HAND_CONNECTIONS = [
            (0, 1), (1, 2), (2, 3), (3, 4),
            (0, 5), (5, 6), (6, 7), (7, 8),
            (0, 9), (9, 10), (10, 11), (11, 12),
            (0, 13), (13, 14), (14, 15), (15, 16),
            (0, 17), (17, 18), (18, 19), (19, 20),
            (5, 9), (9, 13), (13, 17)
        ]
        
        options = self.HandLandmarkerOptions(
            base_options=self.BaseOptions(model_asset_path=Config.HAND_MODEL_PATH),
            running_mode=self.VisionRunningMode.VIDEO,
            num_hands=Config.MAX_HANDS,
            min_hand_detection_confidence=Config.HAND_DETECTION_CONFIDENCE,
            min_hand_presence_confidence=Config.HAND_PRESENCE_CONFIDENCE,
            min_tracking_confidence=Config.HAND_TRACKING_CONFIDENCE
        )
        
        try:
            self.detector = self.HandLandmarker.create_from_options(options)
            print("✓ Hand detector initialized")
        except:
            print("Downloading hand model...")
            import urllib.request
            urllib.request.urlretrieve(Config.HAND_MODEL_URL, Config.HAND_MODEL_PATH)
            self.detector = self.HandLandmarker.create_from_options(options)
            print("✓ Hand model ready")
    
    def calculate_angle(self, p1, p2, p3):
        """Calculate angle between three points"""
        v1 = (p1.x - p2.x, p1.y - p2.y)
        v2 = (p3.x - p2.x, p3.y - p2.y)
        
        dot = v1[0] * v2[0] + v1[1] * v2[1]
        mag1 = math.sqrt(v1[0]**2 + v1[1]**2)
        mag2 = math.sqrt(v2[0]**2 + v2[1]**2)
        
        if mag1 == 0 or mag2 == 0:
            return 0
        
        cos_angle = dot / (mag1 * mag2)
        cos_angle = max(-1, min(1, cos_angle))
        return math.degrees(math.acos(cos_angle))
    
    def fingers_up(self, hand_landmarks):
        """Detect which fingers are extended"""
        fingers = []
        
        # Thumb
        thumb_angle = self.calculate_angle(
            hand_landmarks[2], hand_landmarks[3], hand_landmarks[4]
        )
        fingers.append(1 if thumb_angle > Config.THUMB_ANGLE_THRESHOLD else 0)
        
        # Other fingers
        finger_tips = [8, 12, 16, 20]
        finger_pips = [6, 10, 14, 18]
        finger_mcps = [5, 9, 13, 17]
        
        for tip, pip, mcp in zip(finger_tips, finger_pips, finger_mcps):
            angle = self.calculate_angle(
                hand_landmarks[mcp], hand_landmarks[pip], hand_landmarks[tip]
            )
            fingers.append(1 if angle > Config.FINGER_ANGLE_THRESHOLD else 0)
        
        return fingers
    
    def recognize_gesture(self, hand_landmarks):
        """Classify gesture based on finger positions"""
        fingers = self.fingers_up(hand_landmarks)
        count = sum(fingers)
        
        if count == 0:
            return "Fist"
        elif count == 1:
            if fingers[1] == 1:
                return "Pointing"
            elif fingers[0] == 1:
                return "Thumbs Up"
            return "One"
        elif count == 2:
            if fingers[1] == 1 and fingers[2] == 1:
                return "Peace"
            return "Two"
        elif count == 3:
            return "Three"
        elif count == 4:
            return "Four"
        elif count == 5:
            return "Palm"
        return "Unknown"
    
    def detect(self, frame, timestamp_ms):
        """Detect hands and recognize gestures in frame"""
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        
        result = self.detector.detect_for_video(mp_image, timestamp_ms)
        
        hands_data = []
        if result.hand_landmarks:
            for idx, landmarks in enumerate(result.hand_landmarks):
                handedness_raw = result.handedness[idx][0].category_name
                handedness = "Right" if handedness_raw == "Left" else "Left"
                gesture = self.recognize_gesture(landmarks)
                confidence = result.handedness[idx][0].score
                
                hands_data.append({
                    'landmarks': landmarks,
                    'handedness': handedness,
                    'gesture': gesture,
                    'confidence': confidence
                })
        
        return hands_data
    
    def draw_landmarks(self, image, landmarks):
        """Draw hand landmarks on image"""
        h, w, _ = image.shape
        
        for connection in self.HAND_CONNECTIONS:
            start_idx, end_idx = connection
            start = landmarks[start_idx]
            end = landmarks[end_idx]
            
            start_point = (int(start.x * w), int(start.y * h))
            end_point = (int(end.x * w), int(end.y * h))
            
            cv2.line(image, start_point, end_point, (0, 255, 0), 2)
        
        for landmark in landmarks:
            x = int(landmark.x * w)
            y = int(landmark.y * h)
            cv2.circle(image, (x, y), 5, (255, 0, 255), -1)
            cv2.circle(image, (x, y), 7, (255, 255, 255), 1)
        
        return image

