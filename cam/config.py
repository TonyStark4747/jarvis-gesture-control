"""
Configuration file for Jarvis system
All settings and constants in one place
"""

class Config:
    # Camera settings
    CAMERA_INDEX = 0
    FRAME_WIDTH = 640
    FRAME_HEIGHT = 480
    CAMERA_FPS = 30
    
    # Hand detection settings
    HAND_DETECTION_CONFIDENCE = 0.7
    HAND_PRESENCE_CONFIDENCE = 0.7
    HAND_TRACKING_CONFIDENCE = 0.5
    MAX_HANDS = 2
    
    # Face detection settings
    FACE_DETECTION_CONFIDENCE = 0.3
    FACE_CHECK_INTERVAL = 3
    FACE_ABSENCE_THRESHOLD = 60
    
    # Gesture recognition settings
    THUMB_ANGLE_THRESHOLD = 130
    FINGER_ANGLE_THRESHOLD = 140
    GESTURE_STABILITY_THRESHOLD = 3
    COMMAND_COOLDOWN = 60
    
    # Volume control settings
    VOLUME_CHANGE_THRESHOLD = 0.01
    VOLUME_STEP = 2
    
    # Model paths
    HAND_MODEL_PATH = 'hand_landmarker.task'
    FACE_MODEL_PATH = 'blaze_face_short_range.tflite'
    
    # Model download URLs
    HAND_MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
    FACE_MODEL_URL = "https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite"
