
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import time
import subprocess
from collections import deque
import math

class GestureControl:
    def __init__(self):
        # Initialize MediaPipe Hands
        self.BaseOptions = mp.tasks.BaseOptions
        self.HandLandmarker = mp.tasks.vision.HandLandmarker
        self.HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
        self.VisionRunningMode = mp.tasks.vision.RunningMode

        # Hand connections for drawing
        self.HAND_CONNECTIONS = [
            (0, 1), (1, 2), (2, 3), (3, 4),  # Thumb
            (0, 5), (5, 6), (6, 7), (7, 8),  # Index
            (0, 9), (9, 10), (10, 11), (11, 12),  # Middle
            (0, 13), (13, 14), (14, 15), (15, 16),  # Ring
            (0, 17), (17, 18), (18, 19), (19, 20),  # Pinky
            (5, 9), (9, 13), (13, 17)  # Palm
        ]

        # Create hand landmarker
        options = self.HandLandmarkerOptions(
            base_options=self.BaseOptions(model_asset_path='hand_landmarker.task'),
            running_mode=self.VisionRunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.7,
            min_hand_presence_confidence=0.7,
            min_tracking_confidence=0.5
        )

        try:
            self.detector = self.HandLandmarker.create_from_options(options)
            print("✓ Hand detector initialized")
        except Exception as e:
            print(f"Model not found. Downloading...")
            import urllib.request
            url = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
            urllib.request.urlretrieve(url, "hand_landmarker.task")
            print("✓ Model downloaded")
            self.detector = self.HandLandmarker.create_from_options(options)

        self.cap = None
        self.frame_counter = 0

        # Detection control - ACTIVE BY DEFAULT
        self.detection_active = True  # Changed from False to True
        self.l_shape_counter = 0
        self.l_shape_toggle_threshold = 30  # Hold for 1 second
        self.toggle_cooldown = 0
        self.TOGGLE_COOLDOWN_FRAMES = 60

    def start_camera(self, camera_index=0):
        """Start webcam"""
        self.cap = cv2.VideoCapture(camera_index)
        if not self.cap.isOpened():
            raise RuntimeError("Cannot open camera")

        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        print(f"✓ Camera: {int(self.cap.get(3))}x{int(self.cap.get(4))}")

    def draw_landmarks(self, image, hand_landmarks):
        """Draw hand skeleton"""
        h, w, _ = image.shape

        # Draw connections
        for connection in self.HAND_CONNECTIONS:
            start_idx, end_idx = connection
            start = hand_landmarks[start_idx]
            end = hand_landmarks[end_idx]
            start_point = (int(start.x * w), int(start.y * h))
            end_point = (int(end.x * w), int(end.y * h))
            cv2.line(image, start_point, end_point, (0, 255, 0), 2)

        # Draw landmarks
        for landmark in hand_landmarks:
            x = int(landmark.x * w)
            y = int(landmark.y * h)
            cv2.circle(image, (x, y), 5, (255, 0, 255), -1)
            cv2.circle(image, (x, y), 7, (255, 255, 255), 1)

        return image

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
        angle = math.degrees(math.acos(cos_angle))

        return angle

    def calculate_distance(self, p1, p2):
        """Calculate distance between points"""
        return math.sqrt((p1.x - p2.x)**2 + (p1.y - p2.y)**2)

    def fingers_up(self, hand_landmarks):
        """Detect which fingers are extended"""
        fingers = []

        # Thumb
        thumb_angle = self.calculate_angle(
            hand_landmarks[2],
            hand_landmarks[3],
            hand_landmarks[4]
        )
        fingers.append(1 if thumb_angle > 140 else 0)

        # Other fingers
        finger_tips = [8, 12, 16, 20]
        finger_pips = [6, 10, 14, 18]
        finger_mcps = [5, 9, 13, 17]

        for tip, pip, mcp in zip(finger_tips, finger_pips, finger_mcps):
            angle = self.calculate_angle(
                hand_landmarks[mcp],
                hand_landmarks[pip],
                hand_landmarks[tip]
            )
            fingers.append(1 if angle > 150 else 0)

        return fingers

    def is_fist(self, hand_landmarks, fingers):
        """Check if it's a fist"""
        if sum(fingers) != 0:
            return False

        wrist = hand_landmarks[0]
        fingertips = [hand_landmarks[i] for i in [4, 8, 12, 16, 20]]
        distances = [self.calculate_distance(wrist, tip) for tip in fingertips]
        avg_distance = sum(distances) / len(distances)

        return avg_distance < 0.25

    def is_palm(self, hand_landmarks, fingers):
        """
        Strict palm detection:
        - All 5 fingers extended
        - Fingers spread apart
        - Not holding objects
        """
        # Must have all 5 fingers up
        if sum(fingers) != 5:
            return False

        # Check finger spread
        index_tip = hand_landmarks[8]
        middle_tip = hand_landmarks[12]
        ring_tip = hand_landmarks[16]
        pinky_tip = hand_landmarks[20]

        dist_index_middle = self.calculate_distance(index_tip, middle_tip)
        dist_middle_ring = self.calculate_distance(middle_tip, ring_tip)
        dist_ring_pinky = self.calculate_distance(ring_tip, pinky_tip)

        avg_spread = (dist_index_middle + dist_middle_ring + dist_ring_pinky) / 3

        # Fingers must be spread (not clustered like holding object)
        if avg_spread < 0.04:
            return False

        return True

    def recognize_gesture(self, hand_landmarks):
        """Recognize gesture - detects all possible gestures"""
        fingers = self.fingers_up(hand_landmarks)
        fingers_count = sum(fingers)

        # Fist
        if self.is_fist(hand_landmarks, fingers):
            return "Fist"

        # Single finger
        if fingers_count == 1:
            if fingers[1] == 1:
                return "Pointing"
            elif fingers[0] == 1:
                return "Thumbs Up"
            elif fingers[2] == 1:
                return "Middle Finger"
            elif fingers[3] == 1:
                return "Ring Finger"
            elif fingers[4] == 1:
                return "Pinky"
            return "One"

        # Two fingers
        elif fingers_count == 2:
            if fingers[1] == 1 and fingers[2] == 1:
                return "Peace"
            elif fingers[0] == 1 and fingers[1] == 1:
                return "L-shape"
            elif fingers[0] == 1 and fingers[4] == 1:
                return "Call Me"
            return "Two"

        # Three fingers
        elif fingers_count == 3:
            if fingers[1] == 1 and fingers[2] == 1 and fingers[3] == 1:
                return "Three"
            return "Three"

        # Four fingers
        elif fingers_count == 4:
            return "Four"

        # Five fingers - strict palm check
        elif fingers_count == 5:
            if self.is_palm(hand_landmarks, fingers):
                return "Palm"
            else:
                return "Five (not palm)"

        return "Unknown"

    def process_frame(self, frame):
        """Process frame and detect all gestures"""
        self.frame_counter += 1

        # Convert BGR to RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        # Detect hands
        timestamp_ms = int(self.frame_counter * 33)
        detection_result = self.detector.detect_for_video(mp_image, timestamp_ms)

        detected_gestures = []
        annotated_frame = frame.copy()

        # Draw border based on detection state
        border_color = (0, 255, 0) if self.detection_active else (0, 0, 255)
        h, w = frame.shape[:2]
        cv2.rectangle(annotated_frame, (0, 0), (w, h), border_color, 5)

        # Process detected hands
        if detection_result.hand_landmarks:
            for idx, hand_landmarks in enumerate(detection_result.hand_landmarks):
                # Draw landmarks
                annotated_frame = self.draw_landmarks(annotated_frame, hand_landmarks)

                # Get handedness
                handedness_raw = detection_result.handedness[idx][0].category_name
                handedness = "Right" if handedness_raw == "Left" else "Left"

                # Recognize gesture
                gesture = self.recognize_gesture(hand_landmarks)
                detected_gestures.append(gesture)

                confidence = detection_result.handedness[idx][0].score

                # Display info
                y_offset = 30 + idx * 40
                cv2.putText(
                    annotated_frame,
                    f"{handedness}: {gesture} ({confidence:.2f})",
                    (10, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2
                )

        return annotated_frame, detected_gestures

    def handle_toggle(self, gestures):
        """Handle L-shape toggle"""
        # Decrement cooldown
        if self.toggle_cooldown > 0:
            self.toggle_cooldown -= 1
            return

        # Check for L-shape gesture
        if "L-shape" in gestures:
            self.l_shape_counter += 1

            # If held for required frames, toggle
            if self.l_shape_counter >= self.l_shape_toggle_threshold:
                self.detection_active = not self.detection_active
                status = "ACTIVE" if self.detection_active else "PAUSED"
                print(f"\n{'='*50}")
                print(f"  DETECTION {status}")
                print(f"{'='*50}\n")

                # Reset and enter cooldown
                self.l_shape_counter = 0
                self.toggle_cooldown = self.TOGGLE_COOLDOWN_FRAMES
        else:
            self.l_shape_counter = 0

    def run(self):
        """Main loop"""
        if self.cap is None:
            self.start_camera()

        print("\n" + "="*60)
        print("  Gesture Control - Play/Pause Only")
        print("="*60)
        print("\nControls:")
        print("  🖐️  PALM → Play/Pause (only command that executes)")
        print("  🤞 L-SHAPE (hold 1 sec) → Toggle ON/OFF")
        print("  'q' key → Quit")
        print("\nAll gestures detected and displayed:")
        print("  Fist, Thumbs Up, Pointing, Peace, Three, Four, Palm, L-shape")
        print("\nBut ONLY Palm triggers Play/Pause command!")
        print("\nStatus: DETECTION ACTIVE by default")
        print("="*60 + "\n")

        fps_start_time = time.time()
        fps_counter = 0
        fps = 0

        # Gesture detection settings
        gesture_history = deque(maxlen=10)
        frames_since_last_command = 0
        COMMAND_COOLDOWN = 45  # 1.5 seconds
        STABILITY_THRESHOLD = 7  # 7 out of 10 frames

        try:
            while True:
                success, frame = self.cap.read()
                if not success:
                    print("Failed to grab frame")
                    break

                frame = cv2.flip(frame, 1)
                annotated_frame, gestures = self.process_frame(frame)

                # FPS calculation
                fps_counter += 1
                if time.time() - fps_start_time > 1:
                    fps = fps_counter
                    fps_counter = 0
                    fps_start_time = time.time()

                h_frame, w_frame = annotated_frame.shape[:2]

                cv2.putText(
                    annotated_frame,
                    f"FPS: {fps}",
                    (10, h_frame - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 255),
                    2
                )

                # Status text
                status_text = "ACTIVE" if self.detection_active else "PAUSED"
                status_color = (0, 255, 0) if self.detection_active else (0, 0, 255)
                cv2.putText(
                    annotated_frame,
                    f"Status: {status_text}",
                    (w_frame - 200, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    status_color,
                    2
                )

                # L-shape toggle progress
                if self.l_shape_counter > 0:
                    progress = int((self.l_shape_counter / self.l_shape_toggle_threshold) * 100)
                    cv2.putText(
                        annotated_frame,
                        f"Toggle: {progress}%",
                        (10, h_frame - 40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (255, 255, 0),
                        2
                    )

                # Cooldown display
                if frames_since_last_command < COMMAND_COOLDOWN and self.detection_active:
                    remaining = (COMMAND_COOLDOWN - frames_since_last_command) / 30
                    cv2.putText(
                        annotated_frame,
                        f"Cooldown: {remaining:.1f}s",
                        (10, h_frame - 70),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (0, 165, 255),
                        1
                    )

                # Handle toggle (always check for L-shape)
                self.handle_toggle(gestures)

                # Only execute commands if detection is active
                if self.detection_active:
                    if gestures:
                        gesture_history.append(gestures[0])
                    else:
                        gesture_history.append(None)

                    frames_since_last_command += 1

                    # Execute ONLY Palm command
                    if frames_since_last_command >= COMMAND_COOLDOWN and len(gesture_history) == 10:
                        gesture_counts = {}
                        for g in gesture_history:
                            if g and g != "L-shape":  # Exclude L-shape from commands
                                gesture_counts[g] = gesture_counts.get(g, 0) + 1

                        if gesture_counts:
                            stable_gesture = max(gesture_counts, key=gesture_counts.get)

                            # Check stability
                            if gesture_counts[stable_gesture] >= STABILITY_THRESHOLD:
                                frames_since_last_command = 0
                                gesture_history.clear()

                                # ONLY execute command for Palm gesture
                                if stable_gesture == "Palm":
                                    try:
                                        subprocess.run(["playerctl", "play-pause"],
                                                     check=False, stderr=subprocess.DEVNULL)
                                        print("→ PLAY/PAUSE")
                                    except:
                                        print("⚠ playerctl not found")
                                else:
                                    # Other gestures detected but no command executed
                                    print(f"ℹ Gesture detected: {stable_gesture} (no command)")

                cv2.imshow('Gesture Control', annotated_frame)

                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

        except KeyboardInterrupt:
            print("\n✗ Interrupted")
        finally:
            self.cleanup()

    def cleanup(self):
        """Release resources"""
        if self.cap:
            self.cap.release()
        cv2.destroyAllWindows()
        print("✓ Cleanup complete")

if __name__ == "__main__":
    controller = GestureControl()
    controller.run()
