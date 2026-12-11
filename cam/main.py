"""
JARVIS - Hand Gesture Control System
Main entry point
"""

import cv2
import subprocess
import time
from collections import deque
import os

# Fix display connection for PyAutoGUI on Wayland/X11
os.environ['DISPLAY'] = ':0'

# Import PyAutoGUI (suppress mouseinfo warnings)
import warnings
warnings.filterwarnings('ignore')

try:
    import pyautogui
    pyautogui.FAILSAFE = False
except Exception as e:
    print(f"Warning: PyAutoGUI initialization issue: {e}")
    print("Mouse control may have limited functionality")
    import pyautogui

from config import Config
from gesture_recognizer import GestureRecognizer
from mouse_controller import MouseController
from auto_pause import AutoPause

class JarvisSystem:
    def __init__(self):
        # Get screen dimensions
        screen_size = pyautogui.size()
        
        # Initialize modules
        self.gesture_recognizer = GestureRecognizer()
        self.mouse_controller = MouseController(screen_size.width, screen_size.height)
        self.auto_pause = AutoPause()
        
        # Camera
        self.cap = None
        self.frame_counter = 0
        
        # Gesture command tracking
        self.gesture_history = deque(maxlen=5)
        self.frames_since_last_command = 0
        
        # Volume control
        self.volume_control_active = False
        self.last_volume_hand_y = None
        
    def start_camera(self):
        """Initialize camera"""
        self.cap = cv2.VideoCapture(Config.CAMERA_INDEX)
        if not self.cap.isOpened():
            raise RuntimeError("Cannot open camera")
        
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, Config.FRAME_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, Config.FRAME_HEIGHT)
        self.cap.set(cv2.CAP_PROP_FPS, Config.CAMERA_FPS)
        print(f"✓ Camera started: {Config.FRAME_WIDTH}x{Config.FRAME_HEIGHT}")
    
    def handle_volume_control(self, hands_data, annotated_frame):
        """Handle two-hand volume control"""
        if len(hands_data) != 2:
            self.volume_control_active = False
            self.last_volume_hand_y = None
            return annotated_frame
        
        # Check for thumbs up
        thumbs_up_hand = None
        other_hand = None
        
        if hands_data[0]['gesture'] == 'Thumbs Up':
            thumbs_up_hand = hands_data[0]
            other_hand = hands_data[1]
        elif hands_data[1]['gesture'] == 'Thumbs Up':
            thumbs_up_hand = hands_data[1]
            other_hand = hands_data[0]
        
        if not thumbs_up_hand or not other_hand:
            self.volume_control_active = False
            self.last_volume_hand_y = None
            return annotated_frame
        
        self.volume_control_active = True
        
        cv2.putText(annotated_frame, "VOLUME CONTROL", (10, 280),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        
        # Get hand Y position
        current_y = other_hand['landmarks'][0].y
        
        if self.last_volume_hand_y is not None:
            y_diff = self.last_volume_hand_y - current_y
            
            if y_diff > Config.VOLUME_CHANGE_THRESHOLD:
                subprocess.run(["pactl", "set-sink-volume", "@DEFAULT_SINK@", 
                              f"+{Config.VOLUME_STEP}%"], 
                             check=False, stderr=subprocess.DEVNULL)
                cv2.putText(annotated_frame, "Volume UP", (10, 310),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            elif y_diff < -Config.VOLUME_CHANGE_THRESHOLD:
                subprocess.run(["pactl", "set-sink-volume", "@DEFAULT_SINK@", 
                              f"-{Config.VOLUME_STEP}%"], 
                             check=False, stderr=subprocess.DEVNULL)
                cv2.putText(annotated_frame, "Volume DOWN", (10, 310),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        
        self.last_volume_hand_y = current_y
        return annotated_frame
    
    def execute_gesture_command(self, gesture):
        """Execute system commands based on gesture"""
        try:
            if gesture == "Palm":
                # Toggle mouse mode
                self.mouse_controller.toggle()
            elif gesture == "Pointing" and not self.mouse_controller.enabled:
                subprocess.run(["wmctrl", "-a", "firefox"], 
                             check=False, stderr=subprocess.DEVNULL)
                print("→ FOCUS FIREFOX")
            elif gesture == "Peace" and not self.mouse_controller.enabled:
                subprocess.run(["xdotool", "key", "alt+Tab"], 
                             check=False, stderr=subprocess.DEVNULL)
                print("→ SWITCH WINDOW")
            elif gesture == "Three":
                subprocess.run(["playerctl", "next"], 
                             check=False, stderr=subprocess.DEVNULL)
                print("→ NEXT TRACK")
            elif gesture == "Four":
                subprocess.run(["playerctl", "previous"], 
                             check=False, stderr=subprocess.DEVNULL)
                print("→ PREVIOUS TRACK")
            elif gesture == "Fist" and not self.mouse_controller.enabled:
                subprocess.run(["playerctl", "play-pause"], 
                             check=False, stderr=subprocess.DEVNULL)
                print("→ PLAY/PAUSE")
        except:
            pass
    
    def run(self):
        """Main application loop"""
        self.start_camera()
        
        print("\n" + "="*60)
        print("              JARVIS CONTROL SYSTEM v2.0")
        print("="*60)
        print("\n✓ System initialized successfully")
        print("✓ Help overlay enabled (Press 'h' to toggle)")
        print("\nQuick Start:")
        print("  - Show PALM (open hand) to enable Mouse Mode")
        print("  - Press 'h' to show/hide on-screen help")
        print("  - Press 'q' to quit")
        print("\n" + "="*60 + "\n")
        
        fps_start = time.time()
        fps_counter = 0
        fps = 0
        
        try:
            while True:
                success, frame = self.cap.read()
                if not success:
                    break
                
                self.frame_counter += 1
                frame = cv2.flip(frame, 1)
                annotated_frame = frame.copy()
                timestamp_ms = int(self.frame_counter * 33)
                
                # Detect hands
                hands_data = self.gesture_recognizer.detect(frame, timestamp_ms)
                
                # Draw hand landmarks
                for hand in hands_data:
                    annotated_frame = self.gesture_recognizer.draw_landmarks(
                        annotated_frame, hand['landmarks']
                    )
                    cv2.putText(annotated_frame, 
                               f"{hand['handedness']}: {hand['gesture']}",
                               (10, 30 + hands_data.index(hand) * 40),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                
                # Mouse control (if enabled)
                if self.mouse_controller.enabled:
                    annotated_frame = self.mouse_controller.control(
                        hands_data, Config.FRAME_WIDTH, Config.FRAME_HEIGHT, annotated_frame
                    )
                
                # Volume control check
                if not self.mouse_controller.enabled:
                    annotated_frame = self.handle_volume_control(hands_data, annotated_frame)
                
                # Face detection for auto-pause (every 3 frames)
                if self.frame_counter % Config.FACE_CHECK_INTERVAL == 0:
                    self.auto_pause.last_face_detected = self.auto_pause.detect_face(
                        frame, timestamp_ms
                    )
                
                annotated_frame = self.auto_pause.handle(
                    self.auto_pause.last_face_detected, annotated_frame
                )
                
                # Gesture commands (if not in mouse/volume mode)
                if not self.mouse_controller.enabled and not self.volume_control_active:
                    if hands_data:
                        self.gesture_history.append(hands_data[0]['gesture'])
                    else:
                        self.gesture_history.append(None)
                    
                    self.frames_since_last_command += 1
                    
                    if (self.frames_since_last_command >= Config.COMMAND_COOLDOWN 
                        and len(self.gesture_history) == 5):
                        
                        gesture_counts = {}
                        for g in self.gesture_history:
                            if g:
                                gesture_counts[g] = gesture_counts.get(g, 0) + 1
                        
                        if gesture_counts:
                            stable_gesture = max(gesture_counts, key=gesture_counts.get)
                            
                            if gesture_counts[stable_gesture] >= Config.GESTURE_STABILITY_THRESHOLD:
                                self.execute_gesture_command(stable_gesture)
                                self.frames_since_last_command = 0
                                self.gesture_history.clear()
                
                # Calculate FPS
                fps_counter += 1
                if time.time() - fps_start > 1:
                    fps = fps_counter
                    fps_counter = 0
                    fps_start = time.time()
                
                # Display info
                cv2.putText(annotated_frame, f"FPS: {fps}", (10, frame.shape[0] - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                
                status_y = frame.shape[0] - 70
                cv2.putText(annotated_frame, 
                           f"Auto-Pause: {'ON' if self.auto_pause.enabled else 'OFF'}",
                           (10, status_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
                
                cv2.putText(annotated_frame, 
                           f"Mouse: {'ON' if self.mouse_controller.enabled else 'OFF'}",
                           (10, status_y + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
                
                if self.frames_since_last_command < Config.COMMAND_COOLDOWN:
                    remaining = (Config.COMMAND_COOLDOWN - self.frames_since_last_command) / 30
                    cv2.putText(annotated_frame, f"Cooldown: {remaining:.1f}s",
                               (10, frame.shape[0] - 40),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 1)
                
                # Draw help overlay
                annotated_frame = self.mouse_controller.draw_help_overlay(annotated_frame)
                
                cv2.imshow('JARVIS Control System', annotated_frame)
                
                # Keyboard controls
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('p'):
                    self.auto_pause.toggle()
                elif key == ord('m'):
                    self.mouse_controller.toggle()
                elif key == ord('h'):
                    # Toggle help overlay
                    self.mouse_controller.toggle_help()
        
        except KeyboardInterrupt:
            print("\n✗ Interrupted")
        finally:
            if self.cap:
                self.cap.release()
            cv2.destroyAllWindows()
            print("✓ Cleanup complete")

if __name__ == "__main__":
    jarvis = JarvisSystem()
    jarvis.run()
