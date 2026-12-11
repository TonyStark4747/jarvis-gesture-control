"""
Virtual mouse controller - Industry Standard Method
Uses index finger tip tracking with Kalman filter for smoothness
"""

import cv2
import pyautogui
import numpy as np
import subprocess

# Disable PyAutoGUI fail-safe
pyautogui.FAILSAFE = False

class KalmanFilter:
    """Simple Kalman filter for smooth tracking"""
    def __init__(self):
        self.x = 0
        self.y = 0
        self.p = 1
        self.q = 0.001  # Process noise
        self.r = 0.01   # Measurement noise
    
    def update(self, measurement_x, measurement_y):
        # Prediction
        self.p = self.p + self.q
        
        # Update X
        k = self.p / (self.p + self.r)
        self.x = self.x + k * (measurement_x - self.x)
        self.p = (1 - k) * self.p
        
        # Update Y
        k = self.p / (self.p + self.r)
        self.y = self.y + k * (measurement_y - self.y)
        self.p = (1 - k) * self.p
        
        return self.x, self.y

class MouseController:
    def __init__(self, screen_width, screen_height):
        self.screen_width = screen_width
        self.screen_height = screen_height
        
        # Kalman filters for X and Y
        self.kalman = KalmanFilter()
        
        # Mouse control state
        self.enabled = False
        self.left_click_held = False
        self.right_click_held = False
        self.cursor_frozen = False
        self.show_help = True  # Show help overlay by default
        
        # Frame smoothing
        self.frame_reduction = 200  # Decreased sensitivity
        
        print(f"✓ Mouse controller initialized ({screen_width}x{screen_height})")
    
    def calculate_distance(self, p1, p2):
        """Calculate Euclidean distance between two landmarks"""
        return np.sqrt((p1.x - p2.x)**2 + (p1.y - p2.y)**2)
    
    def get_index_finger_tip(self, landmarks):
        """Get index finger tip position (landmark 8)"""
        index_tip = landmarks[8]
        return index_tip.x, index_tip.y
    
    def map_to_screen(self, hand_x, hand_y, frame_width, frame_height):
        """Map hand position to screen with dead zone"""
        # Remove edge zones for better control
        reduction = self.frame_reduction
        
        # Calculate usable area
        x_range = frame_width - (2 * reduction)
        y_range = frame_height - (2 * reduction)
        
        # Map to [0, 1] range
        x_normalized = (hand_x * frame_width - reduction) / x_range
        y_normalized = (hand_y * frame_height - reduction) / y_range
        
        # Clamp to [0, 1]
        x_normalized = max(0, min(1, x_normalized))
        y_normalized = max(0, min(1, y_normalized))
        
        # Map to screen
        screen_x = x_normalized * self.screen_width
        screen_y = y_normalized * self.screen_height
        
        # Apply Kalman filter for smoothness
        smooth_x, smooth_y = self.kalman.update(screen_x, screen_y)
        
        return int(smooth_x), int(smooth_y)
    
    def detect_pinch(self, landmarks):
        """Detect index finger + thumb pinch for left click"""
        thumb_tip = landmarks[4]
        index_tip = landmarks[8]
        distance = self.calculate_distance(thumb_tip, index_tip)
        return distance < 0.05  # Pinch threshold
    
    def detect_two_fingers_up(self, landmarks):
        """Detect index + middle finger up for right click"""
        # Index finger tip vs base
        index_tip = landmarks[8]
        index_base = landmarks[5]
        index_up = index_tip.y < index_base.y
        
        # Middle finger tip vs base
        middle_tip = landmarks[12]
        middle_base = landmarks[9]
        middle_up = middle_tip.y < middle_base.y
        
        # Other fingers down
        ring_tip = landmarks[16]
        ring_base = landmarks[13]
        ring_down = ring_tip.y > ring_base.y
        
        pinky_tip = landmarks[20]
        pinky_base = landmarks[17]
        pinky_down = pinky_tip.y > pinky_base.y
        
        return index_up and middle_up and ring_down and pinky_down
    
    def detect_fist(self, landmarks):
        """Detect closed fist to freeze cursor"""
        # Check if all fingertips are close to palm
        palm_center = landmarks[0]
        
        fingertips = [4, 8, 12, 16, 20]  # Thumb, Index, Middle, Ring, Pinky
        
        total_distance = 0
        for tip_idx in fingertips:
            tip = landmarks[tip_idx]
            distance = self.calculate_distance(palm_center, tip)
            total_distance += distance
        
        avg_distance = total_distance / len(fingertips)
        return avg_distance < 0.15  # Fist threshold
    
    def draw_help_overlay(self, frame):
        """Draw semi-transparent help overlay with instructions"""
        if not self.show_help:
            return frame
        
        overlay = frame.copy()
        h, w = frame.shape[:2]
        
        # Draw semi-transparent background
        cv2.rectangle(overlay, (10, 10), (w - 10, 250), (0, 0, 0), -1)
        
        # Blend with original
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        
        # Title
        cv2.putText(frame, "JARVIS CONTROLS (Press 'h' to hide)", (20, 35),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        
        # Mouse Mode Controls
        cv2.putText(frame, "MOUSE MODE:", (20, 65),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
        cv2.putText(frame, "  Point finger -> Move cursor", (20, 90),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        cv2.putText(frame, "  Pinch (thumb+index) -> Left Click", (20, 110),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        cv2.putText(frame, "  Two fingers up -> Right Click", (20, 130),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        cv2.putText(frame, "  Fist -> Freeze cursor", (20, 150),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        
        # Other Gestures
        cv2.putText(frame, "OTHER GESTURES:", (20, 180),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
        cv2.putText(frame, "  Palm -> Toggle Mouse | Fist -> Play/Pause", (20, 205),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        cv2.putText(frame, "  Peace -> Switch Window | Three -> Next Track", (20, 225),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        
        return frame
    
    def control(self, hands_data, frame_width, frame_height, annotated_frame):
        """Main mouse control logic - Industry Standard Method"""
        if not self.enabled:
            return annotated_frame
        
        if not hands_data:
            self.left_click_held = False
            self.right_click_held = False
            self.cursor_frozen = False
            return annotated_frame
        
        hand = hands_data[0]  # Use first hand only
        landmarks = hand['landmarks']
        
        # Check for fist (freeze cursor)
        if self.detect_fist(landmarks):
            self.cursor_frozen = True
            cv2.putText(annotated_frame, "CURSOR FROZEN", (10, 150),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 165, 255), 3)
            cv2.putText(annotated_frame, "Release fist to move", (10, 190),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            return annotated_frame
        else:
            self.cursor_frozen = False
        
        # Get index finger tip position
        finger_x, finger_y = self.get_index_finger_tip(landmarks)
        
        # Draw index finger indicator
        finger_on_frame = (
            int(finger_x * frame_width),
            int(finger_y * frame_height)
        )
        cv2.circle(annotated_frame, finger_on_frame, 12, (0, 255, 0), 3)
        cv2.circle(annotated_frame, finger_on_frame, 5, (255, 0, 0), -1)
        
        # Move cursor
        cursor_x, cursor_y = self.map_to_screen(finger_x, finger_y, frame_width, frame_height)
        pyautogui.moveTo(cursor_x, cursor_y)
        
        # Draw control zone boundaries
        cv2.rectangle(annotated_frame, 
                     (self.frame_reduction, self.frame_reduction),
                     (frame_width - self.frame_reduction, frame_height - self.frame_reduction),
                     (255, 255, 0), 2)
        
        # LEFT CLICK - Pinch index + thumb (using xdotool for global clicks)
        is_pinching = self.detect_pinch(landmarks)
        
        if is_pinching:
            if not self.left_click_held:
                # Use xdotool for reliable clicks on any window
                subprocess.run(["xdotool", "click", "1"], 
                             check=False, stderr=subprocess.DEVNULL)
                print("→ LEFT CLICK")
                self.left_click_held = True
            
            cv2.putText(annotated_frame, "LEFT CLICK", (10, 150),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
            
            # Draw pinch indicator
            thumb_tip = landmarks[4]
            index_tip = landmarks[8]
            thumb_pos = (int(thumb_tip.x * frame_width), int(thumb_tip.y * frame_height))
            index_pos = (int(index_tip.x * frame_width), int(index_tip.y * frame_height))
            cv2.line(annotated_frame, thumb_pos, index_pos, (0, 255, 0), 3)
        else:
            self.left_click_held = False
        
        # RIGHT CLICK - Two fingers up (index + middle)
        is_two_fingers = self.detect_two_fingers_up(landmarks)
        
        if is_two_fingers:
            if not self.right_click_held:
                # Use xdotool for reliable right clicks
                subprocess.run(["xdotool", "click", "3"], 
                             check=False, stderr=subprocess.DEVNULL)
                print("→ RIGHT CLICK")
                self.right_click_held = True
                cv2.putText(annotated_frame, "RIGHT CLICK!", (10, 180),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 0), 2)
        else:
            self.right_click_held = False
        
        # Display info
        cv2.putText(annotated_frame, "MOUSE MODE ACTIVE", (10, 120),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.putText(annotated_frame, f"Cursor: ({cursor_x}, {cursor_y})", 
                   (10, frame_height - 80),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        return annotated_frame
    
    def toggle_help(self):
        """Toggle help overlay on/off"""
        self.show_help = not self.show_help
        status = "SHOWN" if self.show_help else "HIDDEN"
        print(f"→ Help overlay {status}")
        return self.show_help
    
    def toggle(self):
        """Toggle mouse control on/off"""
        self.enabled = not self.enabled
        status = "ENABLED" if self.enabled else "DISABLED"
        print(f"→ Mouse Mode {status}")
        
        # Reset state
        self.left_click_held = False
        self.right_click_held = False
        self.cursor_frozen = False
        
        return self.enabled
