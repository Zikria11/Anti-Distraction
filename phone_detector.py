"""
Phone Usage Detection Script
Monitors webcam feed to detect cell phone usage during study sessions.
Plays an alert sound when phone usage is detected.
"""

import os
import sys

# Disable all OpenCV GUI backends
os.environ['OPENCV_VIDEOIO_DEBUG'] = '0'
os.environ['QT_QPA_PLATFORM'] = 'minimal'

# Disable display completely for OpenCV
import cv2
cv2.ocl.setUseOpenCL(False)

import numpy as np
import pygame
import time
from pathlib import Path
from threading import Thread

class PhoneDetector:
    def __init__(self, sound_file=None, sensitivity=0.5, cooldown=3, debug=False):
        """
        Initialize the Phone Detector
        
        Args:
            sound_file (str): Path to the alert sound file (MP3, WAV, etc.)
            sensitivity (float): Detection sensitivity (0.0-1.0)
            cooldown (int): Seconds between consecutive alerts
            debug (bool): Enable debug mode with more verbose output
        """
        self.sound_file = sound_file
        self.sensitivity = sensitivity
        self.cooldown = cooldown
        self.debug = debug
        self.last_alert_time = 0
        self.running = False
        self.phone_detected_count = 0
        self.frame_count = 0
        
        # Initialize pygame mixer for sound
        if sound_file and Path(sound_file).exists():
            try:
                pygame.mixer.init()
                self.sound = pygame.mixer.Sound(sound_file)
                self.has_sound = True
                print(f"✓ Sound file loaded: {sound_file}")
            except Exception as e:
                print(f"⚠ Could not load sound file: {e}")
                self.has_sound = False
        else:
            self.has_sound = False
            if sound_file:
                print(f"⚠ Sound file not found: {sound_file}")
            else:
                print("ℹ No sound file provided. Provide path later with --sound flag")
        
        # Face and hand cascade classifiers
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        self.phone_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_alt.xml'
        )
    
    def detect_phone_in_hand(self, frame):
        """
        Detect if phone is being used in the frame
        Uses multiple detection methods combined:
        1. Rectangular object detection (phone shape)
        2. Bright screen detection
        3. Dark phone body with bright edges
        
        Returns:
            tuple: (phone_detected: bool, confidence: float)
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        
        # Normalize for better detection
        normalized = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)
        
        phone_confidence = 0
        
        # Method 1: Detect bright screens (phones are typically bright)
        _, bright_binary = cv2.threshold(normalized, 180, 255, cv2.THRESH_BINARY)
        bright_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        bright_morph = cv2.morphologyEx(bright_binary, cv2.MORPH_CLOSE, bright_kernel)
        bright_contours, _ = cv2.findContours(bright_morph, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        for contour in bright_contours[:10]:
            area = cv2.contourArea(contour)
            if 500 < area < (w * h * 0.4):  # Larger size range for phones
                x, y, cw, ch = cv2.boundingRect(contour)
                aspect_ratio = float(cw) / ch if ch != 0 else 0
                
                # Phone screens have various aspect ratios
                if 0.3 < aspect_ratio < 2.0:
                    phone_confidence += 0.4
        
        # Method 2: Detect high contrast edges (phone boundaries)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blurred, 30, 100)  # Lower threshold for better detection
        edge_contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        for contour in edge_contours[:15]:
            area = cv2.contourArea(contour)
            if 800 < area < (w * h * 0.35):
                x, y, cw, ch = cv2.boundingRect(contour)
                aspect_ratio = float(cw) / ch if ch != 0 else 0
                
                if 0.3 < aspect_ratio < 2.0:
                    # Check if it's a closed rectangle-like shape
                    approx = cv2.approxPolyDP(contour, 0.02 * cv2.arcLength(contour, True), True)
                    if len(approx) >= 3:  # At least a triangle shape
                        phone_confidence += 0.3
        
        # Method 3: Look for dark objects (phone body) with bright edges
        _, dark_binary = cv2.threshold(normalized, 100, 255, cv2.THRESH_BINARY_INV)
        dark_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        dark_morph = cv2.morphologyEx(dark_binary, cv2.MORPH_CLOSE, dark_kernel, iterations=2)
        dark_contours, _ = cv2.findContours(dark_morph, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        for contour in dark_contours[:10]:
            area = cv2.contourArea(contour)
            if 600 < area < (w * h * 0.3):
                x, y, cw, ch = cv2.boundingRect(contour)
                aspect_ratio = float(cw) / ch if ch != 0 else 0
                
                if 0.25 < aspect_ratio < 2.5:  # Very flexible aspect ratio
                    phone_confidence += 0.3
        
        # Method 4: Detect specific phone-like patterns (color variance)
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        h_channel = hsv[:, :, 0]
        
        # Look for areas with consistent color (phones have uniform colors)
        _, color_binary = cv2.threshold(h_channel, 10, 255, cv2.THRESH_BINARY_INV)
        color_contours, _ = cv2.findContours(color_binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        for contour in color_contours[:5]:
            area = cv2.contourArea(contour)
            if 700 < area < (w * h * 0.35):
                x, y, cw, ch = cv2.boundingRect(contour)
                aspect_ratio = float(cw) / ch if ch != 0 else 0
                
                if 0.3 < aspect_ratio < 2.0:
                    phone_confidence += 0.2
        
        # Normalize confidence score
        phone_confidence = min(phone_confidence, 1.0)
        
        # Apply sensitivity threshold - now more permissive
        threshold = max(0.3, 1.0 - self.sensitivity)  # Min threshold of 0.3
        detected = phone_confidence > threshold
        
        return detected, phone_confidence
    
    def play_alert(self):
        """Play alert sound in a separate thread"""
        if self.has_sound:
            try:
                self.sound.play()
            except Exception as e:
                print(f"Error playing sound: {e}")
    
    def check_cooldown(self):
        """Check if enough time has passed since last alert"""
        current_time = time.time()
        if current_time - self.last_alert_time >= self.cooldown:
            self.last_alert_time = current_time
            return True
        return False
    
    def draw_info(self, frame, detected, confidence):
        """Draw detection info on frame"""
        h, w = frame.shape[:2]
        
        # Draw status box
        status_text = "PHONE DETECTED!" if detected else "No Phone"
        status_color = (0, 0, 255) if detected else (0, 255, 0)  # Red or Green
        
        cv2.rectangle(frame, (10, 10), (400, 80), status_color, 2)
        cv2.putText(frame, status_text, (20, 45), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1.2, status_color, 2)
        cv2.putText(frame, f"Confidence: {confidence:.2f}", (20, 75),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, status_color, 1)
        
        # Draw stats
        stats_y = h - 60
        cv2.putText(frame, f"Detections: {self.phone_detected_count}", (10, stats_y),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        cv2.putText(frame, "Press 'Q' to quit | 'R' to reset", (10, stats_y + 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        
        return frame
    
    def run(self):
        """Main detection loop"""
        # Open webcam
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("Error: Could not open webcam")
            return
        
        print("\n" + "="*50)
        print("Phone Detection System Started")
        print("="*50)
        print(f"Sensitivity: {self.sensitivity}")
        print(f"Alert Cooldown: {self.cooldown}s")
        print("Status updates: Every 30 frames")
        print("Press Ctrl+C to quit")
        print("="*50 + "\n")
        
        self.running = True
        
        try:
            while self.running:
                ret, frame = cap.read()
                if not ret:
                    print("Error: Failed to capture frame")
                    break
                
                # Flip frame horizontally for mirror effect
                frame = cv2.flip(frame, 1)
                
                # Detect phone usage
                detected, confidence = self.detect_phone_in_hand(frame)
                
                # Increment frame count
                self.frame_count += 1
                
                # Trigger alert if phone detected
                if detected and self.check_cooldown():
                    self.phone_detected_count += 1
                    print(f"🚨 [{time.strftime('%H:%M:%S')}] PHONE DETECTED! (Confidence: {confidence:.2f})")
                    
                    # Play alert sound in background thread
                    if self.has_sound:
                        alert_thread = Thread(target=self.play_alert, daemon=True)
                        alert_thread.start()
                
                # Print status periodically
                if self.frame_count % 30 == 0:
                    status = "🚨 PHONE IN USE" if detected else "✓ Clear"
                    print(f"[{time.strftime('%H:%M:%S')}] {status} | Frames: {self.frame_count} | Detections: {self.phone_detected_count} | Confidence: {confidence:.3f}")
                    
                    if self.debug:
                        print(f"   DEBUG: Sensitivity={self.sensitivity}, Threshold={max(0.3, 1.0 - self.sensitivity):.3f}")
        
        except KeyboardInterrupt:
            print("\n\nStopping...")
        finally:
            self.running = False
            cap.release()
            print(f"\n{'='*50}")
            print(f"Session Summary")
            print(f"{'='*50}")
            print(f"Total phone detections: {self.phone_detected_count}")
            print(f"Total frames processed: {self.frame_count}")
            print(f"Duration: ~{self.frame_count / 30:.1f} seconds")
            print(f"{'='*50}")


def main():
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Phone Usage Detection System for Study Sessions'
    )
    parser.add_argument('--sound', type=str, default=None,
                       help='Path to alert sound file (MP3, WAV, OGG, etc.)')
    parser.add_argument('--sensitivity', type=float, default=0.5,
                       help='Detection sensitivity (0.0-1.0, default: 0.5). Higher = more sensitive')
    parser.add_argument('--cooldown', type=int, default=3,
                       help='Seconds between alerts (default: 3)')
    parser.add_argument('--debug', action='store_true',
                       help='Enable debug mode with detailed output')
    
    args = parser.parse_args()
    
    detector = PhoneDetector(
        sound_file=args.sound,
        sensitivity=args.sensitivity,
        cooldown=args.cooldown,
        debug=args.debug
    )
    
    detector.run()


if __name__ == '__main__':
    main()
