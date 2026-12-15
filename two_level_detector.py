import cv2
import time
import argparse
import numpy as np
from ultralytics import YOLO
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
import joblib
import os
from collections import deque

class TwoLevelAssemblyDetector:
    def __init__(self, model_path, classifier_path=None):
        """Two-level detection: YOLO + secondary feature classifier"""
        self.yolo_model = YOLO(model_path)
        
        # Level 2 classifier
        self.classifier = None
        self.scaler = None
        if classifier_path and os.path.exists(classifier_path):
            self.load_classifier(classifier_path)
        
        # Detection parameters
        self.yolo_confidence = 0.2  # Lower for region proposals
        self.final_confidence = 0.7  # Higher for final decisions
        self.min_parts = 10
        self.max_parts = 25
        
        # Decision smoothing
        self.decision_history = deque(maxlen=5)
        
    def load_classifier(self, path):
        """Load pre-trained Level 2 classifier"""
        try:
            model_data = joblib.load(path)
            self.classifier = model_data['classifier']
            self.scaler = model_data['scaler']
            print(f"Level 2 classifier loaded from {path}")
        except Exception as e:
            print(f"Could not load classifier: {e}")
    
    def extract_features(self, roi_image):
        """Extract features from ROI for Level 2 validation"""
        if roi_image.size == 0:
            return np.zeros(50)
        
        # Resize to standard size
        roi = cv2.resize(roi_image, (64, 64))
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        
        # Feature 1: HOG-like features (simplified)
        sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        gradient_features = np.histogram(np.sqrt(sobel_x**2 + sobel_y**2), bins=10)[0]
        
        # Feature 2: Texture features
        texture_features = []
        for i in range(1, gray.shape[0]-1):
            for j in range(1, gray.shape[1]-1):
                center = gray[i, j]
                pattern = 0
                pattern |= (gray[i-1, j-1] >= center) << 7
                pattern |= (gray[i-1, j] >= center) << 6
                pattern |= (gray[i-1, j+1] >= center) << 5
                pattern |= (gray[i, j+1] >= center) << 4
                pattern |= (gray[i+1, j+1] >= center) << 3
                pattern |= (gray[i+1, j] >= center) << 2
                pattern |= (gray[i+1, j-1] >= center) << 1
                pattern |= (gray[i, j-1] >= center) << 0
                texture_features.append(pattern)
        
        lbp_hist = np.histogram(texture_features, bins=16)[0]
        
        # Feature 3: Color statistics
        color_means = np.mean(roi, axis=(0, 1))
        color_stds = np.std(roi, axis=(0, 1))
        
        # Feature 4: Shape features
        edges = cv2.Canny(gray, 50, 150)
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if contours:
            largest = max(contours, key=cv2.contourArea)
            area = cv2.contourArea(largest)
            perimeter = cv2.arcLength(largest, True)
            circularity = 4 * np.pi * area / (perimeter ** 2) if perimeter > 0 else 0
        else:
            area, perimeter, circularity = 0, 0, 0
        
        shape_features = np.array([area / 4096, perimeter / 256, circularity])
        
        # Combine all features (total: ~40 features)
        features = np.concatenate([
            gradient_features,  # 10
            lbp_hist,          # 16
            color_means,       # 3
            color_stds,        # 3
            shape_features     # 3
            # More features can be added
        ])
        
        # Pad or truncate to exactly 50 features
        if len(features) < 50:
            features = np.pad(features, (0, 50 - len(features)))
        else:
            features = features[:50]
        
        return features
    
    def detect_parts_two_level(self, frame):
        """Two-level detection process"""
        # Level 1: YOLO region proposals
        yolo_results = self.yolo_model(frame, conf=self.yolo_confidence, imgsz=1280, verbose=False)
        
        if len(yolo_results[0].boxes) == 0:
            return "NO_PARTS", 0.0, {"level1_detections": 0, "level2_validations": 0}
        
        # Filter YOLO detections
        valid_detections = []
        present_proposals = []
        missing_detections = []
        
        for box in yolo_results[0].boxes:
            class_id = int(box.cls[0])
            confidence = box.conf[0].cpu().numpy()
            bbox = box.xyxy[0].cpu().numpy()
            
            # Size filter
            x1, y1, x2, y2 = bbox
            area = (x2 - x1) * (y2 - y1)
            if area < 500 or area > 15000:
                continue
            
            if class_id == 1:  # Present proposals
                present_proposals.append({
                    'bbox': bbox,
                    'confidence': confidence,
                    'area': area
                })
            elif class_id == 0:  # Missing detections
                missing_detections.append({
                    'bbox': bbox,
                    'confidence': confidence
                })
        
        debug_info = {
            'level1_detections': len(yolo_results[0].boxes),
            'present_proposals': len(present_proposals),
            'missing_detections': len(missing_detections),
            'level2_validations': 0
        }
        
        # If explicit missing detections with high confidence
        high_conf_missing = [d for d in missing_detections if d['confidence'] > 0.7]
        if high_conf_missing:
            return "PARTS_MISSING", max(d['confidence'] for d in high_conf_missing), debug_info
        
        # Too many proposals = likely false positives
        if len(present_proposals) > self.max_parts:
            debug_info['reason'] = f'too_many_proposals_{len(present_proposals)}'
            return "PARTS_MISSING", 0.0, debug_info
        
        # Level 2: Validate present proposals
        if self.classifier is None:
            # Fall back to single-level logic
            present_count = len(present_proposals)
            if self.min_parts <= present_count <= self.max_parts:
                avg_conf = np.mean([p['confidence'] for p in present_proposals])
                if avg_conf > 0.5:
                    return "ALL_PARTS_PRESENT", avg_conf, debug_info
            return "PARTS_MISSING", 0.0, debug_info
        
        # Use Level 2 classifier
        validated_parts = 0
        total_score = 0
        
        for proposal in present_proposals:
            x1, y1, x2, y2 = proposal['bbox']
            roi = frame[int(y1):int(y2), int(x1):int(x2)]
            
            if roi.size > 0:
                features = self.extract_features(roi)
                features_scaled = self.scaler.transform([features])
                level2_prob = self.classifier.predict_proba(features_scaled)[0][1]
                
                combined_score = proposal['confidence'] * level2_prob
                
                if combined_score > self.final_confidence:
                    validated_parts += 1
                    total_score += combined_score
                
                debug_info['level2_validations'] += 1
        
        # Final decision
        if validated_parts >= self.min_parts:
            avg_score = total_score / validated_parts
            self.decision_history.append("ALL_PARTS_PRESENT")
            
            # Stable decision
            if len(self.decision_history) >= 3:
                recent_decisions = list(self.decision_history)[-3:]
                if recent_decisions.count("ALL_PARTS_PRESENT") >= 2:
                    return "ALL_PARTS_PRESENT", avg_score, debug_info
            
            return "ALL_PARTS_PRESENT", avg_score, debug_info
        else:
            self.decision_history.append("PARTS_MISSING")
            return "PARTS_MISSING", 0.0, debug_info

def two_level_console_detector(source, model_path, classifier_path, output_path=None):
    """Two-level detection with console output and video saving"""
    detector = TwoLevelAssemblyDetector(model_path, classifier_path)
    
    # Determine source type
    try:
        source_int = int(source)
        is_camera = True
        cap = cv2.VideoCapture(source_int)
        print(f"Opening camera device {source_int}")
    except ValueError:
        is_camera = False
        cap = cv2.VideoCapture(source)
        print(f"Opening video file: {source}")
    
    if not cap.isOpened():
        print(f"Error: Cannot open source {source}")
        return
    
    # Setup video properties
    if is_camera:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
        cap.set(cv2.CAP_PROP_FPS, 30)
        width, height, fps = 1920, 1080, 30
    else:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        print(f"Video: {total_frames} frames at {fps} FPS")
    
    # Setup output video
    out = None
    if output_path:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        print(f"Saving two-level detection output to: {output_path}")
    
    print("Two-Level Detection System Active")
    print("Level 1: YOLO region proposals")
    print("Level 2: Feature-based validation" if detector.classifier else "Level 2: YOLO-only fallback")
    print("Press Ctrl+C to stop")
    print("-" * 60)
    
    frame_num = 0
    start_time = time.time()
    last_status = None
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Two-level detection
            status, confidence, debug_info = detector.detect_parts_two_level(frame)
            
            # Create visualization
            if out:
                vis_frame = frame.copy()
                current_time = time.strftime("%H:%M:%S")
                
                # Status overlay
                status_color = (0, 255, 0) if status == "ALL_PARTS_PRESENT" else (0, 0, 255)
                cv2.rectangle(vis_frame, (10, 10), (800, 120), (0, 0, 0), -1)
                cv2.rectangle(vis_frame, (10, 10), (800, 120), status_color, 3)
                
                cv2.putText(vis_frame, status, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, status_color, 2)
                cv2.putText(vis_frame, f'Frame: {frame_num} | {current_time} | Conf: {confidence:.3f}', 
                           (20, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
                cv2.putText(vis_frame, f'L1: {debug_info.get("level1_detections", 0)} | L2: {debug_info.get("level2_validations", 0)}', 
                           (20, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
                cv2.putText(vis_frame, "TWO-LEVEL DETECTION", (20, 105), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
                
                out.write(vis_frame)
            
            # Console output
            current_time = time.strftime("%H:%M:%S")
            
            if is_camera:
                if status != last_status or frame_num % 30 == 0:
                    elapsed = time.time() - start_time
                    fps_actual = frame_num / elapsed if elapsed > 0 else 0
                    print(f"[{current_time}] {status:17} | Conf:{confidence:.3f} | L1:{debug_info.get('level1_detections', 0):2d} L2:{debug_info.get('level2_validations', 0):2d} | {fps_actual:5.1f} fps")
            else:
                if frame_num % 100 == 0:
                    elapsed = time.time() - start_time
                    fps_actual = frame_num / elapsed if elapsed > 0 else 0
                    progress = (frame_num / total_frames) * 100
                    print(f"Frame {frame_num:4d} ({progress:5.1f}%) | {status:17} | Conf:{confidence:.3f} | {fps_actual:5.1f} fps")
            
            last_status = status
            frame_num += 1
            
    except KeyboardInterrupt:
        print("\nStopped by user")
    
    finally:
        cap.release()
        if out:
            out.release()
        
        total_time = time.time() - start_time
        print(f"\nTwo-Level Detection Summary:")
        print(f"Frames processed: {frame_num}")
        print(f"Runtime: {total_time:.2f}s")
        print(f"Average FPS: {frame_num/total_time:.2f}")
        if output_path:
            print(f"Output saved: {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Two-Level Assembly Detection')
    parser.add_argument('--model', type=str, required=True, help='Path to YOLO model')
    parser.add_argument('--source', default='0', help='Camera device or video file')
    parser.add_argument('--classifier', type=str, help='Path to Level 2 classifier (optional)')
    parser.add_argument('--output', type=str, help='Output video path')
    
    args = parser.parse_args()
    two_level_console_detector(args.source, args.model, args.classifier, args.output)