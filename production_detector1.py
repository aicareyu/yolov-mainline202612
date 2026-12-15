import cv2
import numpy as np
import time
import argparse
from ultralytics import YOLO
from collections import deque
import threading
from queue import Queue

class OptimizedProductionDetector:
    def __init__(self, model_path, source=0, imgsz=1280):
        """
        Optimized production detector for real-time performance
        Maintains high resolution for detection accuracy
        """
        self.model = YOLO(model_path)
        self.source = source
        self.imgsz = imgsz  # Keep 1280 for detection quality
        self.is_camera = isinstance(source, int)
        
        # Optimized detection parameters
        self.global_conf_threshold = 0.15  # Low global threshold
        self.class_thresholds = {
            0: 0.20,  # Missing - more sensitive
            1: 0.35   # Present - more conservative
        }
        
        # Performance optimization settings
        self.frame_skip = 2  # Process every 2nd frame
        self.frame_counter = 0
        self.last_result = None
        self.display_scale = 0.7  # Reduce display size
        
        # Assembly thresholds
        self.min_parts_threshold = 8   # Reduced for faster decisions
        self.max_parts_threshold = 20  # Reduced for faster decisions
        
        # Smoothing (reduced for faster response)
        self.decision_history = deque(maxlen=3)  # Reduced from 5
        self.stable_threshold = 3  # Need 2/3 consistent decisions
        
        # Performance tracking
        self.fps_counter = deque(maxlen=30)  # Reduced buffer
        self.detection_log = []
        
        # Threading for display
        self.display_queue = Queue(maxsize=2)
        self.display_thread = None
        self.stop_display = False
        
        # Display settings
        self.font = cv2.FONT_HERSHEY_SIMPLEX
        self.show_boxes = True
        self.show_confidence = False  # Disable by default for performance
        
        print(f"🚀 Optimized Production Detector Initialized")
        print(f"   Frame skip: {self.frame_skip}")
        print(f"   Image size: {self.imgsz}")
        print(f"   Display scale: {self.display_scale}")
    
    def process_frame_fast(self, frame):
        """Optimized frame processing maintaining 1280 resolution"""
        start_time = time.time()
        
        # Run YOLO with GPU optimizations but keep resolution
        results = self.model(
            frame, 
            conf=self.global_conf_threshold,
            imgsz=1280,       # Keep high resolution for accuracy
            verbose=False,
            half=True,        # FP16 for 2x speed boost
            device='cuda',    # Ensure GPU
            stream=True,      # Stream processing
            max_det=100,      # Reasonable detection limit
            agnostic_nms=False
        )
        
        # Fast counting with class-specific thresholds
        present_count = 0
        missing_count = 0
        present_boxes = []
        missing_boxes = []
        
        if results[0].boxes is not None:
            for box in results[0].boxes:
                class_id = int(box.cls[0])
                confidence = float(box.conf[0])
                
                # Apply class-specific thresholds
                threshold = self.class_thresholds.get(class_id, 0.5)
                
                if confidence >= threshold:
                    bbox = box.xyxy[0].cpu().numpy() if self.show_boxes else None
                    
                    if class_id == 1:  # Present
                        present_count += 1
                        if self.show_boxes:
                            present_boxes.append((bbox, confidence))
                    elif class_id == 0:  # Missing
                        missing_count += 1
                        if self.show_boxes:
                            missing_boxes.append((bbox, confidence))
        
        # Fast assembly status decision
        if missing_count > 0:
            current_status = "MISSING"
        elif self.min_parts_threshold <= present_count <= self.max_parts_threshold:
            current_status = "COMPLETE"
        else:
            current_status = "MISSING"
        
        # Simplified smoothing
        self.decision_history.append(current_status)
        
        if len(self.decision_history) >= 2:
            stable_status = max(set(self.decision_history), key=self.decision_history.count)
            is_stable = self.decision_history.count(stable_status) >= self.stable_threshold
        else:
            stable_status = current_status
            is_stable = False
        
        # Performance tracking
        inference_time = time.time() - start_time
        if inference_time > 0:
            self.fps_counter.append(1.0 / inference_time)
        
        return {
            'status': stable_status,
            'is_stable': is_stable,
            'present_count': present_count,
            'missing_count': missing_count,
            'present_boxes': present_boxes,
            'missing_boxes': missing_boxes,
            'inference_time': inference_time,
            'avg_fps': np.mean(self.fps_counter) if self.fps_counter else 0
        }
    
    def draw_results_fast(self, frame, result_data):
        """Optimized drawing for real-time display"""
        # Resize frame for display
        h, w = frame.shape[:2]
        display_frame = cv2.resize(frame, (int(w * self.display_scale), int(h * self.display_scale)))
        
        # Scale coordinates
        scale_x = self.display_scale
        scale_y = self.display_scale
        
        # Get data
        status = result_data['status']
        present_count = result_data['present_count']
        missing_count = result_data['missing_count']
        is_stable = result_data['is_stable']
        avg_fps = result_data['avg_fps']
        
        # Status color
        if status == "COMPLETE":
            status_color = (0, 255, 0)  # Green
            bg_color = (0, 100, 0)      # Dark green
        else:
            status_color = (0, 0, 255)  # Red
            bg_color = (0, 0, 100)      # Dark red
        
        # Simplified status display
        banner_height = 80
        cv2.rectangle(display_frame, (10, 10), (display_frame.shape[1] - 10, banner_height), bg_color, -1)
        cv2.rectangle(display_frame, (10, 10), (display_frame.shape[1] - 10, banner_height), status_color, 2)
        
        # Large status text
        status_text = "ASSEMBLY COMPLETE" if status == "COMPLETE" else "PARTS MISSING"
        cv2.putText(display_frame, status_text, (20, 45), self.font, 1.0, status_color, 2)
        
        # Info line
        info_text = f"P:{present_count} M:{missing_count} FPS:{avg_fps:.0f}"
        stability_text = "STABLE" if is_stable else "CHECKING"
        full_info = f"{info_text} {stability_text}"
        cv2.putText(display_frame, full_info, (20, 70), self.font, 0.5, (255, 255, 255), 1)
        
        # Optional: Draw boxes (only if enabled for performance)
        if self.show_boxes:
            # Present parts (green)
            for (x1, y1, x2, y2), conf in result_data['present_boxes']:
                x1, y1, x2, y2 = int(x1*scale_x), int(y1*scale_y), int(x2*scale_x), int(y2*scale_y)
                cv2.rectangle(display_frame, (x1, y1), (x2, y2), (0, 255, 0), 1)
            
            # Missing parts (red)
            for (x1, y1, x2, y2), conf in result_data['missing_boxes']:
                x1, y1, x2, y2 = int(x1*scale_x), int(y1*scale_y), int(x2*scale_x), int(y2*scale_y)
                cv2.rectangle(display_frame, (x1, y1), (x2, y2), (0, 0, 255), 1)
        
        return display_frame
    
    def setup_camera_optimized(self):
        """Optimized camera setup"""
        cap = cv2.VideoCapture(self.source)
        
        # Optimized camera settings
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cap.set(cv2.CAP_PROP_FPS, 60)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Minimize lag
        
        # Additional optimizations
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc('M', 'J', 'P', 'G'))
        
        return cap
    
    def display_worker(self):
        """Separate thread for display"""
        while not self.stop_display:
            try:
                vis_frame = self.display_queue.get(timeout=0.1)
                cv2.imshow('Production Assembly Detection', vis_frame)
                key = cv2.waitKey(1) & 0xFF
                
                if key == ord('q') or key == 27:
                    self.stop_display = True
                elif key == ord('b'):
                    self.show_boxes = not self.show_boxes
                    
            except:
                continue
    
    def run_realtime_detection(self):
        """Optimized real-time detection"""
        if not self.is_camera:
            print("Real-time mode requires camera input")
            return
        
        cap = self.setup_camera_optimized()
        
        if not cap.isOpened():
            print(f"Error: Cannot open camera {self.source}")
            return
        
        # Start display thread
        self.display_thread = threading.Thread(target=self.display_worker)
        self.display_thread.daemon = True
        self.display_thread.start()
        
        print(f"🚀 Real-time detection started")
        print(f"Controls: 'q' to quit, 'b' to toggle boxes")
        print("-" * 50)
        
        frame_count = 0
        start_time = time.time()
        
        try:
            while not self.stop_display:
                ret, frame = cap.read()
                if not ret:
                    print("Error reading from camera")
                    break
                
                self.frame_counter += 1
                
                # Process every nth frame
                if self.frame_counter % self.frame_skip == 0:
                    result_data = self.process_frame_fast(frame)
                    self.last_result = result_data
                    
                    # Log status changes
                    if result_data['is_stable']:
                        status = result_data['status']
                        if not self.detection_log or self.detection_log[-1]['status'] != status:
                            timestamp = time.strftime("%H:%M:%S")
                            log_entry = {
                                'timestamp': timestamp,
                                'status': status,
                                'present': result_data['present_count'],
                                'missing': result_data['missing_count']
                            }
                            self.detection_log.append(log_entry)
                            print(f"[{timestamp}] {status} (P:{result_data['present_count']} M:{result_data['missing_count']}) FPS:{result_data['avg_fps']:.0f}")
                
                else:
                    # Use cached result
                    result_data = self.last_result or {'status': 'CHECKING', 'is_stable': False, 'present_count': 0, 'missing_count': 0, 'present_boxes': [], 'missing_boxes': [], 'avg_fps': 0}
                
                # Create display frame
                vis_frame = self.draw_results_fast(frame, result_data)
                
                # Send to display thread (non-blocking)
                if not self.display_queue.full():
                    self.display_queue.put(vis_frame)
                
                frame_count += 1
        
        except KeyboardInterrupt:
            print("\nStopped by user")
        
        finally:
            self.stop_display = True
            if self.display_thread:
                self.display_thread.join(timeout=1)
            
            cap.release()
            cv2.destroyAllWindows()
            
            # Print performance summary
            total_time = time.time() - start_time
            avg_fps = frame_count / total_time if total_time > 0 else 0
            print(f"\nPerformance Summary:")
            print(f"Total frames: {frame_count}")
            print(f"Runtime: {total_time:.1f}s")
            print(f"Average FPS: {avg_fps:.1f}")
            print(f"Status changes: {len(self.detection_log)}")

def main():
    parser = argparse.ArgumentParser(description='Optimized Production Assembly Detection')
    parser.add_argument('--model', type=str, required=True, help='Path to YOLO model')
    parser.add_argument('--source', type=int, default=0, help='Camera device number')
    parser.add_argument('--imgsz', type=int, default=640, help='Input image size')
    parser.add_argument('--skip', type=int, default=2, help='Frame skip factor')
    
    args = parser.parse_args()
    
    detector = OptimizedProductionDetector(args.model, args.source, args.imgsz)
    detector.frame_skip = args.skip
    
    print(f"Optimized Production Assembly Detection")
    print(f"Model: {args.model}")
    print(f"Camera: {args.source}")
    print(f"Image size: {args.imgsz}")
    print(f"Frame skip: {args.skip}")
    
    detector.run_realtime_detection()

if __name__ == "__main__":
    main()
