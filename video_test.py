import cv2
import numpy as np
import time
from ultralytics import YOLO

class VideoAssemblyDetector:
    def __init__(self, model_path):
        self.model = YOLO(model_path)
        self.confidence_threshold = 0.3
        self.font = cv2.FONT_HERSHEY_SIMPLEX
        
    def process_frame(self, frame):
        """Process single frame and return results"""
        # Run detection
        results = self.model(frame, conf=self.confidence_threshold, verbose=False)
        
        present_count = 0
        missing_count = 0
        present_boxes = []
        missing_boxes = []
        
        for box in results[0].boxes:
            class_id = int(box.cls[0])
            confidence = box.conf[0].cpu().numpy()
            bbox = box.xyxy[0].cpu().numpy()
            
            if class_id == 1:  # Present
                present_count += 1
                present_boxes.append((bbox, confidence))
            elif class_id == 0:  # Missing
                missing_count += 1
                missing_boxes.append((bbox, confidence))
        
        # Calculate status
        if missing_count > 0:
            status = "PARTS_MISSING"
            status_color = (0, 0, 255)
        elif 12 <= present_count <= 20:
            status = "ALL_PARTS_PRESENT"
            status_color = (0, 255, 0)
        elif present_count < 12:
            status = "PARTS_MISSING"
            status_color = (0, 0, 255)
        else:
            status = "UNCERTAIN"
            status_color = (0, 255, 255)
        
        return status, present_count, missing_count, present_boxes, missing_boxes, status_color
    
    def draw_results(self, frame, status, present_count, missing_count, 
                    present_boxes, missing_boxes, status_color, frame_num):
        """Draw results on frame"""
        vis_frame = frame.copy()
        
        # Draw detection boxes
        for (x1, y1, x2, y2), conf in present_boxes:
            cv2.rectangle(vis_frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
            cv2.putText(vis_frame, f'P:{conf:.2f}', (int(x1), int(y1)-10), 
                       self.font, 0.5, (0, 255, 0), 1)
        
        for (x1, y1, x2, y2), conf in missing_boxes:
            cv2.rectangle(vis_frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 2)
            cv2.putText(vis_frame, f'M:{conf:.2f}', (int(x1), int(y1)-10), 
                       self.font, 0.5, (0, 0, 255), 1)
        
        # Status overlay
        cv2.rectangle(vis_frame, (10, 10), (600, 100), (0, 0, 0), -1)
        cv2.rectangle(vis_frame, (10, 10), (600, 100), status_color, 2)
        
        cv2.putText(vis_frame, status, (20, 40), self.font, 1, status_color, 2)
        cv2.putText(vis_frame, f'Frame: {frame_num}', (20, 65), self.font, 0.6, (255, 255, 255), 1)
        cv2.putText(vis_frame, f'P:{present_count} M:{missing_count}', (20, 85), 
                   self.font, 0.6, (255, 255, 255), 1)
        
        return vis_frame

def test_video(video_path, model_path, output_video=None, process_every_n_frames=1):
    """
    Test assembly detection on video file
    
    Args:
        video_path: Path to input video
        model_path: Path to YOLO model
        output_video: Optional path to save output video
        process_every_n_frames: Process every Nth frame (1=all frames, 5=every 5th frame)
    """
    
    detector = VideoAssemblyDetector(model_path)
    
    # Open input video
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        print(f"Error: Cannot open video {video_path}")
        return
    
    # Get video properties
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"Video loaded: {total_frames} frames, {fps} FPS, {width}x{height}")
    
    # Setup output video writer if requested
    out = None
    if output_video:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_video, fourcc, fps, (width, height))
    
    frame_num = 0
    processed_frames = 0
    
    print("\nProcessing video...")
    print("Controls: 'q' to quit, 'p' to pause/resume, SPACE to step frame")
    print("-" * 60)
    
    paused = False
    step_mode = False
    
    start_time = time.time()
    
    while True:
        if not paused or step_mode:
            ret, frame = cap.read()
            if not ret:
                print("End of video reached")
                break
            
            step_mode = False
        else:
            # If paused, just wait
            time.sleep(0.1)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('p'):
                paused = False
            elif key == ord('q'):
                break
            elif key == ord(' '):
                step_mode = True
            continue
        
        # Process every Nth frame
        if frame_num % process_every_n_frames == 0:
            # Process frame
            status, present_count, missing_count, present_boxes, missing_boxes, status_color = detector.process_frame(frame)
            
            # Create visualization
            vis_frame = detector.draw_results(frame, status, present_count, missing_count,
                                            present_boxes, missing_boxes, status_color, frame_num)
            
            # Print progress
            if processed_frames % 30 == 0:  # Every 30 processed frames
                elapsed = time.time() - start_time
                print(f"Frame {frame_num}/{total_frames} | {status} | P:{present_count} M:{missing_count} | {elapsed:.1f}s")
            
            processed_frames += 1
        else:
            # Skip processing, just show original frame with frame counter
            vis_frame = frame.copy()
            cv2.putText(vis_frame, f'Frame: {frame_num} (SKIPPED)', (20, 40), 
                       detector.font, 1, (128, 128, 128), 2)
        
        # Display frame
        cv2.imshow('Video Assembly Detection', vis_frame)
        
        # Write to output video if enabled
        if out:
            out.write(vis_frame)
        
        # Handle key presses
        key = cv2.waitKey(30) & 0xFF  # 30ms delay for smooth playback
        if key == ord('q'):
            break
        elif key == ord('p'):
            paused = not paused
            print("PAUSED" if paused else "RESUMED")
        elif key == ord(' '):
            step_mode = True
            paused = True
        
        frame_num += 1
    
    # Cleanup
    cap.release()
    if out:
        out.release()
        print(f"Output video saved: {output_video}")
    
    cv2.destroyAllWindows()
    
    total_time = time.time() - start_time
    print(f"\nProcessing complete:")
    print(f"Total frames: {frame_num}")
    print(f"Processed frames: {processed_frames}")
    print(f"Total time: {total_time:.2f}s")
    print(f"Average FPS: {processed_frames/total_time:.2f}")

def main():
    # Configuration
    VIDEO_PATH = "/home/ibrahim-careyu/Desktop/Work/yolov5-Mainline/assembly_video.mp4"  # Replace with your video file
    MODEL_PATH = "/home/ibrahim-careyu/Desktop/Work/yolov5-Mainline/besty11-1280-1.pt"   # Replace with your model file
    OUTPUT_VIDEO = "output_detection.mp4"  # Optional: save results
    
    # Process every frame (1) or every Nth frame (5, 10, etc.) for speed
    PROCESS_EVERY_N_FRAMES = 1
    
    print(f"Testing video: {VIDEO_PATH}")
    print(f"Using model: {MODEL_PATH}")
    print(f"Processing every {PROCESS_EVERY_N_FRAMES} frame(s)")
    
    test_video(VIDEO_PATH, MODEL_PATH, OUTPUT_VIDEO, PROCESS_EVERY_N_FRAMES)

if __name__ == "__main__":
    main()