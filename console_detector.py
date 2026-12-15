import cv2
import time
from ultralytics import YOLO

def console_only_detector(video_path, model_path, output_path):
    """Run detection without any display windows"""
    model = YOLO(model_path)
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        print(f"Error: Cannot open video {video_path}")
        return
    
    # Get video properties
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    print(f"Processing {total_frames} frames ({width}x{height} at {fps} FPS)")
    print("No display window - results will be saved to video and printed to console")
    
    # Setup output video
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    frame_num = 0
    start_time = time.time()
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # YOLO inference
            results = model(frame, conf=0.3, imgsz=1280, verbose=False)
            
            # Count detections
            present_count = sum(1 for box in results[0].boxes if int(box.cls[0]) == 1)
            missing_count = sum(1 for box in results[0].boxes if int(box.cls[0]) == 0)
            
            # Assembly status
            if missing_count > 0:
                status = "PARTS_MISSING"
                status_color = (0, 0, 255)
            elif 10 <= present_count <= 25:
                status = "ALL_PARTS_PRESENT"
                status_color = (0, 255, 0)
            else:
                status = "PARTS_MISSING"
                status_color = (0, 0, 255)
            
            # Create annotated frame (no display, just for saving)
            vis_frame = frame.copy()
            
            # Draw boxes
            for box in results[0].boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                conf = box.conf[0].cpu().numpy()
                class_id = int(box.cls[0])
                
                color = (0, 255, 0) if class_id == 1 else (0, 0, 255)
                cv2.rectangle(vis_frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
            
            # Add status overlay
            cv2.rectangle(vis_frame, (10, 10), (600, 80), (0, 0, 0), -1)
            cv2.rectangle(vis_frame, (10, 10), (600, 80), status_color, 3)
            cv2.putText(vis_frame, status, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, status_color, 2)
            cv2.putText(vis_frame, f'Frame: {frame_num} P:{present_count} M:{missing_count}', 
                       (20, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            
            # Save to output video
            out.write(vis_frame)
            
            # Console output every 100 frames
            if frame_num % 100 == 0:
                elapsed = time.time() - start_time
                fps_actual = frame_num / elapsed if elapsed > 0 else 0
                progress = (frame_num / total_frames) * 100
                print(f"Frame {frame_num:4d}/{total_frames} ({progress:5.1f}%) | {status:17} | P:{present_count:2d} M:{missing_count:2d} | {fps_actual:5.1f} fps")
            
            frame_num += 1
            
    except KeyboardInterrupt:
        print("\nStopped by user")
    
    finally:
        cap.release()
        out.release()
        
        total_time = time.time() - start_time
        print(f"\nCompleted: {frame_num} frames in {total_time:.2f}s ({frame_num/total_time:.2f} fps)")
        print(f"Output saved: {output_path}")

# Run it
console_only_detector("assembly_video.mp4", "ws/besty11-1280-1.pt", "production_session.mp4")