import cv2
import time
from ultralytics import YOLO

def process_and_save_video(video_path, model_path, output_path):
    model = YOLO(model_path)
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        print(f"Error: Cannot open video {video_path}")
        return
    
    # Get video properties
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # Setup video writer for output
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (1280, 720))  # Save at processed resolution
    
    if not out.isOpened():
        print(f"Error: Cannot create output video {output_path}")
        cap.release()
        return
    
    print(f"Processing {total_frames} frames and saving to {output_path}")
    
    frame_num = 0
    start_time = time.time()
    
    # Results tracking
    results_summary = {
        'all_parts_present': 0,
        'parts_missing': 0,
        'total_frames': 0
    }
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Resize frame for processing
        frame_small = cv2.resize(frame, (1280, 720))
        
        # Run YOLO detection
        results = model(frame_small, conf=0.3, verbose=False)
        
        # Count detections
        present_count = sum(1 for box in results[0].boxes if int(box.cls[0]) == 1)
        missing_count = sum(1 for box in results[0].boxes if int(box.cls[0]) == 0)
        
        # Determine assembly status
        if missing_count > 0:
            status = "PARTS_MISSING"
            status_color = (0, 0, 255)  # Red
            results_summary['parts_missing'] += 1
        elif 12 <= present_count <= 20:
            status = "ALL_PARTS_PRESENT"
            status_color = (0, 255, 0)  # Green
            results_summary['all_parts_present'] += 1
        else:
            status = "PARTS_MISSING"
            status_color = (0, 0, 255)  # Red
            results_summary['parts_missing'] += 1
        
        results_summary['total_frames'] += 1
        
        # Create annotated frame
        annotated_frame = frame_small.copy()
        
        # Draw detection boxes
        for box in results[0].boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            conf = box.conf[0].cpu().numpy()
            class_id = int(box.cls[0])
            
            if class_id == 1:  # Present
                color = (0, 255, 0)  # Green
                label = f'Present {conf:.2f}'
            else:  # Missing
                color = (0, 0, 255)  # Red
                label = f'Missing {conf:.2f}'
            
            # Draw bounding box
            cv2.rectangle(annotated_frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
            
            # Draw label
            cv2.putText(annotated_frame, label, (int(x1), int(y1)-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        
        # Add status overlay
        cv2.rectangle(annotated_frame, (10, 10), (600, 100), (0, 0, 0), -1)  # Black background
        cv2.rectangle(annotated_frame, (10, 10), (600, 100), status_color, 3)  # Colored border
        
        # Status text
        cv2.putText(annotated_frame, status, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, status_color, 2)
        cv2.putText(annotated_frame, f'Frame: {frame_num}/{total_frames}', (20, 65), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        cv2.putText(annotated_frame, f'Present: {present_count}  Missing: {missing_count}', 
                   (20, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        
        # Write annotated frame to output video
        out.write(annotated_frame)
        
        # Print progress
        if frame_num % 100 == 0:
            elapsed = time.time() - start_time
            fps_actual = frame_num / elapsed if elapsed > 0 else 0
            progress = (frame_num / total_frames) * 100
            print(f"Frame {frame_num:4d}/{total_frames} ({progress:5.1f}%) | {status:17} | P:{present_count:2d} M:{missing_count:2d} | {fps_actual:5.1f} fps")
        
        frame_num += 1
    
    # Cleanup
    cap.release()
    out.release()
    
    # Final summary
    total_time = time.time() - start_time
    print(f"\n{'='*60}")
    print(f"VIDEO PROCESSING COMPLETE")
    print(f"{'='*60}")
    print(f"Input video:            {video_path}")
    print(f"Output video:           {output_path}")
    print(f"Total frames processed: {results_summary['total_frames']}")
    print(f"All parts present:      {results_summary['all_parts_present']} ({results_summary['all_parts_present']/results_summary['total_frames']*100:.1f}%)")
    print(f"Parts missing:          {results_summary['parts_missing']} ({results_summary['parts_missing']/results_summary['total_frames']*100:.1f}%)")
    print(f"Processing time:        {total_time:.2f} seconds")
    print(f"Average FPS:            {results_summary['total_frames']/total_time:.2f}")
    
    print(f"\nAnnotated video saved: {output_path}")

# Run the processing
VIDEO_PATH = "/home/ibrahim-careyu/Desktop/Work/yolov5-Mainline/assembly_video.mp4"
MODEL_PATH = "/home/ibrahim-careyu/Desktop/Work/yolov5-Mainline/besty11-1280-1.pt"
OUTPUT_PATH = "/home/ibrahim-careyu/Desktop/Work/yolov5-Mainline/assembly_detected.mp4"

process_and_save_video(VIDEO_PATH, MODEL_PATH, OUTPUT_PATH)