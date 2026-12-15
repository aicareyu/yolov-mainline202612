import cv2
import time
from ultralytics import YOLO

def diagnose_video_processing(video_path, model_path):
    print("Diagnosing video processing issues...")
    
    # Test 1: Can we read the video properly?
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("❌ Cannot open video")
        return
    
    print("✅ Video opened successfully")
    
    # Test 2: Can we read frames?
    for i in range(5):
        ret, frame = cap.read()
        if not ret:
            print(f"❌ Cannot read frame {i}")
            break
        print(f"✅ Frame {i} read: {frame.shape}")
    
    cap.release()
    
    # Test 3: Test YOLO model loading
    print("\nTesting YOLO model...")
    try:
        model = YOLO(model_path)
        print("✅ Model loaded successfully")
    except Exception as e:
        print(f"❌ Model loading failed: {e}")
        return
    
    # Test 4: Test inference speed on single frame
    cap = cv2.VideoCapture(video_path)
    ret, test_frame = cap.read()
    cap.release()
    
    if ret:
        print("\nTesting inference speed...")
        start_time = time.time()
        results = model(test_frame, conf=0.3, verbose=False)
        inference_time = time.time() - start_time
        print(f"✅ Inference time: {inference_time:.3f} seconds")
        print(f"   Detections: {len(results[0].boxes)}")
        
        if inference_time > 2.0:
            print("⚠️  Inference is very slow - this will cause frame processing issues")
    
    print("\nDiagnosis complete.")

def simple_frame_test(video_path, model_path):
    """Process just first 10 frames to test"""
    model = YOLO(model_path)
    cap = cv2.VideoCapture(video_path)
    
    print("Processing first 10 frames only...")
    
    for frame_num in range(10):
        ret, frame = cap.read()
        if not ret:
            print(f"Cannot read frame {frame_num}")
            break
            
        print(f"Processing frame {frame_num}...")
        start_time = time.time()
        
        # YOLO inference
        results = model(frame, conf=0.3, verbose=False)
        inference_time = time.time() - start_time
        
        # Count detections
        present_count = sum(1 for box in results[0].boxes if int(box.cls[0]) == 1)
        missing_count = sum(1 for box in results[0].boxes if int(box.cls[0]) == 0)
        
        print(f"  Frame {frame_num}: P:{present_count} M:{missing_count} Time:{inference_time:.3f}s")
        
        # Show frame (optional)
        small_frame = cv2.resize(frame, (960, 540))  # Smaller for faster display
        cv2.imshow('Frame Test', small_frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    VIDEO_PATH = "/home/ibrahim-careyu/Desktop/Work/yolov5-Mainline/assembly_video.mp4"
    MODEL_PATH = "/home/ibrahim-careyu/Desktop/Work/yolov5-Mainline/besty11-1280-1.pt"
    
    # Run diagnosis
    diagnose_video_processing(VIDEO_PATH, MODEL_PATH)
    
    # Test first 10 frames
    print("\n" + "="*50)
    simple_frame_test(VIDEO_PATH, MODEL_PATH)