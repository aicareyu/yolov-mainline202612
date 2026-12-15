from ultralytics import YOLO
import cv2
model = YOLO('/home/ibrahim-careyu/Desktop/Work/yolov5-Mainline/besty11-1280-1.pt')
frame = cv2.imread('/home/ibrahim-careyu/Desktop/Work/yolov5-Mainline/630.png')

# Try multiple confidence levels
for conf in [0.1, 0.3, 0.5, 0.7]:
    results = model(frame, conf=conf)
    print(f"Confidence {conf}: {len(results[0].boxes)} detections")
    
    if len(results[0].boxes) > 0:
        for box in results[0].boxes:
            cls = int(box.cls[0])
            confidence = box.conf[0].cpu().numpy()
            print(f"  Class: {model.names[cls]} | Conf: {confidence:.3f}")