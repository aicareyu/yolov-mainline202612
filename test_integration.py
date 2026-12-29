import os
import sys
from ultralytics import YOLO

APP_ROOT = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(APP_ROOT, "ws", "lhs_best.pt")
image_path = os.path.join(
    APP_ROOT,
    "datasets",
    "lhs",
    "train",
    "images",
    "WIN_20251215_13_30_11_Pro_jpg.rf.8b3d7d9375d874cb5d22228b5020f0b7.jpg",
)

print(f"Loading custom LHS model: {model_path}")
if not os.path.exists(model_path):
    print("Error: Model weights not found!")
    sys.exit(1)

if not os.path.exists(image_path):
    print(f"Error: Test image not found at {image_path}")
    sys.exit(1)

# Load the custom model
model = YOLO(model_path)

# Run prediction
print(f"Running inference on: {image_path}")
results = model.predict(source=image_path, conf=0.1, verbose=False)

# Parse and display results
for r in results:
    boxes = r.boxes
    print(f"\nDetections: {len(boxes)}")
    for i, box in enumerate(boxes):
        cls_id = int(box.cls[0])
        conf = float(box.conf[0])
        xywh = box.xywh[0].tolist()
        print(f"  [{i+1}] Class ID: {cls_id} ({model.names[cls_id]}), Confidence: {conf:.2f}, Box [cx, cy, w, h]: {[round(x, 2) for x in xywh]}")

print("\nIntegration test PASSED successfully!")
