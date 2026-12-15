import argparse
import time

import cv2
from ultralytics import YOLO


def console_detector_with_save(source, model_path, output_path=None):
    """Console detector that saves camera output to video."""
    model = YOLO(model_path)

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

    # Setup based on source type
    if is_camera:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
        cap.set(cv2.CAP_PROP_FPS, 30)
        width, height, fps = 1920, 1080, 30
        total_frames = "∞"
    else:
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(f"Video: {total_frames} frames at {fps} FPS")

    # Setup output video writer
    out = None
    if output_path:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        print(f"Saving annotated output to: {output_path}")
        if not out.isOpened():
            print("Warning: Could not open output video writer")
            out = None

    print("Press Ctrl+C to stop")
    print("-" * 60)

    frame_num = 0
    start_time = time.time()
    last_status = None

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                if is_camera:
                    print("Camera disconnected")
                else:
                    print("End of video")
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

            # Create annotated frame for saving
            if out:
                vis_frame = frame.copy()

                # Draw detection boxes
                for box in results[0].boxes:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    conf = box.conf[0].cpu().numpy()
                    class_id = int(box.cls[0])

                    # Color and label
                    if class_id == 1:  # Present
                        color = (0, 255, 0)
                        label = f"Present {conf:.2f}"
                    else:  # Missing
                        color = (0, 0, 255)
                        label = f"Missing {conf:.2f}"

                    # Draw box and label
                    cv2.rectangle(vis_frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
                    cv2.putText(vis_frame, label, (int(x1), int(y1) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

                # Add status overlay with timestamp
                current_time = time.strftime("%H:%M:%S")
                cv2.rectangle(vis_frame, (10, 10), (700, 100), (0, 0, 0), -1)
                cv2.rectangle(vis_frame, (10, 10), (700, 100), status_color, 3)

                # Status text
                cv2.putText(vis_frame, status, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, status_color, 2)
                cv2.putText(
                    vis_frame,
                    f"Frame: {frame_num} | {current_time}",
                    (20, 65),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    1,
                )
                cv2.putText(
                    vis_frame,
                    f"Present: {present_count}  Missing: {missing_count}",
                    (20, 85),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    1,
                )

                # Write annotated frame to video
                out.write(vis_frame)

            # Console output
            current_time = time.strftime("%H:%M:%S")

            if is_camera:
                # Print on status change or every 30 frames for camera
                if status != last_status or frame_num % 30 == 0:
                    elapsed = time.time() - start_time
                    fps_actual = frame_num / elapsed if elapsed > 0 else 0
                    print(
                        f"[{current_time}] Frame {frame_num:4d} | {status:17} | P:{present_count:2d} M:{missing_count:2d} | {fps_actual:5.1f} fps"
                    )

                    # Save still frame on status change
                    if status != last_status and frame_num > 0:
                        timestamp = time.strftime("%Y%m%d_%H%M%S")
                        filename = f"camera_{timestamp}_{status}.jpg"
                        cv2.imwrite(filename, frame)
                        print(f"  -> Still saved: {filename}")
            else:
                # Print every 100 frames for video
                if frame_num % 100 == 0:
                    elapsed = time.time() - start_time
                    fps_actual = frame_num / elapsed if elapsed > 0 else 0
                    progress = (frame_num / total_frames) * 100 if total_frames != "∞" else 0
                    print(
                        f"Frame {frame_num:4d}/{total_frames} ({progress:5.1f}%) | {status:17} | P:{present_count:2d} M:{missing_count:2d} | {fps_actual:5.1f} fps"
                    )

            last_status = status
            frame_num += 1

    except KeyboardInterrupt:
        print("\nStopped by user")

    finally:
        cap.release()
        if out:
            out.release()

        total_time = time.time() - start_time
        print("\nSession complete:")
        print(f"Frames processed: {frame_num}")
        print(f"Total runtime: {total_time:.2f}s")
        print(f"Average FPS: {frame_num / total_time:.2f}")
        if output_path:
            print(f"Video output saved: {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Console Assembly Detection with Video Save")
    parser.add_argument("--model", type=str, required=True, help="Path to YOLO model")
    parser.add_argument("--source", default="0", help="Camera device or video file")
    parser.add_argument("--output", type=str, required=True, help="Output video path")

    args = parser.parse_args()
    console_detector_with_save(args.source, args.model, args.output)
