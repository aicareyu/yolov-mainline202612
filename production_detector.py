"""
Production assembly detector — uses the same tuned pipeline as the web UI (app.py).
Supports camera, video file, image folder, LHS/RHS/TOP views, ws/ weights.
"""
import argparse
import glob
import os
import sys
import time
from collections import deque

import cv2
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import app as app_module
from app import (
    DEFAULT_VIEW_WEIGHTS,
    _DetectFilterEngine,
    _station_view_engine,
    get_inference_imgsz,
    inspect_frame_yolo,
    load_calibrated_checkpoints,
)
from checkpoint_calibration import COMMON_COUNTS, get_view_detection_config


class ProductionAssemblyDetector:
    def __init__(self, model_path, source=0, imgsz=1280, camera_view='LHS'):
        self.camera_view = camera_view.upper()
        if model_path in (None, '', 'auto'):
            model_path = DEFAULT_VIEW_WEIGHTS.get(
                self.camera_view, DEFAULT_VIEW_WEIGHTS['LHS'])
        self.model_path = model_path
        engine, load_error = _station_view_engine(model_path)
        if engine is None:
            raise RuntimeError(load_error or "Model loading failed.")
        self.model = _DetectFilterEngine(engine)
        self.source = source
        self.imgsz = imgsz
        self.is_camera = isinstance(source, int)
        self.is_video = (
            isinstance(source, str)
            and source.lower().endswith(('.mp4', '.avi', '.mov', '.mkv'))
        )

        view_cfg = get_view_detection_config(self.camera_view)
        self.confidence_threshold = view_cfg.get('conf_default', 0.015)
        self.rfq_total = COMMON_COUNTS.get(self.camera_view, 11)
        self.min_rfq_matched = self.rfq_total

        self.decision_history = deque(maxlen=5)
        self.stable_threshold = 3
        self.fps_counter = deque(maxlen=30)
        self.detection_log = []

        self.font = cv2.FONT_HERSHEY_SIMPLEX
        self.show_boxes = True

        app_module.CHASSIS_CHECKPOINTS = load_calibrated_checkpoints()

    def process_frame(self, frame):
        """Run tuned YOLO + RFQ checkpoint pipeline on one frame."""
        start_time = time.time()
        imgsz = get_inference_imgsz(self.model_path, self.imgsz, frame.shape)

        annotated, checkpoint_results, detections, counts, verdict, _, _ = (
            inspect_frame_yolo(
                frame, self.model, self.camera_view,
                conf=self.confidence_threshold, imgsz=imgsz))

        rfq_matched = counts.get('RFQ Matched', 0)
        missing_count = counts.get('Missing', 0)
        present_count = rfq_matched
        not_detected = counts.get('Not Detected', 0)

        if (verdict == 'OK'
                and missing_count == 0
                and rfq_matched >= self.min_rfq_matched):
            current_status = 'ALL_PARTS_PRESENT'
        else:
            current_status = 'PARTS_MISSING'

        self.decision_history.append(current_status)
        if len(self.decision_history) >= 3:
            stable_status = max(set(self.decision_history),
                                key=self.decision_history.count)
            is_stable = (self.decision_history.count(stable_status)
                         >= self.stable_threshold)
        else:
            stable_status = current_status
            is_stable = False

        inference_time = time.time() - start_time
        self.fps_counter.append(1.0 / inference_time if inference_time > 0 else 0)

        if not self.show_boxes:
            annotated = frame.copy()

        return {
            'status': stable_status,
            'current_status': current_status,
            'is_stable': is_stable,
            'verdict': verdict,
            'present_count': present_count,
            'missing_count': missing_count,
            'not_detected': not_detected,
            'rfq_matched': rfq_matched,
            'rfq_total': self.rfq_total,
            'bolts_shown': len(detections),
            'annotated': annotated,
            'checkpoint_results': checkpoint_results,
            'inference_time': inference_time,
            'avg_fps': float(np.mean(self.fps_counter)) if self.fps_counter else 0,
        }

    def draw_results(self, frame, result_data):
        """Overlay production status bar on pipeline-annotated frame."""
        vis_frame = result_data.get('annotated', frame.copy())
        if not self.show_boxes:
            vis_frame = frame.copy()

        status = result_data['status']
        status_color = (0, 255, 0) if status == 'ALL_PARTS_PRESENT' else (0, 0, 255)

        h, w = vis_frame.shape[:2]
        bar_y = h - 90
        cv2.rectangle(vis_frame, (10, bar_y), (w - 10, h - 10), (0, 0, 0), -1)
        cv2.rectangle(vis_frame, (10, bar_y), (w - 10, h - 10), status_color, 2)

        status_text = status.replace('_', ' ')
        cv2.putText(vis_frame, status_text, (25, bar_y + 30),
                    self.font, 0.9, status_color, 2)

        stability = 'STABLE' if result_data['is_stable'] else 'CHECKING...'
        cv2.putText(vis_frame, stability, (25, bar_y + 55),
                    self.font, 0.6, (255, 255, 255), 1)

        info = (f"RFQ: {result_data['rfq_matched']}/{result_data['rfq_total']}  "
                f"Bolts: {result_data['bolts_shown']}  "
                f"Missing: {result_data['missing_count']}  "
                f"FPS: {result_data['avg_fps']:.1f}  "
                f"View: {self.camera_view}")
        cv2.putText(vis_frame, info, (25, bar_y + 75),
                    self.font, 0.5, (255, 255, 255), 1)

        ts = time.strftime('%H:%M:%S')
        cv2.putText(vis_frame, ts, (w - 130, bar_y + 30),
                    self.font, 0.7, (255, 255, 255), 2)
        return vis_frame

    def setup_input_source(self):
        if self.is_camera:
            cap = cv2.VideoCapture(self.source)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 3840)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 2160)
            return cap, 'camera'
        if self.is_video:
            return cv2.VideoCapture(self.source), 'video'
        return None, 'images'

    def run_production_detection(self, save_output=False, output_path=None):
        cap, source_type = self.setup_input_source()

        if source_type in ('camera', 'video') and not cap.isOpened():
            print(f'Error: Cannot open source {self.source}')
            return

        print('Starting production assembly detection (tuned pipeline)...')
        print(f'  Source: {self.source} ({source_type})')
        print(f'  View:   {self.camera_view}')
        print(f'  Model:  {self.model_path}')
        print(f'  imgsz:  {self.imgsz}  conf: {self.confidence_threshold}')
        print(f'  RFQ:    need {self.min_rfq_matched}/{self.rfq_total} matched for PASS')
        print('-' * 60)

        out = None
        if save_output and output_path and source_type != 'images':
            if cap:
                ret, test = cap.read()
                out_size = (test.shape[1], test.shape[0]) if ret else (1920, 1080)
                if ret:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            else:
                out_size = (1920, 1080)
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(output_path, fourcc, 30.0, out_size)

        if source_type == 'images':
            self.process_images(self.source, save_output)
            return

        frame_count = 0
        start_time = time.time()
        paused = False

        try:
            while True:
                if not paused or source_type == 'camera':
                    ret, frame = cap.read()
                    if not ret:
                        print('End of stream' if source_type == 'video'
                              else 'Cannot read from camera')
                        break
                else:
                    key = cv2.waitKey(100) & 0xFF
                    if key == ord('p'):
                        paused = False
                    elif key in (ord('q'), 27):
                        break
                    continue

                result_data = self.process_frame(frame)
                vis_frame = self.draw_results(frame, result_data)

                if result_data['is_stable']:
                    ts = time.strftime('%H:%M:%S')
                    st = result_data['status']
                    if (not self.detection_log
                            or self.detection_log[-1]['status'] != st):
                        entry = {
                            'timestamp': ts,
                            'frame': frame_count,
                            'status': st,
                            'rfq': f"{result_data['rfq_matched']}/{result_data['rfq_total']}",
                        }
                        self.detection_log.append(entry)
                        print(f"[{ts}] {st} RFQ={entry['rfq']}")

                try:
                    cv2.imshow('Production Assembly Detection', vis_frame)
                except cv2.error:
                    pass

                if save_output and out:
                    out.write(vis_frame)

                key = cv2.waitKey(1) & 0xFF
                if key in (ord('q'), 27):
                    break
                if key == ord('p') and source_type == 'video':
                    paused = not paused
                elif key == ord('t'):
                    self.show_boxes = not self.show_boxes
                elif key == ord('s'):
                    name = f"assembly_{time.strftime('%Y%m%d_%H%M%S')}_{result_data['status']}.jpg"
                    cv2.imwrite(name, vis_frame)
                    print(f'Saved: {name}')

                frame_count += 1
        except KeyboardInterrupt:
            print('\nStopped by user')
        finally:
            if cap:
                cap.release()
            if out:
                out.release()
            cv2.destroyAllWindows()
            self.print_summary(frame_count, start_time)

    def process_images(self, source_path, save_output):
        if os.path.isfile(source_path):
            image_files = [source_path]
        else:
            image_files = []
            for ext in ('*.jpg', '*.jpeg', '*.png', '*.bmp',
                        '*.JPG', '*.JPEG', '*.PNG'):
                image_files.extend(glob.glob(os.path.join(source_path, ext)))
        image_files = sorted(set(image_files))
        if not image_files:
            print(f'No images in {source_path}')
            return

        print(f'Processing {len(image_files)} images...')
        for i, img_path in enumerate(image_files):
            frame = cv2.imread(img_path)
            if frame is None:
                continue
            result_data = self.process_frame(frame)
            vis = self.draw_results(frame, result_data)
            print(f"  [{i + 1}/{len(image_files)}] {os.path.basename(img_path)}: "
                  f"{result_data['status']} RFQ={result_data['rfq_matched']}/{result_data['rfq_total']}")
            if save_output:
                cv2.imwrite(f'detected_{os.path.basename(img_path)}', vis)
            cv2.imshow('Image Assembly Detection', vis)
            if cv2.waitKey(2000) & 0xFF == ord('q'):
                break
        cv2.destroyAllWindows()

    def print_summary(self, frame_count, start_time):
        elapsed = time.time() - start_time
        print(f'\nProduction Detection Summary')
        print(f'  Frames: {frame_count}  Runtime: {elapsed:.1f}s  '
              f'Avg FPS: {frame_count / elapsed:.1f}' if elapsed else '')
        print(f'  Status changes: {len(self.detection_log)}')
        for entry in self.detection_log[-10:]:
            print(f"    [{entry['timestamp']}] {entry['status']} RFQ={entry['rfq']}")


def main():
    parser = argparse.ArgumentParser(
        description='Production assembly detection (tuned ws/ pipeline)')
    parser.add_argument('--model', default='auto',
                        help='Model path or "auto" for view-specific ws/ weight')
    parser.add_argument('--view', default='LHS', choices=['LHS', 'RHS', 'TOP'],
                        help='Camera perspective')
    parser.add_argument('--source', default=0,
                        help='Camera index, video path, image path, or folder')
    parser.add_argument('--imgsz', type=int, default=1280)
    parser.add_argument('--conf', type=float, default=None,
                        help='Confidence threshold (default: per-view tuned value)')
    parser.add_argument('--min-rfq', type=int, default=None,
                        help='Min RFQ checkpoints matched for PASS (default: all)')
    parser.add_argument('--save', action='store_true')
    parser.add_argument('--output', default='production_output.mp4')
    args = parser.parse_args()

    try:
        source = int(args.source)
    except ValueError:
        source = args.source

    detector = ProductionAssemblyDetector(
        args.model, source, args.imgsz, camera_view=args.view)
    if args.conf is not None:
        detector.confidence_threshold = args.conf
    if args.min_rfq is not None:
        detector.min_rfq_matched = args.min_rfq

    detector.run_production_detection(
        save_output=args.save,
        output_path=args.output if args.save else None)


if __name__ == '__main__':
    main()
