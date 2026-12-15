import glob, os, sys, cv2, math, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ultralytics import YOLO
from app import (
    predict_yolo_multiscale, filter_detections_in_zone, filter_bolt_sized_detections,
    filter_quality_detections, deduplicate_detections_nms, get_view_detection_config,
    get_inference_imgsz, CHASSIS_CHECKPOINTS, map_detections_to_checkpoints,
    inspect_frame_yolo,
)

model = YOLO('ws/lhs_best.pt')
view_cfg = get_view_detection_config('LHS')
cps = {cp['id']: cp for cp in CHASSIS_CHECKPOINTS['LHS'] if cp['status'] == 'Common'}
miss_ids = [5, 8, 9, 10, 13]
clusters = {i: [] for i in miss_ids}
imgs = sorted(glob.glob('uploads/upload_20260525_*.jpg'))[-10:]

for img_path in imgs:
    frame = cv2.imread(img_path)
    if frame is None:
        continue
    imgsz = get_inference_imgsz('ws/lhs_best.pt', 1280, frame.shape)
    raw = predict_yolo_multiscale(model, frame, 0.018, imgsz, 'cpu')
    dets = deduplicate_detections_nms(
        filter_quality_detections(
            filter_bolt_sized_detections(
                filter_detections_in_zone(raw, 'LHS')),
            'LHS'),
        view_cfg.get('iou_nms', 0.35))
    for cp_id in miss_ids:
        rx, ry = cps[cp_id]['roi']
        for d in dets:
            cx, cy = d['bbox'][0], d['bbox'][1]
            dist = math.hypot(cx - rx, cy - ry)
            if dist < 0.35:
                clusters[cp_id].append((cx, cy, d['confidence'], dist))

print('Near-miss clusters:')
suggested = {}
for cp_id in miss_ids:
    rx, ry = cps[cp_id]['roi']
    pts = clusters[cp_id]
    print(f'\n#{cp_id} ROI=({rx:.3f},{ry:.3f}) near_dets={len(pts)}')
    if pts:
        pts.sort(key=lambda x: x[3])
        for p in pts[:4]:
            print(f'  ({p[0]:.3f},{p[1]:.3f}) conf={p[2]:.2f} dist={p[3]:.3f}')
        mc = float(np.median([p[0] for p in pts[:12]]))
        my = float(np.median([p[1] for p in pts[:12]]))
        suggested[cp_id] = (mc, my)
        print(f'  suggested=({mc:.3f},{my:.3f})')

print('\nSuggested factory_rois updates:', suggested)

print('\nPer-image RFQ match with current pipeline:')
for img_path in imgs[-5:]:
    frame = cv2.imread(img_path)
    imgsz = get_inference_imgsz('ws/lhs_best.pt', 1280, frame.shape)
    _, cps_r, dets, counts, _, _, _ = inspect_frame_yolo(
        frame.copy(), model, 'LHS', conf=0.018, imgsz=imgsz)
    print(f'  {os.path.basename(img_path)[:40]}: RFQ={counts.get("RFQ Matched")}/11 shown={len(dets)}')
