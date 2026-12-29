# Station inspection runtime contract

This document records the inspection behavior that a future runtime replacement has to preserve. It describes the code as it is. The automated checks in `tests/test_station_inspection_contract.py` characterize that behavior. They do not measure detection accuracy, and they do not decide commercial licensing.

Checked against the source on 18 December 2026.

## 1. Model selection

Verified in source and covered by tests.

| Request | Function | Result |
| --- | --- | --- |
| Analyze, any view | `select_station_model(..., kind="analyze")` | `ws/best0-3.pt` via `ANALYZE_WEIGHTS` |
| LHS view | `select_station_model("LHS", ..., "view")` | `ws/lhs_best.pt` |
| RHS view | same | `ws/rhs_best.pt` |
| TOP view | same | `ws/top_best.pt` |
| Unknown view | `DEFAULT_VIEW_WEIGHTS.get(view) or FALLBACK_WEIGHTS` | `ws/bestyolo11-640.pt` |
| `None`, `""`, or `"auto"` | `resolve_model_path()` | the default above |
| Existing file path | `resolve_model_path()` | that file |
| Bare filename whose file exists in the model directory | `resolve_model_path()` | that model-directory file |
| Any other text | `resolve_model_path()` | the text unchanged, even when no file exists |

`get_available_models()` lists only entries in `STATION_MODEL_FILES` whose path passes `os.path.isfile`. The list order is LHS, TOP, RHS, `best0-3.pt`, `bestyolo11-640.pt`.

A known view whose weight file is absent does not switch to the fallback inside `select_station_model()`. The route later rejects a path that is not a file. Project `modelPath` is not read by these functions.

## 2. Loader paths

Verified in source and covered by tests. No real checkpoint is opened by the tests.

`load_detection_model()`:

1. Returns the cached object in `_ANALYZE_MODEL_CACHE` when the absolute path was loaded before.
2. Calls `_checkpoint_is_yolov5()`, which unpickles the file and returns true when the stored class module starts with `models.yolo`. Any exception returns false.
3. True builds `YoloV5Adapter`.
4. False constructs `ultralytics.YOLO`.
5. A `TypeError` whose message contains `verbose` falls back to `YoloV5Adapter`. Any other `TypeError` propagates.

`_preload_analyze_model()` calls `load_detection_model(ANALYZE_WEIGHTS)` and swallows exceptions.

Runtime resolution, the cached loader, and the inspection engine are three different steps.

`POST /analyze` (`analyze_image()`) does not call `load_detection_model()`. It resolves family `yolo_style`, purpose `analyze`, task `detection`, and model version `station` through `_ANALYZE_RUNTIME_FACTORY`. Weight selection stays `select_station_model(..., kind="analyze")`, which is `ws/best0-3.pt` unless an explicit existing file is requested. The factory's compatibility adapter calls `load_detection_model()`, and that function still stores the engine in `_ANALYZE_MODEL_CACHE`. The route passes that cached engine to `inspect_frame_yolo()` with image size 1280 and `single_scale=True`, after `_downscale_bgr(..., 1920)`. It does not use `_DetectFilterEngine`. A factory failure returns an error and does not inspect, and it does not call DINOv2 or Florence-2.

`POST /detect` (`detect_objects()`) does not call `load_detection_model()`. It resolves family `yolo_style`, purpose `view`, task `detection`, and model version `station` through `_VIEW_RUNTIME_FACTORY`. That instance is not the analyze factory. Its adapter also calls `load_detection_model()`. The route passes `_DetectFilterEngine` around the cached engine to `inspect_frame_yolo()`. A factory failure returns an error and does not inspect. `production_detector.ProductionAssemblyDetector` calls `_station_view_engine()` once, then stores `_DetectFilterEngine` around that cached engine. A factory failure raises `RuntimeError` before any frame is processed.

`POST /detect_video` does not call `load_detection_model()`. It resolves family `yolo_style`, purpose `view`, task `detection`, and model version `station` through `_VIEW_RUNTIME_FACTORY` once per request, then passes the cached engine to `inspect_frame_yolo()` with `single_scale=True`. It does not use `_DetectFilterEngine`. A factory failure returns an error before the video is opened and does not inspect frames. `POST /inspect_video` stores the upload and calls `detect_video()`. `camera_simulator.inspection.inspect_rhs()` resolves the same view factory for `rhs_best.pt`, then calls `inspect_frame_yolo()` with multiscale left on and image size 1280 unless the RHS view config sets one. A factory failure raises `ProjectError` before the image is read. `BarcodeSoftwareTrigger.load_models()` resolves that factory once per LHS, TOP, and RHS weight and stores the cached engines. A factory failure raises `RuntimeError` and does not store an empty model. `inspect_view()` reuses those engines. `ProductionAssemblyDetector.__init__` resolves that same view factory once for its selected weight and passes `_DetectFilterEngine` to `inspect_frame_yolo()`. Multiscale stays on. `ALL_PARTS_PRESENT` stays in `process_frame()`. A factory failure raises `RuntimeError` and does not inspect a frame. `_preload_analyze_model()` still calls `load_detection_model()` directly.

`YoloV5Adapter` still imports vendored `models.common`, and that module imports `ultralytics` while loading.

## 3. Detection structure

`extract_yolo_detections()` reads `result.names`, `result.boxes.xywhn`, `.cls`, and `.conf`.

Each detection dict is:

- `class_id`
- `class_name`
- `class`, after `normalize_detection_class()`
- `confidence`
- `bbox` as `[center_x, center_y, width, height]` copied from the model

`boxes is None` or an empty box list returns `[]`. A box object without `.xywhn` raises `AttributeError`. The extractor does not clamp coordinates.

## 4. Preprocessing

`/analyze` passes the upload through `_downscale_bgr(..., 1920)` before inspection. A long edge at or below 1920 is unchanged. Larger images are resized with `cv2.INTER_AREA` so the long edge is 1920.

`/detect` and video pass the frame that was read. Letterbox resizing is inside the model `predict` implementation, not in the station function.

`YoloV5Adapter.predict()` converts a 3-channel BGR frame to RGB before `AutoShape`. The Ultralytics `predict` call receives the BGR frame supplied by `predict_yolo_multiscale()`.

## 5. Thresholds

From `checkpoint_calibration.VIEW_DETECTION_CONFIG`, covered by tests:

| View | Confidence | Match / loose | Second NMS IoU | Minimum view size |
| --- | --- | --- | --- | --- |
| LHS | 0.012 | 0.18 / 0.28 | 0.30 | none |
| TOP | 0.008 | 0.16 / 0.26 | 0.26 | 1536 |
| RHS | 0.018 | 0.13 / 0.24 | 0.30 | none |

`inspect_frame_yolo()` passes model IoU 0.50 for RHS and 0.45 otherwise. `predict_yolo_multiscale()` calls `predict` with `max_det=80`. `YoloV5Adapter.predict` has the same default.

Common checkpoint counts are LHS 11, TOP 3, RHS 8.

## 6. Multiscale

`predict_yolo_multiscale()` always includes `max(base_imgsz, 640)`. Unless `single_scale` is true, a long edge of at least 1920 adds 1280, and a long edge of at least 3000 also adds 1536.

`/analyze` forces `imgsz=1280` and `single_scale=True`. Video inspection also sets `single_scale=True`. `/detect`, the simulator, the barcode trigger, and `ProductionAssemblyDetector` leave multiscale enabled.

`/detect` raises the size to `imgsz_default` when the view config has one. TOP therefore stays at least 1536 on that route. `get_inference_imgsz()` can also return 1536 for a long edge of at least 3000, and 1280 for a long edge of at least 1920 or for a view-best filename.

## 7. Filter paths

Covered by tests. The paths are not the same, and this contract does not make them the same.

`YoloV5Adapter.__init__` sets `skip_bolt_filters = True`. Callers that pass that adapter to `inspect_frame_yolo()` keep only the second NMS. `POST /detect` and `ProductionAssemblyDetector` wrap the cached engine in `_DetectFilterEngine`, which reports `skip_bolt_filters = False` and forwards `predict`. The cached adapter flag stays true. Analyze, video, the simulator, and the barcode trigger pass the cached engine without that wrapper.

A model without that flag runs, in order:

- `filter_detections_in_zone()`
- `filter_bolt_sized_detections()`
- `filter_quality_detections()`
- `deduplicate_detections_nms()`

Zone limits, bolt-size limits, quality limits, and wheel-exclusion zones are the constants in `app.py`. Display afterwards drops an unmatched detection inside an exclusion zone, and can hide boxes below confidence 0.06 when the view is not `display_matched_only`.

## 8. ROI matching

`map_detections_to_checkpoints()` compares the detection center with each Common checkpoint ROI. The closest unused pair inside `match_threshold` wins. A second pass uses `match_loose` for leftovers. The checkpoint stores the detection box and confidence. The detection gains `checkpoint_id` and `checkpoint_name`.

Part NA checkpoints stay `Part NA`.

## 9. Missing and Present

`normalize_detection_class()` maps `missing`, `absent`, and `ng` to `Missing`. Any other non-empty name, including a part name, becomes `Present`. An unknown id also becomes `Present`.

A matched `Missing` detection sets the checkpoint to Missing. Any other match sets Present.

## 10. OK and NG

An unmatched Common checkpoint is `Not Detected`. It is not Missing.

An empty detection list leaves every Common checkpoint `Not Detected`. The verdict is `OK`. The image receives the text `No bolt detections at current confidence`.

The verdict is `NG` only when at least one checkpoint is Missing. `build_inspection_summary()` uses the same rule for its parts lists: OK when the missing list is empty.

These tests characterize that rule. They do not say it is the desired rule for a future model that has no Missing class.

## 11. Routes and integrations

Covered by tests with mocked inference:

- `POST /analyze` uses the analyze runtime factory and the analyze weight. Offline mode does not call DINOv2 or Florence-2. Hybrid mode calls `inspect_registered_parts()` and `florence2.get_service()` after YOLO succeeds. A load failure does not call either.
- `POST /detect` uses the view runtime factory and then `inspect_registered_parts()`. Multiscale stays on. An empty registered-part list does not change the YOLO verdict. A load failure does not produce the empty-detection banner.
- `POST /detect_video` uses the view runtime factory once per request, the view weight, and single-scale inspection on the cached engine. A load failure does not open the frame loop.
- `POST /inspect_video` stores the upload and calls `detect_video()`.
- `inspect_rhs()` uses the view runtime factory for the RHS weight. Multiscale stays on. A load failure is not an OK inspection.
- `BarcodeSoftwareTrigger.load_models()` uses the view runtime factory for LHS, TOP, and RHS. `inspect_view()` calls `inspect_frame_yolo()` with the stored engines. A load failure does not store an empty model.
- `ProductionAssemblyDetector` uses the view runtime factory once and `_DetectFilterEngine`. `ALL_PARTS_PRESENT` stays in `process_frame()`. A load failure raises `RuntimeError` before frame processing. An empty detection list that is station OK stays `PARTS_MISSING`.

DINOv2 and Florence-2 implementations are unchanged. The tests only check the call boundary.

## 12. Known inconsistencies and migration risks

- `/analyze` resolves `_ANALYZE_RUNTIME_FACTORY` and passes the cached engine to inspection. `/detect` and `ProductionAssemblyDetector` resolve `_VIEW_RUNTIME_FACTORY` and pass `_DetectFilterEngine`. `/detect_video`, `inspect_rhs()`, and barcode `load_models()` resolve that same view factory and pass the cached engine. The compatibility adapter inside either factory is what calls `load_detection_model()`. Startup preload calls `load_detection_model()` itself. Florence comparison, GPT box assist, class-name lookup, and new-part weight validation still construct `ultralytics.YOLO` directly.
- `runtime/dfine_onnx.py` is a disabled D-FINE adapter. Station routes do not construct it. `RuntimeFactory.resolve("dfine", "ws/lhs_best.pt")` for purpose `view` or `analyze` stays `unsupported_family` and does not read the package database. D-FINE execution and inference availability stay false, and its package licence stays `not_reviewed`.
- `runtime/guard.py` checks licence, integrity, compatibility, training, and execution separately. Only registry purpose calls it. `/analyze`, `/detect`, `/detect_video`, `ProductionAssemblyDetector`, the simulator, the barcode trigger, and startup preload stay on the station YOLO path. A passing guard result does not open an ONNX session or activate a package.
- The YOLOv5 adapter skips bolt, zone, and quality filters. The Ultralytics path applies them.
- A missing view file is not replaced by `bestyolo11-640.pt` at selection time. Only an unknown view name is.
- `models/common.py` imports `ultralytics` and can attempt `pip install` if that import fails.
- `ultralytics-thop` is used by FLOPs helpers, not by `predict`.
- Checkpoint files have no architecture or licence record beside them. These tests do not open them.
- Empty detections are OK. A box-only replacement that never emits `Missing` will not produce NG unless the verdict rule changes.
- The application file lives in an Ultralytics YOLOv5 tree. Separating that history from the station contract is a legal question, not a test result.
