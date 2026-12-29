# Family-neutral model runtime architecture

This document designs one loading and inference boundary for the Flask inspection application. Stages 1–10 are implemented: the runtime package, the YOLO compatibility adapter, the factory, `POST /analyze`, `POST /detect`, `POST /detect_video`, the RHS simulator, the barcode trigger, `ProductionAssemblyDetector`, the disabled D-FINE adapter, and registry package authorization in `runtime/guard.py`. Stage 11 is not implemented.

The existing YOLOv5 and Ultralytics path is the compatibility runtime. Its commercial licence remains `restricted_pending_review`. D-FINE has a disabled ONNX adapter in `runtime/dfine_onnx.py`. Its execution stays disabled, and its licence remains `restricted_pending_review`. The package family record stays `not_reviewed`.

The station behavior that a replacement has to preserve is recorded in `docs/STATION_INSPECTION_RUNTIME_CONTRACT.md` and characterized by `tests/test_station_inspection_contract.py`. Those tests do not measure accuracy and do not decide licensing. This design does not change that rule set.

## 1. Current architecture

Station inspection selects a weight file, constructs a model object, runs `predict`, extracts boxes, then applies view filters, checkpoint matching, drawing, and an OK/NG verdict. Model construction is not one function.

### Selection

`select_station_model(camera_view, requested=None, kind="view")` in `app.py` chooses the default, then `resolve_model_path()` in `app_config.py` applies the file rules.

| Request | Result |
| --- | --- |
| `kind="analyze"` | `ws/best0-3.pt` |
| LHS, RHS, TOP | `ws/lhs_best.pt`, `ws/rhs_best.pt`, `ws/top_best.pt` |
| Unknown view | `ws/bestyolo11-640.pt` |
| `None`, `""`, `"auto"` | the default for that call |
| Existing file, bare name in the model directory, or `APP_ROOT` relative file | that file |
| Any other text | the text unchanged |

A known view whose file is absent stays on that missing path. The route rejects it when `os.path.isfile` fails. `get_available_models()` lists only `STATION_MODEL_FILES` entries that exist, in the order LHS, TOP, RHS, `best0-3.pt`, `bestyolo11-640.pt`. Project `modelPath` and the Phase 5.8 model-package registry are not read.

### Live load and inference calls

Three layers stay distinct:

1. **Runtime factory resolution.** `POST /analyze` calls `_ANALYZE_RUNTIME_FACTORY.resolve` with family `yolo_style`, purpose `analyze`, task `detection`, and model version `station`. `POST /detect`, `POST /detect_video`, the RHS simulator, the barcode trigger, and `ProductionAssemblyDetector` use `_VIEW_RUNTIME_FACTORY` with the same family, task, and model version, and purpose `view`. The production detector calls `_station_view_engine()`. The analyze factory and the view factory are separate instances. None of these callers calls `load_detection_model()` itself.
2. **Cached model loader.** `YoloCompatibilityRuntime.load()` calls `load_detection_model()`. That function keys `_ANALYZE_MODEL_CACHE` by absolute path and chooses `YoloV5Adapter` or `ultralytics.YOLO`. Startup preload still calls this function directly.
3. **Inspection engine.** `POST /analyze` passes the cached engine to `inspect_frame_yolo`. `POST /detect` and `ProductionAssemblyDetector` pass `_DetectFilterEngine` around that same kind of engine so the full filter path runs. The cached adapter object is not given a new filter flag.

| Caller | What it resolves |
| --- | --- |
| `POST /analyze` `analyze_image()` | Analyze factory, `best0-3.pt` unless an explicit existing file is requested. Image size 1280, single scale, long edge 1920. The cached engine goes to `inspect_frame_yolo` |
| `POST /detect` `detect_objects()` | View factory and the view weight. Multiscale stays on. TOP size stays at least 1536. `_DetectFilterEngine` goes to `inspect_frame_yolo` |
| `POST /detect_video` `detect_video()` | View factory, once per request, view weight, single-scale `inspect_frame_yolo` on the cached engine. `POST /inspect_video` still saves the upload and calls `detect_video()` |
| `POST /inspect_video` | Stores the upload and calls `detect_video()` |
| `camera_simulator.inspection.inspect_rhs()` | View factory, RHS weight, multiscale on, image size 1280 unless the view config sets one. The cached engine goes to `inspect_frame_yolo` |
| `barcode_software_trigger.BarcodeSoftwareTrigger.load_models()` | View factory once per view for LHS, TOP, and RHS. `inspect_view()` reuses those engines |
| `production_detector.ProductionAssemblyDetector.__init__` | View factory once, then `_DetectFilterEngine`. A load failure raises `RuntimeError` before any frame is processed. `ALL_PARTS_PRESENT` stays in `process_frame` |
| `_preload_analyze_model()` | Direct `load_detection_model(ANALYZE_WEIGHTS)` on a daemon thread when `__name__ == "__main__"` and `WERKZEUG_RUN_MAIN == "true"` |

`load_detection_model()` keys `_ANALYZE_MODEL_CACHE` by absolute path. `_checkpoint_is_yolov5()` unpickles the file and returns true when the stored class module starts with `models.yolo`. Any exception returns false. A true result builds `YoloV5Adapter`. A false result constructs `ultralytics.YOLO`. A `TypeError` whose message contains `verbose` falls back to `YoloV5Adapter`. Any other `TypeError` propagates. `_ensure_fuse_verbose_compat()` patches vendored `BaseModel.fuse` before either branch. The preload swallows exceptions.

Direct `ultralytics.YOLO` construction, without the cache and without the YOLOv5 branch:

| Caller | Role |
| --- | --- |
| `_optional_yolo_compare()` | Florence-2 comparison only. Failures return an error dict |
| `run_yolo_detection()` | Older ultralytics predict helper. Returns `(success, results_or_error)` |
| `get_class_names()` | Reads `model.names`, with a hard-coded fallback dict on exception |
| `run_yolo_detections_for_boxes()` | Box locations used with the GPT status path |
| `new_part_workflow.validate_weights()` | Promotion check. Runs `predict` on a dummy frame |

`YoloV5Adapter` imports `models.common`. That module imports `ultralytics` and, if the import fails, runs `os.system("pip install -U ultralytics")`. The adapter sets `skip_bolt_filters = True`, converts a 3-channel BGR frame to RGB, and returns an object with `names` and `boxes.xywhn`, `.cls`, `.conf`. An empty prediction returns `boxes = None`.

Upstream scripts such as `detect.py`, `train.py`, and the small local detector scripts also import Ultralytics. They are outside the station request path and outside the first factory plan.

### Inspection after the model returns

`predict_yolo_multiscale()` calls `model.predict` once per size and concatenates extracted detections. The docstring mentions a merge with NMS. The function itself only concatenates. `deduplicate_detections_nms()` runs later, inside `inspect_frame_yolo()`, on the normalized dicts. That places the second NMS in the inspection pipeline. The IoU passed into `predict` is a separate, model-internal NMS: 0.50 for RHS and 0.45 otherwise. `predict` is called with `max_det=80` and `conf=max(conf, 0.01)`.

`inspect_frame_yolo()` then branches on `getattr(model, "skip_bolt_filters", False)`:

- The YOLOv5 adapter keeps the second NMS only when that adapter object is passed in. `POST /analyze` does this.
- `POST /detect` and `ProductionAssemblyDetector` pass `_DetectFilterEngine`, which reports the flag false and forwards `predict`, so zone, bolt-size, and quality filters run and are followed by the same second NMS. The cached engine keeps its own flag.
- An Ultralytics model has no skip flag, so it also runs those three filters and then the second NMS.

Checkpoint matching, class normalization, drawing, persistence, and the OK/NG verdict stay in `app.py` after that branch. DINOv2 `inspect_registered_parts()` and Florence-2 `get_service().run_test()` run after the YOLO verdict on the routes that already call them. They are separate integrations.

```mermaid
flowchart TD
    subgraph callers [Current callers]
        analyze["/analyze"]
        detect["/detect"]
        video["/detect_video"]
        sim["RHS simulator"]
        barcode["Barcode trigger"]
        prod["ProductionAssemblyDetector"]
        preload["Startup preload"]
    end
    subgraph factories [Separate factory instances]
        analyzeFactory["analyze factory"]
        viewFactory["view factory"]
    end
    subgraph loaders [Loader]
        cached["load_detection_model cache"]
    end
    subgraph engines [Engines passed to inspection]
        adapter["cached engine"]
        wrapped["_DetectFilterEngine"]
    end
    station["inspect_frame_yolo filters match draw verdict"]
    analyze --> analyzeFactory
    detect --> viewFactory
    video --> viewFactory
    sim --> viewFactory
    barcode --> viewFactory
    prod --> viewFactory
    analyzeFactory --> cached
    viewFactory --> cached
    preload --> cached
    cached --> adapter
    cached --> wrapped
    adapter --> station
    wrapped --> station
```

## 2. Proposed architecture

Add a runtime boundary beside the current functions. Callers ask a factory for a runtime, call `infer`, and receive a status plus raw detections. The existing inspection functions keep matching, drawing, verdicts, and persistence.

The factory is implemented in `runtime/factory.py`. `POST /analyze` uses the analyze factory. `POST /detect`, `POST /detect_video`, the RHS simulator, the barcode trigger, and `ProductionAssemblyDetector` use the view factory. The production detector wraps the cached engine in `_DetectFilterEngine`. Startup preload keeps its previous construction.

```mermaid
flowchart TD
    subgraph callers [Callers unchanged in responsibility]
        routes["analyze detect video simulator barcode production preload"]
    end
    select["Existing select_station_model and resolve_model_path"]
    factory["Runtime factory"]
    gate["Production selection gate"]
    subgraph adapters [Adapters]
        yolo["YOLO compatibility adapter"]
        dfine["D-FINE adapter disabled"]
    end
    contract["Normalized detections"]
    inspect["Existing inspection pipeline"]
    routes --> select
    select --> factory
    factory --> gate
    gate --> yolo
    gate --> dfine
    yolo --> contract
    dfine --> contract
    contract --> inspect
```

Proposed module layout, for a later phase:

| Module | Responsibility |
| --- | --- |
| `runtime/types.py` | Status values, detection dict, inference result |
| `runtime/base.py` | `ModelRuntime` interface |
| `runtime/factory.py` | Choose an adapter from family metadata and the existing path rules |
| `runtime/yolo_compat.py` | Call `load_detection_model` and one `predict`. Copy `class_id`, `class_name`, `confidence`, and `bbox`. Leave multiscale and Present/Missing mapping in the station functions |
| `runtime/dfine_onnx.py` | D-FINE ONNX adapter. Implemented and disabled. The factory does not construct it |
| `runtime/guard.py` | Separate licence, integrity, compatibility, training, and execution checks. Registry purpose calls this module. Station `view` and `analyze` do not |

`runtime/` must not import camera workers, write `detection_results`, or call `map_detections_to_checkpoints`.

## 3. Runtime interface

A runtime is an object with the operations below. Names are the design contract for a later implementation.

| Operation | Responsibility |
| --- | --- |
| `family_id` | `yolo_style` or `dfine` |
| `metadata()` | Model id or station path, version, task, capabilities, class names, input layout |
| `load()` | Construct the engine or return the cached engine. Record load failure as a status |
| `validate_input(frame, options)` | Reject a missing, empty, or wrong-shaped frame before inference |
| `preprocess(frame, options)` | Family-specific color and resize. Return tensors the engine accepts |
| `infer(frame, options)` | Run the engine. Return an `InferenceResult` |
| `postprocess(raw, frame_shape)` | Convert engine output to the normalized detection list |
| `status()` | Loaded, unloaded, or failed, plus the last error code |
| `unload()` | Drop this runtime's engine and release its device memory |
| `close()` | `unload` plus removal from the process cache |

`options` carries the values the station already computed: confidence, model IoU, image size, `single_scale`, `max_det`, and device. The runtime applies those values. It does not read checkpoint ROIs and it does not invent thresholds.

### Status values

| Status | Meaning | Detections field |
| --- | --- | --- |
| `ok` | Inference finished | A list, which may be empty |
| `invalid_input` | Frame or options rejected before inference | Unused |
| `load_failed` | Weight missing, unreadable, or constructor failed | Unused |
| `unsupported_family` | No adapter is registered for the requested family | Unused |
| `inference_failed` | The engine raised during preprocess or predict | Unused |

An empty list is a successful `ok` result. A failure uses one of the other statuses and a message. Callers must ignore `detections` unless `status` is `ok`. A thrown exception inside an adapter is translated to `inference_failed` at the factory boundary so a route cannot mistake it for zero boxes.

```mermaid
sequenceDiagram
    participant Caller
    participant Factory
    participant Runtime
    participant Inspection
    Caller->>Factory: resolve(path, family, purpose)
    alt gate or constructor fails
        Factory-->>Caller: load_failed or unsupported_family
        Caller-->>Caller: report failure
    else runtime ready
        Factory-->>Caller: runtime
        Caller->>Runtime: infer(frame, options)
        alt bad frame
            Runtime-->>Caller: invalid_input
        else predict raises
            Runtime-->>Caller: inference_failed
        else predict returns
            Runtime-->>Caller: ok plus detections
            Caller->>Inspection: existing match and verdict
        end
    end
```

## 4. Normalized detection contract

The station dict produced after class normalization stays the one in the runtime contract:

| Field | Meaning |
| --- | --- |
| `class_id` | Integer class index from the model |
| `class_name` | Name from the model table. Empty string when the id is absent |
| `class` | `Present` or `Missing` after `normalize_detection_class()` |
| `confidence` | Float from the model |
| `bbox` | `[center_x, center_y, width, height]` |

Coordinate convention, taken from the current extractor:

- Values are normalized to the frame that was passed to `predict`.
- `center_x` and `center_y` are the box center. `width` and `height` are the box size.
- The origin is the top-left of that frame. X increases to the right. Y increases downward.
- The extractor copies the values. It does not clamp them into 0–1.
- A later drawing helper may enlarge a very small box for display. That resize is display-only and stays outside the runtime.

The runtime's own postprocess returns `class_id`, `class_name`, `confidence`, and `bbox` only. `normalize_detection_class()` remains in the inspection pipeline and adds `class` before matching. Today's `extract_yolo_detections()` already adds `class`. The compatibility adapter may keep calling that function during the first wrapper stage. The split of `class` out of the extractor is a later stage and has to leave the dict seen by `map_detections_to_checkpoints()` unchanged.

Validation the runtime applies to each box before returning `ok`:

- `class_id` is an integer greater than or equal to zero.
- `confidence` is a finite float.
- `bbox` has four finite numbers.

A box that fails those checks produces `inference_failed` for that call. It is not dropped silently and it is not replaced with an empty list. An engine result with no boxes, `boxes is None`, or a zero-length box list is `ok` with `[]`.

## 5. Runtime adapter responsibilities

### YOLO compatibility runtime

This adapter wraps the current behavior.

| Concern | Current behavior the adapter keeps |
| --- | --- |
| Vendored YOLOv5 | `YoloV5Adapter` through `DetectMultiBackend` and `AutoShape`, including the BGR-to-RGB conversion |
| Ultralytics package | `ultralytics.YOLO` when the checkpoint is not a vendored YOLOv5 model |
| Checkpoint branch | `_checkpoint_is_yolov5` and the `verbose` `TypeError` fallback |
| Filter difference | Expose `skip_bolt_filters`. The adapter does not run zone, bolt, or quality filters |
| Preprocess and output | Letterbox stays inside the existing `predict`. Output stays `xywhn` |
| Predict arguments | The adapter forwards the confidence, IoU, image size, `max_det`, and device it is given, with `verbose=False`. The 0.01 confidence floor, CUDA device override, and multiscale size set stay in `predict_yolo_multiscale` until callers move |

`skip_bolt_filters` is true only for `YoloV5Adapter`, matching the attribute set in its constructor. Ultralytics objects leave the flag false, so `inspect_frame_yolo` continues to run the full filter path. The adapter reports the flag. The inspection function continues to branch on it.

The adapter does not change the licence status. Family metadata stays `yolo_style` with `licence_status: verification_required` and the existing note that the YOLOv5 implementation is not approved for commercial use. `execution_available` on the trainer stays false. Using this adapter to describe the live station path is a compatibility fact, not an approval.

`models/common.py` can attempt a `pip install` when Ultralytics is missing. The adapter design does not add another install. A missing import becomes `load_failed`.

### D-FINE runtime

`runtime/dfine_onnx.py` implements this adapter. Execution and inference availability stay false. The factory does not register it, so `resolve("dfine", "ws/lhs_best.pt")` for purpose `view` or `analyze` remains `unsupported_family`. `runtime/guard.py` authorizes a registry package. Authorization does not construct this adapter and does not open an ONNX session.

| Concern | Rule |
| --- | --- |
| Implementation | Independent of the vendored YOLOv5 package and of `ultralytics.YOLO` |
| Engine | ONNX Runtime, loading a declared `model.onnx`. The import is lazy and is not reached while execution is false |
| Input | Resize and color follow the package `preprocessing` and `input` fields: width, height, 3 channels, `NCHW`, `rgb` or `bgr`, `stretch` or `letterbox`, `0-1` or `imagenet` |
| Output | Boxes validated into `class_id`, `class_name`, `confidence`, and center-size `bbox`. No `Present` or `Missing` label |
| Capabilities | Exactly `classification` and `bounding_boxes` |
| Task | `detection` only |
| Execution | Disabled. `load()` and `infer()` do not return `ok` |

The adapter rejects segmentation masks, rotated boxes, angles, and keypoints. A `ws/*.pt` path is not opened. That attempt is `load_failed`, with a message and no detection list.

The schema does not declare a letterbox pad value, so letterbox is refused instead of guessed. It also does not declare the raw ONNX box-tensor layout, so the adapter validates boxes that are already in the center-size contract and does not decode an undeclared tensor. No D-FINE package is installed, no weights are downloaded, and no ONNX file is exported or executed.

## 6. Runtime factory design

The factory is the only place that constructs an adapter. It lives in `runtime/factory.py`. `POST /detect`, `POST /detect_video`, the RHS simulator, the barcode trigger, and `ProductionAssemblyDetector` use a view factory with purpose `view`. The production detector calls `_station_view_engine()` once in its constructor and then wraps the engine in `_DetectFilterEngine`. `POST /analyze` calls a separate factory with purpose `analyze`. Other station routes do not.

Inputs:

- The path already returned by `select_station_model()` or an explicit registry `model_id`.
- Purpose: `analyze`, `view`, or `registry`.
- Camera view, used only to pass through thresholds the caller already resolved.
- Requested family, when the caller is a registry package. Station `ws/` files have no family field today. The factory treats those files as the compatibility runtime until a package says otherwise.

Outputs:

- A loaded runtime and `ok` readiness, or a failure status with no detection list.

Selection rules that stay in front of the factory:

- Analyze still resolves to `ws/best0-3.pt` unless an explicit existing file is requested.
- LHS, RHS, and TOP still resolve to their view files.
- Unknown views still resolve to `ws/bestyolo11-640.pt`.
- Empty and `auto` still mean the default.
- A missing file for a known view is still a failure at the route, not a silent fallback.

The factory does not read camera indexes, start workers, or write inspection rows.

## 7. Loader consolidation plan

Each caller below eventually obtains its model from the factory. The switch is one stage per caller. Until that stage, the caller keeps its current construction.

| Caller | Today | After its stage |
| --- | --- | --- |
| `POST /analyze` | Separate analyze factory, family `yolo_style`, weight `best0-3.pt`, `imgsz=1280`, `single_scale=True`, long-edge downscale 1920 | Implemented in Stage 4 |
| `POST /detect` | View runtime factory, family `yolo_style`. Multiscale stays on. TOP size stays at least 1536 | Implemented in Stage 5 |
| `POST /detect_video` and `/inspect_video` | View factory, family `yolo_style`, purpose `view`, one resolve per request, single scale, cached engine | Implemented in Stage 6 |
| RHS simulator `inspect_rhs` | View factory, RHS weight, multiscale on, size 1280, cached engine | Implemented in Stage 7 |
| Barcode `load_models` / `inspect_view` | View factory, one cached runtime per LHS, TOP, and RHS | Implemented in Stage 7 |
| `ProductionAssemblyDetector` | View factory once, then `_DetectFilterEngine`. `ALL_PARTS_PRESENT` stays in `process_frame`. A load failure raises `RuntimeError` | Implemented in Stage 8 |
| Startup preload | `load_detection_model(ANALYZE_WEIGHTS)` | Factory load of the analyze weight on the same daemon thread |

`_optional_yolo_compare`, `run_yolo_detection`, `get_class_names`, `run_yolo_detections_for_boxes`, and `validate_weights` also construct `ultralytics.YOLO`. They are consolidated after the station callers, in a cleanup stage, so a Florence comparison or a promotion check cannot keep a second loader alive. GPT inspection and Florence-2 execution stay on their own paths.

Consolidation preserves image-size selection, view thresholds, the 0.01 confidence floor inside multiscale predict, both NMS IoU values, `max_det=80`, and both filter paths.

## 8. Model registry integration

The trainer registry in `training/registry.py` and the model-package registry in `training/models/registry.py` stay separate. The factory reads package records. It does not register trainers and it does not create packages.

A future registry-backed load uses these fields and no others as substitutes:

| Field | Use |
| --- | --- |
| `model_family` | Choose the adapter. Unknown family is `unsupported_family` |
| `model_task` | Station detection accepts `detection` |
| `capabilities` | Station detection requires `classification` and `bounding_boxes` |
| Artifact metadata | Filename `model.onnx`, relative package path, declared input layout |
| Manifest validation | `validate_manifest` must already have accepted the document |
| `package_status` | `integrity_checked` means the declared bytes matched the hash |
| `licence_status` | Family licence record. YOLO-style is `verification_required`. D-FINE is `not_reviewed` |
| `model_version` | Reported on the inspection result. It does not select a different algorithm by itself |
| Project scope | The package database is `tools/tool_001/model_registry.db` inside the open project |

`integrity_checked` means the file bytes matched the manifest hash. The registry still stores `trained`, `executable`, and `inference_available` as false. A checksum match does not approve the licence, complete training, or make execution available. A manifest-only package, a missing artifact, and a checksum mismatch all fail the integrity gate.

`runtime/guard.py` evaluates five gates independently for `purpose="registry"`:

1. Family licence status is exactly `approved`.
2. Package status is `integrity_checked`, and a supplied manifest passes `validate_manifest()` and `validate_integrity()`.
3. The family is known, the task is `detection`, and the capabilities are `classification` and `bounding_boxes`.
4. `trained` is true and the trainer output contract agrees.
5. `execution_available` is true on the package, the family, and the trainer. `inference_available` and `executable` are not substitutes.

An unknown family is `unsupported_family`. A known family with any failed gate is `load_failed`. The failure has a message and no detection list. The public package record does not include the artifact checksum, so a stored row is checked by its saved status and its project-relative artifact path. A subject that includes the manifest document is hashed again. The schema was not changed.

Package files stay inside the open project: `tools/tool_001/model_registry.db` and `tools/tool_001/model_packages/<id>/model.onnx`. The guard rejects another project id, a package id that does not match the manifest, and a path that leaves the project. A station weight path is not used as a package path.

Station `ws/` selection does not open the package database. Registry activation remains an explicit, confirmed, audited action in the training routes. Registration and runtime resolution do not activate a package. This design does not change the database schema.

The new-part routes `/models/registry` and `/models/rollback` are a different registry. The runtime factory does not replace them.

## 9. Licensing and execution safeguards

Five statuses are recorded separately. One true value does not set the others.

| Status | Question it answers | Current station and registry state |
| --- | --- | --- |
| Licence verification | Is this implementation approved for the deployment? | YOLO compatibility `restricted_pending_review`, package `verification_required`. D-FINE `restricted_pending_review`, package `not_reviewed` |
| Package integrity | Do the artifact bytes match the manifest? | Registry only. `ws/` files have no manifest |
| Runtime compatibility | Can this adapter consume this task and these capabilities? | Compatibility adapter matches current checkpoints. The D-FINE adapter accepts detection boxes only and stays disabled |
| Training completion | Did a recorded job produce this artifact? | Registry `trained` is false. `output_contract` sets `produces_package` false |
| Execution availability | May a process run this trainer or this inference engine? | Both trainers `execution_available: false`. Package `inference_available: false` |

The production selection gate applies when the factory is asked to load a registry package or a newly registered runtime. All five must pass: licence status `approved`, package status `integrity_checked`, compatibility true for detection boxes, training completion true, and execution availability true. Any miss returns `load_failed` or `unsupported_family` and an empty detection list is not returned as `ok`.

The live station already runs the compatibility runtime on `ws/` files. That path is outside the registry gate today. This design does not put the gate in front of `/detect` or `/analyze`, because doing so would stop current inspection. A later phase has to decide whether the compatibility runtime keeps an explicit, time-bounded production exception or waits for a licence decision. Until that decision, the design labels the live path `restricted_pending_review` and does not describe it as approved.

D-FINE cannot pass the gate in the current tree: execution is false, inference is false, the licence is `not_reviewed`, and training completion stays false. The factory does not register the adapter. Source and weight licensing for D-FINE stay unresolved, including Objects365-derived checkpoints, which this design excludes. A synthetic subject can pass all five gates inside the guard. That result is authorization only. The factory still returns `load_failed` and does not hand back an executable runtime, because `DFineOnnxRuntime` remains disabled.

## 10. Caching and resource lifecycle

Today `_ANALYZE_MODEL_CACHE` maps an absolute path to one model object. The Florence comparison does not use it. `ProductionAssemblyDetector` reaches that loader through the view factory and does not construct `ultralytics.YOLO` itself. The cache has no lock, while `app.run` is threaded. Preload fills the analyze entry and ignores errors.

The factory cache uses the key `(adapter_id, absolute artifact path)`. It is a different dictionary from `_ANALYZE_MODEL_CACHE`. Inference options, camera view, and purpose `analyze` or `view` are not part of the key. A loaded entry is reused only when task, capabilities, model version, and input layout match. A different combination returns `load_failed` and leaves the cached runtime in place. Family is explicit: a missing family is not treated as `yolo_style`. `purpose=registry` without a project folder and project id returns `load_failed` and does not read the package database. With both values, it calls the guard and still returns `load_failed` while execution is disabled. Purpose `view` and purpose `analyze` do not call the guard. The D-FINE adapter is not registered, so a `dfine` resolve for those purposes stays `unsupported_family`. An entry whose runtime is no longer loaded is dropped on the next resolve and is not returned as a success.

| Event | Behavior |
| --- | --- |
| Second load of the same key | Return the same runtime |
| `unload(key)` | Drop that entry and release engine memory |
| Process shutdown | `close` every entry |
| Failed load | Do not store a placeholder that later looks like success |
| `/detect` after its migration stage | Use the same cache as `/analyze` |
| Preload | Still loads only the analyze weight, still on the existing daemon thread, still swallows the error into a log line |

View runtimes and the analyze runtime stay distinct because their files differ. The cache stores engines, not inspection verdicts. Device selection stays as it is: Ultralytics `predict` receives `0` when CUDA is available, and `YoloV5Adapter` chooses the device when it is constructed. The adapter's `device` argument on `predict` is currently unused. The factory must preserve that difference until a measured change is approved.

## 11. Error handling

| Condition | Status | Caller-visible result |
| --- | --- | --- |
| Missing weight file | `load_failed` | Current route JSON error. No `ok` verdict from zero boxes |
| Unpickle or constructor exception | `load_failed` | Same |
| `TypeError` containing `verbose` | Handled inside the compatibility adapter as the existing YOLOv5 fallback | A loaded adapter, when that fallback succeeds |
| Other `TypeError` | `load_failed` | Propagated meaning preserved |
| Family with no adapter | `unsupported_family` | No inference |
| Frame `None`, empty, or not a 3-channel image | `invalid_input` | No inference |
| `predict` raises | `inference_failed` | No detection list |
| `predict` returns no boxes | `ok` | `[]`, then the existing inspection rule |
| Malformed box tensor | `inference_failed` | No partial list |

`run_yolo_detection` already returns `(False, error_string)` on exception. `get_class_names` returns a fallback name dict on exception. Those two shapes stay until their cleanup stage, and the factory result must not be flattened into either shape by accident.

DINOv2 and Florence failures already print and continue on `/detect` and hybrid `/analyze`. That boundary stays. A model-runtime failure is not caught by those handlers and is not converted into an OK image with the text `No bolt detections at current confidence`.

## 12. Station behavior preservation

These functions stay outside the runtime:

| Function | Layer |
| --- | --- |
| `normalize_detection_class()` | Inspection. Maps `missing`, `absent`, and `ng` to Missing. Any other recognized name becomes Present |
| `map_detections_to_checkpoints()` | Inspection. ROI match, then loose match |
| `deduplicate_detections_nms()` | Inspection. Source calls it from `inspect_frame_yolo` on dicts, after the optional bolt filters. Model-internal NMS stays inside `predict` |
| Zone, bolt-size, quality, and wheel-exclusion filters | Inspection. Which subset runs still depends on `skip_bolt_filters` |
| Drawing and overlays | Inspection |
| `build_inspection_summary()` and the `inspect_frame_yolo` verdict | Inspection |
| `persist_inspection_result()` | Station storage |

Verdict rule that remains in force:

- A matched Missing checkpoint produces NG.
- An unmatched Common checkpoint is Not Detected.
- An empty detection list leaves Common checkpoints Not Detected, the verdict OK, and the banner text `No bolt detections at current confidence`.
- Part NA stays Part NA.

That empty-list rule is current behavior. A box-only model that never emits a Missing class will not produce NG unless a later, explicit change revises the verdict rule. This design does not revise it.

`ProductionAssemblyDetector` adds a stricter display status: `ALL_PARTS_PRESENT` only when the station verdict is OK, the missing count is 0, and every Common checkpoint matched. Otherwise it reports `PARTS_MISSING`. An empty detection list can therefore be station OK and production `PARTS_MISSING` at the same time. That decision stays in `process_frame`. The constructor loads once through the view factory, wraps the cached engine in `_DetectFilterEngine`, and raises `RuntimeError` when the load fails. That failure happens before frame processing and is not an OK inspection.

DINOv2 registered-part checks and Florence-2 remain separate. `/detect` still merges registered parts after YOLO. Offline `/analyze` still does not. Hybrid `/analyze` still calls both. Florence routes still use `_optional_yolo_compare` only as a comparison.

## 13. Migration stages

Each stage is independently testable. Stages 1–3 are implemented in `runtime/types.py`, `runtime/base.py`, `runtime/yolo_compat.py`, and `runtime/factory.py`. Stage 4 is implemented for `POST /analyze`: that route resolves family `yolo_style` through `_ANALYZE_RUNTIME_FACTORY` with purpose `analyze`, task `detection`, and model version `station`, then passes the cached engine to `inspect_frame_yolo`. Stage 5 is implemented for `POST /detect`: that route resolves family `yolo_style` through `_VIEW_RUNTIME_FACTORY`, wraps the loaded engine so zone, bolt-size, and quality filters still run, and passes that wrapper to `inspect_frame_yolo`. Stage 6 is implemented for `POST /detect_video`: that route resolves the same view factory once per request and passes the cached engine to single-scale `inspect_frame_yolo`. `POST /inspect_video` still stores the upload and calls `detect_video()`. Stage 7 is implemented for `inspect_rhs()` and `BarcodeSoftwareTrigger.load_models()`: both resolve the view factory and pass the cached engine through. The cached `YoloV5Adapter` still sets `skip_bolt_filters` for analyze, video, the simulator, and the barcode trigger. Stage 8 is implemented for `ProductionAssemblyDetector`: the constructor calls `_station_view_engine()` once, stores `_DetectFilterEngine` around the cached engine, and leaves `ALL_PARTS_PRESENT` in `process_frame`. A load failure raises `RuntimeError` before any frame is processed. Stage 9 adds `runtime/dfine_onnx.py` with execution left false. The factory still does not construct that adapter. Stage 10 adds `runtime/guard.py` and calls it only for registry purpose. Authorization is separate from ONNX execution. Stage 11 is not implemented.

| Stage | Work | Tests required before the stage is accepted |
| --- | --- | --- |
| 1. Runtime interface | Add the status and detection types and a fake runtime used only in tests | Status matrix: `ok` with boxes, `ok` with `[]`, `load_failed`, `invalid_input`, `unsupported_family`, `inference_failed`. Assert a failure does not expose a detection list |
| 2. Compatibility adapter | Wrap the existing loader and extractor. Station routes still call the old functions | Existing `tests/test_station_inspection_contract.py` unchanged in result. New tests mock constructors and compare adapter output with `extract_yolo_detections` |
| 3. Runtime factory | Construct the compatibility adapter from `select_station_model` results. Do not switch routes | Selection table, missing-file failure, cache identity, preload call shape, both filter flags |
| 4. `/analyze` | One caller uses the factory | Contract route test for analyze: weight `best0-3.pt`, `imgsz` 1280, `single_scale` true, long edge 1920, cached loader. Offline path still skips DINOv2 |
| 5. `/detect` | Replace direct `YOLO()` with the factory cache | Contract route test: view weight, multiscale on, TOP at least 1536, DINOv2 still called once, failure status is not the empty-detection banner |
| 6. Video | `/detect_video` and `/inspect_video` | Single-scale, view weight, upload still delegates to `detect_video` |
| 7. Simulator and barcode | `inspect_rhs` and `BarcodeSoftwareTrigger` | RHS weight, three view loads, no camera open, `inspect_frame_yolo` still called |
| 8. Production detector | `ProductionAssemblyDetector` uses the factory | Direct `YOLO()` absent from that constructor. `ALL_PARTS_PRESENT` rule covered by a unit test with mocked inference |
| 9. D-FINE adapter | Implement the disabled ONNX adapter behind the gate | Capability rejection, box conversion, execution flag false, no `ws/*.pt` load. No weight download in the test |
| 10. ONNX package integration | Factory loads an `integrity_checked` package only when the five gates pass | Manifest-only rejected. Bad checksum rejected. `integrity_checked` without licence approval rejected. Project isolation |
| 11. Comparison | Run the contract fixtures through the old and new callers | Detection dicts, thresholds, image sizes, verdicts, and filter-path choice match the contract tests. Timing is reported and is not a pass rule by itself |

The behavior oracle for stages 2 through 8 is `tests/test_station_inspection_contract.py`. A stage that needs a production edit also adds a focused test in that module or a sibling module. Stages 9 and 10 need new tests that never open real checkpoints.

## 14. Risks and unresolved decisions

| Item | Why it is unresolved |
| --- | --- |
| Commercial use of the compatibility runtime | The tree is an Ultralytics YOLOv5 history plus the installed Ultralytics package. Both stay `restricted_pending_review`. This document does not approve them |
| D-FINE weights | Apache-2.0 source was reviewed earlier. Objects365-derived checkpoints are excluded. No commit is pinned in this application, and no weight file has been hashed here |
| Production exception for `ws/` files | The gate would stop the live station if applied now. The exception has to be an explicit later decision |
| Empty detections are OK | Preserved on purpose. A Missing-free model will not emit NG under the current rule |
| Two filter paths | Preserved on purpose. The factory must not force Ultralytics and YOLOv5 through one filter |
| Second NMS versus model NMS | Model IoU stays inside `predict`. `deduplicate_detections_nms` stays in `inspect_frame_yolo` because that is where the source calls it |
| `extract_yolo_detections` calls `normalize_detection_class` | The design wants class mapping outside the runtime. Moving that call is a later stage and must keep the dict identical |
| `/detect` cache change | Sharing the cache changes process lifetime of the model object. Behavior of one image should match. Memory and thread timing need measurement in stage 5 |
| Unsynchronized cache | A lock belongs in the factory implementation. It must return the same object the current dict returns for one path |
| `YoloV5Adapter.predict` ignores `device` | Preserved until a separate change proves it does not move results |
| `models/common.py` pip install | Left in place. The new adapter must not call it |
| `ultralytics-thop` | Used by FLOPs helpers, not by `predict` |
| Registry `trained: false` | No package can pass the training-completion gate until a future job actually records an artifact. This design does not create that link |
| Caller cleanup | Florence compare, GPT box assist, class-name lookup, and new-part weight validation still construct YOLO directly after the station stages |
| Checkpoint files | No architecture or licence record is stored beside `ws/*.pt`. This design does not open those files |

## 15. What this phase does not do

This design phase added this document only. Stage 1 later added the `runtime` package for the interface and result types. That package does not load a model by itself. `POST /analyze` uses the analyze factory. `POST /detect`, `POST /detect_video`, the RHS simulator, the barcode trigger, and `ProductionAssemblyDetector` use the view factory. The production detector wraps the cached engine in `_DetectFilterEngine` and keeps `ALL_PARTS_PRESENT` in `process_frame`. The compatibility adapter inside each factory calls `load_detection_model()`. The D-FINE adapter is disabled, is not registered in the factory, and is not approved for execution. Stage 10 authorizes registry packages through `runtime/guard.py` and does not enable that adapter. Stage 11 is not implemented.
