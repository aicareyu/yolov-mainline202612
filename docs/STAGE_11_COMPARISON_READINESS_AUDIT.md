# Stage 11 — YOLO-style versus D-FINE comparison readiness audit

Audit date: 18 December 2026.

This audit follows `YOLO_vs_DFINE_Technical_Summary_17122026.pdf` and `docs/MODEL_RUNTIME_ARCHITECTURE.md`. YOLO-style is the baseline. D-FINE is the challenger. A fair comparison needs one dataset version, one split, one evaluation script, and a shadow run whose results stay out of the production verdict. D-FINE replaces the baseline only when it is at least as good on every required criterion and that shadow run has passed.

This document is the only file written for this stage. No application source, schema, dataset, package, licence, or execution flag was changed.

Status words used below:

- READY — the behavior exists and its current execution state matches the comparison need.
- PARTIALLY READY — a supporting record or check exists, and the comparison use is incomplete.
- BLOCKED — the code refuses the step, or a live flag makes the step fail.
- NOT IMPLEMENTED — no implementation of the comparison step was found.
- NOT VERIFIED — the step was not executed in this audit, so no measured result is claimed.

## 1. Executive Summary

**NOT READY FOR COMPARISON.**

The station already runs a YOLO-style inspection path. That path is the current production baseline for `/analyze`, `/detect`, `/detect_video`, the simulator, the barcode trigger, and `ProductionAssemblyDetector`. It is not a comparison baseline: it is not tied to a frozen dataset version, and its trainer remains execution-disabled.

D-FINE is registered as a family and as a trainer, and a disabled ONNX adapter exists. Registration is not training, and the adapter does not run inference. `runtime/guard.py` will refuse a live D-FINE package on licence, training completion, and execution availability.

No shared evaluation script, no shadow-result log, and no ONNX export were found. `projects/project_list.json` contains `"projects": []`, so this tree has no persistent project dataset that both families could share.

## 2. Current YOLO-style Baseline Status

**PARTIALLY READY** as the live station inspector. **BLOCKED** as a comparison baseline that can be retrained and scored against D-FINE.

| Item | Status | Evidence |
| --- | --- | --- |
| Station inspection uses YOLO-style weights | READY | `select_station_model()` and `load_detection_model()` in `app.py`. View weights are `lhs_best.pt`, `rhs_best.pt`, and `top_best.pt`. Analyze weight is `best0-3.pt`. |
| Factory path for station routes | READY | `runtime/factory.py` `RuntimeFactory.resolve()` with family `yolo_style` and purpose `view` or `analyze`. Adapter: `runtime/yolo_compat.py` `YoloCompatibilityRuntime`. |
| Family registration | READY | `training/models/families.py` `YoloStyleFamily`. `family_id` `yolo_style`. Tasks `detection` and `segmentation`. Required capabilities `classification` and `bounding_boxes`. Allowed extras: `segmentation_masks`, `rotated_boxes`, `angles`, `keypoints`. |
| Licence | BLOCKED | `YoloStyleFamily.licence_status` is `verification_required`. Architecture label remains `restricted_pending_review`. No family constant or package record is stored as `approved`. `runtime/guard.py` `_licence_gate()` only compares with that string. `tests/test_runtime_guard.py` uses it on a synthetic subject. `new_part_workflow.py` uses `verified == "approved"` for images, which is a different field. |
| Trainer registration | READY | `training/registry.py` `YoloCompatibleTrainer`. `trainer_id` `yolo_compatible`. Architectures `yolov5n`, `yolov5s`, `yolov5m`, `yolov5l`. |
| Trainer execution | BLOCKED | `training/base.py` `Trainer.describe()` sets `execution_available` false for every trainer. |
| Dependency probe | BLOCKED | `training/environment.py` `_collect()` sets `frameworks["yolo_trainer"]` to false in code. Preflight then reports that the training dependency is not installed. |
| Trained comparison model | NOT IMPLEMENTED | `training/models/registry.py` `output_contract()` sets `produces_package`, `trained`, `executable`, `inference_available`, and `execution_available` false. |

The live station path is outside the five-gate registry check, as recorded in `docs/MODEL_RUNTIME_ARCHITECTURE.md` section 9. That exception keeps inspection running. It does not make the station weights a scored baseline.

## 3. Current D-FINE Challenger Status

**BLOCKED.** The challenger is described and refused. It is not trained and it does not infer.

| Item | Status | Evidence |
| --- | --- | --- |
| Family registration | READY | `training/models/families.py` `DFineFamily`. `family_id` `dfine`. Task `detection` only. Allowed capabilities are exactly `classification` and `bounding_boxes`. |
| Licence | BLOCKED | `DFineFamily.licence_status` is `not_reviewed`. Note: "D-FINE is a box-only detection family. Its licence has not been reviewed here." |
| Trainer registration | READY | `training/registry.py` `DFineTrainer`. Architectures `dfine_n`, `dfine_s`, `dfine_m`, `dfine_l`, `dfine_x`. Optimizers `adamw` and `sgd`. Schedulers `cosine`, `step`, and `constant`. `dependency` is `dfine`. |
| Trainer execution | BLOCKED | `Trainer.describe()` returns `execution_available: false` and "Training execution is not available in this development phase." |
| D-FINE package on this machine | BLOCKED | `importlib.util.find_spec("dfine")` is absent. This check did not import or install the package. `training/preflight.py` `_environment_errors()` fails when `frameworks["dfine"]` is false. |
| ONNX adapter | BLOCKED | `runtime/dfine_onnx.py` `DFineOnnxRuntime`. Class fields `execution_available` and `inference_available` are false. `load()` returns `load_failed`. `infer()` returns `load_failed` with "D-FINE execution is not available." The factory does not register `dfine`. |
| Factory for a station weight | BLOCKED | `resolve("dfine", "ws/lhs_best.pt")` for purpose `view` or `analyze` is `unsupported_family` and does not read the package database. |
| Trained | BLOCKED | `output_contract("dfine")` sets `trained` false and `produces_package` false. |

`find_spec("onnxruntime")` is present on this machine. `find_spec("torch")` is present. Neither fact enables D-FINE. `DFineOnnxRuntime._load_onnxruntime()` raises before `import onnxruntime` while execution is false. This audit did not import ONNX Runtime and did not open a session.

## 4. Dataset Readiness

**PARTIALLY READY** for a frozen YOLO-text version. **BLOCKED** as the single COCO master the comparison note requires for both families. No dataset version is currently stored for a project.

| Requirement | Status | Evidence |
| --- | --- | --- |
| One immutable dataset version | PARTIALLY READY | `annotation/training_dataset_builder.py` `build_dataset()` writes a new folder `tools/tool_001/training_datasets/<version_id>` and refuses an existing destination. Files are `dataset.yaml`, `dataset_manifest.json`, and `preparation_report.json`, plus copied images and YOLO label text. Archive in `annotation/training_dataset_versions.py` `archive_version()` changes lifecycle metadata and does not rewrite images or labels. |
| Same version for both families | BLOCKED | The builder format constant is `FORMAT = "YOLO detection"` in `training_dataset_versions.py`. `training/configuration.py` `_document()` stores `dataset_format: "YOLO detection"` for every trainer, including `dfine`. `Trainer.dataset_formats` in `training/base.py` is `("YOLO detection",)`. There is no D-FINE reader of that folder and no binding that forces two jobs to share one version. |
| Identical train, validation, and test splits | PARTIALLY READY | Splits are the image's stored `split`, mapped by `OUTPUT_SPLITS = {"train": "train", "valid": "val", "test": "test"}`. Capture is excluded. `training/dataset_adapter.py` allows training on `train` and `val` only. `evaluation_split` is fixed to `test` in `training/configuration.py`. The PDF warning against a random split of near-duplicate frames is not implemented: there is no lot, part, or day splitter. |
| Identical class definitions and class ids | PARTIALLY READY | `training_dataset_builder.py` `_class_layout_problem()` requires source ids `0..nc-1` and does not renumber them. `annotation/coco_export.py` writes COCO `categories[].id` and `category_id` from the same `classes.class_id`. The two exports are separate writes. A later annotation edit can make a COCO folder outdated without changing an already built YOLO version. `annotation/training_readiness.py` `_coco_consistency()` detects that drift for COCO only. |
| Consistent image and annotation references | PARTIALLY READY | The YOLO manifest records `annotation_id`, `image_id`, filename, split, class id, class name, and normalized box. `verify_version()` checks image sha256 and label text. COCO export records its own image and annotation ids inside `instances_train.json`, `instances_val.json`, and `instances_test.json`. Those files are not referenced by the YOLO version id. |
| Manifest and checksum | PARTIALLY READY | YOLO: `manifest_sha256` is stored and checked by `verify_version()`. Each copied image has a sha256. COCO: `annotation/coco_export.py` writes `export_report.json` and has no checksum field. |
| Reproducible selection for both trainers | PARTIALLY READY | `select_version()` accepts only a verified version that passes `verify_version()`. `training/jobs.py` `create_job()` copies `dataset_version_id` and `manifest_sha256` into the job row and stores the configuration document in `snapshot_json`. A later checksum mismatch is reported by `_dataset_matches()`. Nothing creates a paired YOLO job and D-FINE job from one snapshot. |
| Record of the dataset version used for each model | PARTIALLY READY | The job row is that record for a job that was never trained. The optional package field `dataset` in `training/models/registry.py` `_dataset()` can store `version_id` and `checksum`. `output_contract()` does not produce a package, and `_training()` sets `resolved` false. No trained model carries this record. |
| COCO as the common master | BLOCKED | COCO export exists: `preview_coco()` and `export_coco()` in `annotation/coco_export.py`, routes in `annotation/routes.py`. It is a second export from the annotation database, not the master of `build_dataset()`. The comparison note asks for COCO as the master and a per-trainer exporter. The implemented master for training configuration is the YOLO-text version. |
| Current data | BLOCKED | `projects/project_list.json` has an empty `projects` list. No project dataset was opened or generated. |

`training/dataset_adapter.py` `assess_dataset()` is the compatibility check used by configuration and job creation. It requires a verified version, a passing integrity check, non-empty train and validation splits, and a class map equal to the version. That check is family-blind because both trainers are pointed at the same YOLO-text format.

## 5. Training Readiness

**BLOCKED** for execution. Registration, configuration shape, preflight, and simulated job states exist. None of those states mean a trainer can run.

| Layer | YOLO-style | D-FINE |
| --- | --- | --- |
| Registered | READY. `YoloCompatibleTrainer` in `training/registry.py`. | READY. `DFineTrainer` in `training/registry.py`. |
| Configured | PARTIALLY READY. `training/configuration.py` `create_configuration()` accepts the shared field set when a verified dataset version exists. Architectures `yolov5n`, `yolov5s`, `yolov5m`, `yolov5l`. | PARTIALLY READY. Same function. Architectures `dfine_n`, `dfine_s`, `dfine_m`, `dfine_l`, `dfine_x`. Dataset format is still forced to `YOLO detection`. |
| Preflight-ready | BLOCKED. `training/preflight.py` `preflight()` can return `level: "ready"` only when field and environment errors are empty, and it still sets `execution_available` false and `output_created` false. The `yolo_trainer` framework flag is hardcoded false, so a real preflight of this trainer is blocked on dependencies. | BLOCKED. The same function. `dfine` is not installed, so the dependency error applies. `mixed_precision: "fp16"` also requires CUDA. |
| Execution-enabled | BLOCKED. `training/execution/process.py` `DisabledProcessLauncher.launch()` raises `TrainingError` "Real training execution is disabled." `training/execution/engine.py` keeps `execution_available` false. | BLOCKED. Same launcher. The D-FINE trainer has no separate launcher. |
| Trained | NOT IMPLEMENTED. No trainer writes weights or a package. | NOT IMPLEMENTED. Same. |

Other training facts:

- Revisions: `training/configuration.py` `list_revisions()` and `create_job()` require the current revision to exist. The job stores `configuration_revision` and the full document in `snapshot_json`.
- Job states `created`, `ready`, `queued`, `blocked`, and `cancelled` are queue records. `training/execution/simulator.py` `simulate()` can record `running` and `completed` with `simulation: True` and `metrics: None`. The module docstring says it does not call a trainer or start a process. Those rows are not real training and they are not inference.
- Planned output path: `training/preflight.py` `PLANNED_OUTPUT = "tools/tool_001/training_runs"`. The folder is not created by preflight.
- GPU: `training/environment.py` `inspect_environment()` can read PyTorch, CUDA, device name, and memory. This audit did not call it, so no GPU count is claimed. Device values accepted by configuration are part of the document (`device`, `workers`, `mixed_precision`). A CUDA request with no CUDA is a preflight error.
- Export configuration: there is no ONNX export path, opset, or output-name field on the training document. The package contract names `model.onnx` and `model.json` in `output_contract()`, and `produces_package` is false.

No training job was created or queued by this audit.

## 6. ONNX Export and Package Readiness

**PARTIALLY READY** as a package contract. **NOT IMPLEMENTED** as an export. **BLOCKED** for loading either family through the registry.

| Check | Status | Evidence |
| --- | --- | --- |
| `model.onnx` artifact name | READY as a rule | `training/models/registry.py` `_artifact()` requires filename `model.onnx`. `output_contract()` sets `artifact_filename` to `model.onnx`. |
| Manifest identity and family | READY as a rule | `validate_manifest()` requires `model_id`, `model_family`, and `model_version`. `runtime/guard.py` rejects a package id or project id that does not match the request. Unknown family is `unsupported_family`. |
| Model version | READY as a field | Required manifest field `model_version` in `training/models/schema.py`. It does not select an algorithm by itself. |
| Input dimensions and layout | PARTIALLY READY | `training/models/registry.py` `_input()` requires width and height, 3 channels, layout `NCHW`. `runtime/dfine_onnx.py` `prepare_input()` accepts that spec for stretch resize. |
| Color format | READY as a field | `training/models/registry.py` `_input()` accepts `color` `rgb` or `bgr`. |
| Preprocessing | PARTIALLY READY | `_preprocessing()` allows `resize` `letterbox` or `stretch`, and `normalize` `0-1` or `imagenet`. Letterbox pad color is absent. `prepare_input()` raises `DetectionContractError` for letterbox: "Letterbox padding is not declared by the package schema." |
| Output capability declarations | PARTIALLY READY | Capabilities are declared on the manifest and checked by `DFineFamily.validate_package()` and `runtime/guard.py` `_compatibility_gate()`. The raw ONNX box-tensor layout is not in schema 1.0. The adapter validates boxes that are already `class_id`, `class_name`, `confidence`, and center-size `bbox`. It does not decode an undeclared tensor. |
| SHA-256 | READY as a rule | Artifact `sha256` must be 64 hex characters. `validate_integrity()` hashes an existing file and does not create or execute it. |
| Package integrity validation | READY as a rule | Matching bytes set `package_status` to `integrity_checked` and still force `trained`, `executable`, and `inference_available` false. A missing file or a bad checksum stays `manifest_only`. |
| Export of a real ONNX file | NOT IMPLEMENTED | No exporter writes `model.onnx` for `yolo_style` or `dfine`. |
| Both families produce a runtime package | BLOCKED | `output_contract()` sets `produces_package` false for both trainers. |

Schema 1.0 can describe a package. It cannot, by itself, make the two families comparable at inference time until export names, tensor layout, and letterbox padding are declared and tested. This audit did not create, register, activate, or load a package.

## 7. Five-Gate Authorization Status

**BLOCKED** for any live D-FINE package. The gate implementation is in `runtime/guard.py` `authorize()` and `authorize_registered()`. `runtime/factory.py` `_resolve_registry()` calls the guard only for `purpose="registry"`.

A live registered package is built from `get_model()`, `get_family().describe()`, `get_trainer().describe()`, and `output_contract()`. Those sources fail three gates. A synthetic subject can pass all five inside `authorize()` without changing production constants. The factory still returns `load_failed` and does not construct `DFineOnnxRuntime`, because the adapter remains disabled.

| Gate | Live D-FINE result | What is missing for a real package |
| --- | --- | --- |
| 1. Licence exactly `approved` | BLOCKED. Family value is `not_reviewed`. | A reviewed licence decision. This audit does not grant one. YOLO-style `verification_required` fails the same gate. |
| 2. `package_status == integrity_checked` | PARTIALLY READY as a checker. No D-FINE artifact exists to hash. | An exported `model.onnx`, a manifest that names it, and a matching sha256. `get_model()` does not return the checksum, so a stored row is checked by saved status and the project-relative path `tools/tool_001/model_packages/<id>/model.onnx`. |
| 3. Detection boxes on a known family | READY as a rule for a box-only D-FINE manifest. | The manifest must use family `dfine`, task `detection`, and exactly `classification` and `bounding_boxes`. Masks, rotated boxes, angles, and keypoints fail. |
| 4. `trained` true and consistent with the training contract | BLOCKED. `_public()` stores `trained` false. `output_contract()` stores `trained` false and `produces_package` false. | A real training record that is allowed to set those fields. They are hardcoded false today. |
| 5. `execution_available` true on package, family, and trainer | BLOCKED. All three are false. `inference_available` and `executable` are not substitutes. | An explicit execution decision. Integrity, training, licence, and compatibility do not imply it. `DFineOnnxRuntime` also hardcodes both flags false, so a passing guard still does not return a runnable session. |

Station purpose `view` and purpose `analyze` do not call the guard. Connecting D-FINE to those purposes is outside this audit and would bypass the comparison rule that the challenger stays logged-only.

## 8. Evaluation Framework Readiness

**NOT IMPLEMENTED** as one script for both families. Several YOLO-only metric helpers exist. None of them were executed.

| Criterion | Status | Evidence |
| --- | --- | --- |
| Same test images and ground truth | PARTIALLY READY | A verified dataset version reserves `images/test` and `labels/test`. `evaluation_split` is `test`. No runner reads that split for both families. |
| Same class mapping | PARTIALLY READY | The version and the job snapshot store `class_mapping`. No comparison runner applies it to two result files. |
| Confidence threshold, or a documented selection procedure | NOT IMPLEMENTED | Station confidence is `conf_default` in `checkpoint_calibration.py` `VIEW_DETECTION_CONFIG`: 0.012 LHS, 0.008 TOP, 0.018 RHS. `get_view_detection_config()` returns that mapping. It is an inspection setting, not a shared model-selection procedure. |
| IoU and matching rules | NOT IMPLEMENTED for a shared score | Station matching stays in `inspect_frame_yolo()` and `map_detections_to_checkpoints()`. YOLOv5 validation matching stays in `utils/metrics.py` `ap_per_class()`. D-FINE has no matcher. |
| Precision, recall, F1, mAP@0.5, mAP@0.5:0.95, per-class metrics | NOT IMPLEMENTED as a shared script | `utils/metrics.py` `ap_per_class()` and `val.py` belong to the vendored YOLOv5 trainer. `new_part_workflow.py` `parse_train_log()` scrapes `precision`, `recall`, and `map50` from a new-part training log. F1 and mAP@0.5:0.95 are not a stored comparison record. |
| Inference latency | NOT VERIFIED | `camera_simulator/inspection.py` `inspect_rhs()` returns `processing_ms` for the station RHS path only. It was not measured here. There is no paired latency for D-FINE. |
| Throughput | NOT IMPLEMENTED | No batch-1, batch-4, or batch-8 measurement was found. |
| Model size | NOT IMPLEMENTED | No comparison field records artifact bytes for both families. |
| Memory usage | NOT IMPLEMENTED | Environment inspection can describe GPU memory. It is not a per-model measurement. |

Metrics that cannot be measured reliably today: every score in the table above, because there is no frozen test run, no D-FINE output, and no common matcher. A YOLOv5 validation number and a future D-FINE number would not be comparable until they share images, labels, class ids, confidence policy, and IoU.

This audit did not run `val.py`, did not parse a training log, and did not calculate accuracy.

## 9. Shadow-Run Readiness

**NOT IMPLEMENTED.**

The comparison note requires D-FINE to run beside the baseline, with challenger results logged and the production verdict left unchanged. Rollback is the previous package.

| Requirement | Status | Evidence |
| --- | --- | --- |
| YOLO-style remains the active baseline | READY for the station | Station routes resolve `yolo_style` through `_ANALYZE_RUNTIME_FACTORY` or `_VIEW_RUNTIME_FACTORY`. |
| D-FINE as a separate challenger | NOT IMPLEMENTED | The factory has no challenger purpose. `dfine` is not an adapter id. |
| Identical input frames | NOT IMPLEMENTED | No second call consumes the same frame after the baseline call. |
| Independent inference results | NOT IMPLEMENTED | One engine is passed to `inspect_frame_yolo()`. |
| Separate result logging | NOT IMPLEMENTED | Station results go to the inspection store. There is no challenger log table. |
| No change to the production verdict | READY only while D-FINE stays disconnected | The verdict is `inspect_frame_yolo()`. An empty detection list is station OK. `ProductionAssemblyDetector.process_frame()` can still report `PARTS_MISSING` for that OK result. Wiring D-FINE into that function would change the path this rule depends on. |
| Comparison reports | NOT IMPLEMENTED | No report writer compares two result files. |
| Rollback to the previous package | PARTIALLY READY in two unrelated places | `training/models/registry.py` `activate_model()` stores `previous_model_id` and still returns `inference_available` false. `new_part_workflow.py` `rollback_model()` restores a new-part weight backup for a camera view. Station routes do not load either record as a challenger rollback. |

`/models/registry` and `/models/rollback` in `app.py` belong to `new_part_workflow.py`. They are not the Phase 5.8 model-package registry.

No station route was changed. D-FINE was not connected to `/analyze`, `/detect`, `/detect_video`, `ProductionAssemblyDetector`, the simulator, the barcode trigger, or startup preload.

## 10. R1/R2 Integration Dependency

**NOT IMPLEMENTED.** This is a separate dependency for later end-to-end testing. It was not built in this stage.

Current behavior: `camera_simulator/inspection.py` `inspect_rhs()` selects the RHS station weight and inspects the whole frame. Tests in `tests/test_camera_checkpoint_map.py` show cameras `R1` and `R2` both use view `RHS` and the full RHS checkpoint list. There is no crop into a left half and a right half, and no combiner that merges two half-inspections into one result.

Intended later behavior, unchanged by this audit:

- R1 processes the left half of the original image.
- R2 processes the right half of the original image.
- Each half is inspected on its own.
- Both results become one inspection result.

Camera capture, the simulator, image processing, and station result logic were not modified. An offline metric comparison on a frozen test split does not require this split. A station end-to-end comparison of R1 and R2 does.

## 11. Blocking Issues

Dependency order for a fair comparison:

1. **No comparison dataset is selected.** The project list is empty. COCO export and the YOLO version builder are separate, and training configuration accepts only `YOLO detection`. The PDF requires one COCO master, one split, and one checksum shared by both trainers. A lot, part, or day split rule is also absent.
2. **Neither trainer can execute.** Both are registered and can be configured only when a verified version exists. `DisabledProcessLauncher` refuses launch. `execution_available` is false. The `dfine` module is not installed. `yolo_trainer` is hardcoded false.
3. **No ONNX export and an incomplete tensor contract.** Packages are not produced. Letterbox padding and the raw ONNX box layout are undeclared, so the disabled D-FINE adapter cannot decode a real export even after a file exists.
4. **A live package cannot pass the five gates.** Licence is `not_reviewed` for D-FINE and `verification_required` for YOLO-style. Training completion and execution availability are hardcoded false. The factory will not return a runtime while the adapter is disabled.
5. **No common evaluation script.** Precision, recall, F1, both mAP values, per-class scores, latency, throughput, model size, and memory cannot be compared. Threshold and IoU policy are not shared.
6. **No shadow run.** There is no logged-only challenger path and no package rollback that preserves the station verdict.
7. **R1/R2 split is a later end-to-end dependency.** It does not unblock items 1–6. It blocks a station test of left-half and right-half inspection.

## 12. Recommended Implementation Sequence

This is a recommended order for a later review. It is not started here.

1. Freeze one verified dataset version from a real project, with an explicit split rule, and record its `version_id` and `manifest_sha256`.
2. Make that frozen annotation set the COCO master, and generate the YOLO-text export and the D-FINE training input from it under one checksum.
3. Add one evaluation script that scores both result files on the reserved test split with one class map, one confidence procedure, and one IoU rule. Include precision, recall, F1, mAP@0.5, mAP@0.5:0.95, per-class scores, latency, throughput, model size, and memory.
4. Keep YOLO-style as the first trained and scored family. Leave D-FINE unwired until that baseline report exists.
5. Only in a later authorized stage, enable a trainer and an ONNX export. Declare letterbox padding and the box-tensor layout before any session is opened. Licence approval and `execution_available` stay separate decisions.
6. Add a shadow path that logs D-FINE results and leaves `inspect_frame_yolo()` as the production verdict. Rollback must restore the previous baseline package without activating the challenger.
7. Implement the R1 left-half and R2 right-half split only when an end-to-end station comparison is in scope.

## 13. Final Readiness Decision

**NOT READY FOR COMPARISON.**

The station can inspect with the current YOLO-style weights. It cannot train a new baseline, train a D-FINE challenger, export both to the shared package, score them with one script, or log the challenger beside an unchanged verdict. The five authorization gates fail closed for a live D-FINE package, and the empty project list means there is no dataset version to share. R1/R2 remains an independent end-to-end gap.

## Inspections performed

- Read `YOLO_vs_DFINE_Technical_Summary_17122026.pdf` from the downloads folder.
- Read the runtime, training, annotation, station, and new-part source cited above.
- `importlib.util.find_spec` for `dfine` (absent), `onnxruntime` (present), and `torch` (present). Those modules were not imported.

## Inspections deliberately not run

- No unittest suite. `docs/MODEL_RUNTIME_ARCHITECTURE.md` section 13 still lists Stage 11 as a contract-fixture comparison of old and new callers. That comparison was not run. This document is the readiness audit only.
- No training job, queue, or simulated transition.
- No inference, ONNX session, checkpoint open, weight export, or dataset build.
- No accuracy, mAP, latency, or throughput measurement.
- No database schema or row change, no package registration, and no licence or execution-flag change.
