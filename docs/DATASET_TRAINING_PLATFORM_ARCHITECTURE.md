# Dataset, annotation and training platform: Phase 1 audit and plan

Status: plan approved on 2026-12-23. Phase 2 (section 12), Phase 3 (section 13), Phase 4 (section 14), Phase 5 (section 15), Phase 6 (section 16), Phase 7 (section 17), Phase 8 (section 18), Phase 9 (section 19), and Phase 10 (section 20) are implemented. The guided steps and automatic annotation are in section 21. Sections 1 to 11 describe the code before Phase 2.

Items marked **(inferred)** come from reading the code and were not executed.

## 1. Summary

About half of the platform already exists in `annotation/`, `training/` and `project_mgmt/`. The plan extends those packages. It does not add a second annotation store, dataset version format or job queue.

| Area | Today | Main gap |
| --- | --- | --- |
| Import | One importer, fixed to `datasets/rhs`, YOLO labels, class `present` | ZIP, folder, COCO and image-only import |
| Datasets | Create, list, add images | Description, status, duplicate, remove images, categories |
| Annotation | Draw boxes, zoom, pan, SAM2 prompts | Drag to move or resize, polygons, undo, shortcuts, autosave |
| Review | Accept, reject, revision history | Reviewer identity, comments, "needs correction" |
| Export | COCO JSON, immutable COCO master versions | Images in the export, ZIP download, a proven YOLO layout |
| Training | Configurations, queue, leases, recovery; simulation only | A process that actually trains |
| Evaluation | None in the app | All of it |
| Registry | Two separate registries | A link between them, `.pth` packages, rollback for D-FINE |

Three findings shape the plan:

1. **PostgreSQL is not in use for this data.** Annotations, versions, configurations, jobs and model packages all live in SQLite files inside each project. PostgreSQL only serves station history, and the app cannot log in to it now because no password is configured. See decision 1.
2. **The live D-FINE checkpoint sits in the training output folder.** `runtime/dfine_torch.py` loads `D-FINE/output/dfine_hgnetv2_s_custom/best_stg1.pth`. Running D-FINE again with the current config writes to the same file, which would replace the model that inspection uses. Every platform run needs its own output folder.
3. **Almost nothing is approved yet.** The two pilot projects hold 788 annotations: 776 drafts and 12 accepted. Versions use accepted annotations only, so reviewing comes before training on that data.

## 2. Existing modules to reuse

| Module | Reuse for |
| --- | --- |
| `project_mgmt/` | Projects, project folders, recycle bin, safe-path helpers, package import checks |
| `new_part/auth.py` | Login and the admin, maintenance and operator roles |
| `annotation/store.py` | Datasets, classes, images, annotations, revisions |
| `annotation/roboflow_import.py` | Preview-then-confirm flow, checksums, import record |
| `annotation/coco_export.py` | COCO conversion and validation, polygon and RLE support |
| `annotation/coco_master.py` | Immutable dataset versions, split assignment, SHA-256 manifest |
| `annotation/quality_review.py`, `review_flags.py`, `training_readiness.py` | Statistics and quality warnings |
| `annotation/sam2_engine/` | Lazy load, idle unload, point and box prompts, injectable model factory |
| `training/configuration.py`, `preflight.py`, `jobs.py` | Training settings, checks, queue, history |
| `training/execution/engine.py`, `state.py` | Leases, heartbeats, cancellation, crash recovery |
| `training/registry.py` | Trainer plug-in point; D-FINE and YOLO entries exist |
| `training/models/registry.py` | Model packages, checksums, activation history |
| `new_part_workflow.py` | Production YOLO promotion, backup and rollback for `ws/` |
| `D-FINE/` | Trainer source, S-size COCO weights, one finished local run |

There are two dataset version systems: the COCO master and an older YOLO builder (`training_dataset_builder.py`, `training_dataset_versions.py`). **The COCO master becomes the only one that new features use.** The older one stays readable and keeps its routes and tests.

## 3. Missing modules

| New module | Purpose |
| --- | --- |
| `annotation/importing/` | Safe extraction, format detection, COCO, YOLO and image-only readers, staging, summary, commit |
| `annotation/migrations.py` | Versioned SQLite schema changes |
| `annotation/reviews.py` | Review states, comments, reviewer identity |
| `annotation/exporting.py` | COCO and YOLO ZIP export from a version |
| `annotation/assist.py` | Interface for assistance models; SAM2 is the first |
| `platform_jobs/` | Background import and export jobs, GPU lock, job index |
| `training/execution/launcher.py`, `worker.py` | Start, watch, stop and recover real training processes |
| `training/backends/dfine.py`, `yolo.py` | Build configs, parse metrics, find checkpoints |
| `training/evaluation.py` | Metrics, confusion matrix, prediction comparison |
| `templates/platform.html`, `static/platform/` | Platform pages |

No new Python package is needed. PyTorch, D-FINE's requirements that I checked, SAM2, pycocotools and faster-coco-eval are installed. Celery and Redis are not needed on one PC. The exception is ONNX export, which needs `onnxscript` on this PC. The plan packages D-FINE as `.pth`, so ONNX can stay optional.

## 4. Database changes

### 4.1 Where data lives

Recommended split:

- **Project SQLite files stay the source of truth** for datasets, annotations, reviews, versions, configurations, training runs, metrics and models. Project export, backup and recovery depend on a project being a self-contained folder.
- **PostgreSQL becomes the station-wide management index:** background jobs, the GPU reservation, dashboard counts and recent activity. It uses the existing SQLite fallback when PostgreSQL is unavailable, so the platform still works.
- **Station history is untouched** (`detection_results`, `station_request_ids`).

Limit: a foreign key cannot cross two databases. Index rows store the project and record IDs, and the index can be rebuilt from the project files.

### 4.2 Requested tables mapped to real ones

| Requested | Decision | Location |
| --- | --- | --- |
| `datasets` | Extend: `description`, `status`, `format`, `created_by`, `deleted_at` | `annotations.db` |
| `dataset_versions` | Reuse `coco_master_versions`; add `parent_version_id`, `notes` | `training_dataset_management.db` |
| `dataset_images` | Reuse `images`; add `status`, `source_name`, `removed_at`, `import_id` | `annotations.db` |
| `dataset_categories` | Reuse `classes`; add `source_category_id`, `supercategory`, `color`, `archived_at` | `annotations.db` |
| `annotations` | Extend: `created_by`, `updated_by`, `geometry_type`, `import_id` | `annotations.db` |
| `annotation_reviews` | **New**: annotation or image, decision, comment, reviewer, time | `annotations.db` |
| `annotation_history` | Reuse `annotation_revisions`; add `actor`, `comment` | `annotations.db` |
| `dataset_splits` | Reuse `images.split`; **new** table for ratios, seed and mode | `annotations.db` |
| `import_jobs` | **New**, plus `import_issues`; keep `dataset_imports` | `annotations.db` |
| `export_jobs` | **New** | `annotations.db` |
| `training_jobs` | Reuse as is; add `run_dir`, `resume_from` | training database |
| `training_metrics` | **New**: job, epoch, name, value | training database |
| `model_registry`, `model_versions` | Reuse `model_packages` and `model_activations` | `model_registry.db` |
| `model_evaluations` | **New**: model, dataset version, split, metrics, artifacts | `model_registry.db` |
| Job index, GPU reservation, activity | **New** | PostgreSQL or its fallback |

### 4.3 Migration rules

- Track each file with `PRAGMA user_version`. Both pilot databases are at 0 today.
- Only add tables, columns and indexes. No column is dropped or renamed.
- Copy the database file before its first migration, then run the migration in one transaction.
- Test migrations on copies of the two pilot databases and compare row counts and contents.

### 4.4 Review states

Stored values stay valid, so existing code keeps working.

| Shown to users | Stored |
| --- | --- |
| Pending review | `draft` |
| Approved | `accepted` |
| Rejected | `rejected` |
| Needs correction | `needs_correction` (new) |

Existing revisions have no actor. They will show "not recorded" and will not be given an invented name.

## 5. API changes

Existing routes keep their paths and response fields.

| Area | New routes |
| --- | --- |
| Import | `POST /annotation/imports` (ZIP, files or folder), `GET /annotation/imports/<id>`, `GET .../issues`, `POST .../confirm`, `POST .../cancel` |
| Datasets | `PATCH` and `DELETE /annotation/datasets/<id>`, `POST .../duplicate`, `GET .../statistics`, `POST .../splits` |
| Images | `DELETE /annotation/images/<id>`, paging and filters on the image list, thumbnails |
| Categories | `GET`, `POST`, `PATCH`, `DELETE /annotation/datasets/<id>/categories` |
| Review | `POST /annotation/annotations/<id>/review`, `POST /annotation/reviews/bulk`, `GET /annotation/reviews/queue` |
| Export | `POST /annotation/exports`, `GET .../<id>`, `GET .../<id>/download` |
| Training | `POST /training/jobs/<id>/start`, `/pause`, `/resume`, `GET .../metrics`, `.../logs`, `.../checkpoints` |
| Evaluation | `POST` and `GET /training/evaluations`, `POST /training/models/<id>/predict` |
| Registry | `POST /training/models/<id>/deactivate`, `/rollback`, `GET .../download`, `GET /training/models/compare` |
| Dashboard | `GET /platform/overview`, `GET /platform/activity` |

The manual annotation routes also begin to accept polygons, which `_reject_mask_fields` refuses today. Operators keep read-only access, and activation and deletion require admin.

## 6. Frontend changes

The UI is Flask templates with plain JavaScript and no build step. `templates/operator.html` has about 4,600 lines and contains every operator screen. The plan keeps that approach and its colours, fonts and controls.

- Add `/platform`, opened from a new home tile, with Dashboard, Projects, Datasets, Annotation Studio, Dataset Review, Dataset Export, Model Training, Model Registry and Settings.
- Put its code in small files under `static/platform/`.
- Move the shared drawing code out of `operator.html` into one file that both pages load. `tests/test_annotation_ui.py` checks text inside `operator.html`, so that test must read the new file too.
- Keep the current Annotate and Training screens until the new ones cover everything they do.

Annotation canvas work:

| Exists | To add |
| --- | --- |
| Draw box, select, delete, class choice | Drag to move, resize handles |
| Zoom, pan, fit, next and previous image | Keyboard shortcuts, undo and redo |
| SAM2 points and box prompt | Polygon drawing and point editing, mask correction |
| Status filters, unsaved-box warning | Hide and show, category editing, draft autosave |

## 7. Compatibility issues and risks

| # | Issue | Plan |
| --- | --- | --- |
| 1 | Training can overwrite the live D-FINE checkpoint | One folder per run, plus a check that refuses the live path |
| 2 | Accepting a SAM2 mask saves it as `accepted` | Save as pending review. Changes current behaviour and `test_annotation_sam2.py` |
| 3 | Every save and autosave zips the whole project, images included, and keeps 10 copies. The Basler project is already 374 MB with 72 images | Decision 5 |
| 4 | Only one project can be open for writing at a time | Training writes to its own run folder and database, not to the open-project session |
| 5 | Duplicating a project keeps the old project ID in annotation rows, so its datasets probably disappear in the copy **(inferred)** | Add a failing test, then fix in Phase 3 |
| 6 | Editing a box made by SAM2 leaves its old polygon and mask | Set the annotation to needs correction and clear or rebuild the mask |
| 7 | SAM2 polygon conversion keeps only the largest outline | Keep the mask as the source and store several polygons |
| 8 | Datasets only accept the views LHS, TOP and RHS | Add a general view; station views keep their meaning |
| 9 | COCO master YOLO labels sit in `yolo/labels`, away from the images, so YOLO probably cannot train on it directly **(inferred)** | YOLO export writes the standard layout and a test loads it |
| 10 | COCO master drops images with no accepted boxes | Add "reviewed, no objects" so clean images can be used as background |
| 11 | D-FINE dataset config has absolute paths for this PC | Generate a config per run; leave the vendored files alone |
| 12 | D-FINE does not write `last.pth` in its final phase (the last 20 epochs of the current config) | Tell the user which epoch a resume will start from |
| 13 | D-FINE has no pause or early stopping | Stop after a finished epoch, then resume from the checkpoint |
| 14 | D-FINE downloads backbone weights when it starts without a checkpoint | Always start from a local file. Only the S size is present |
| 15 | D-FINE trains boxes only | Say so in the UI; masks remain available in COCO export |
| 16 | The D-FINE image size appears in several config entries, and inference uses 640 | Allow 640 only until inference reads the size from the model package |
| 17 | Model packages accept only `model.onnx` | Allow a checksummed `.pth` package for D-FINE |
| 18 | The package guard blocks D-FINE because its licence is "not reviewed" | Decision 4 |
| 19 | `/trigger_retrain` and `/new_part/train` start training without a queue, and `/trigger_retrain` replaces `ws/` weights without validation | Make both take the GPU lock. Leave the promotion behaviour alone |
| 20 | Uploads are limited to 500 MB and package import reads the ZIP into memory | Stream uploads to disk, with a separate configurable limit |
| 21 | Loading a `.pth` file can run code | Accept weights only from an approved folder and from admins |
| 22 | The tests log in with a default admin password that also works with the station's user file | Change it before exposing the platform beyond this PC |

Per-view production models only know the class `present`. This plan does not change that workflow.

## 8. How the main parts will work

### Import

1. Stream the upload to a staging folder.
2. Check every archive entry before extracting: no absolute paths, `..`, links or drive letters, with limits on file count, total size and compression ratio.
3. Detect the format: COCO, YOLO or images only.
4. Validate one image at a time and record every issue.
5. Show a summary with counts and problems.
6. Commit only when the user confirms, in batches that can resume after a crash.

Invalid annotations are listed with their reason and kept in a downloadable report. Imported annotations start as pending review, and bulk approval is available to reviewers.

Your `MAINLINE R1-R2.v2i.coco` export is a good test case. It has 70 images and 347 boxes, with no missing files or invalid boxes. It also shows why category mapping matters: Roboflow adds an unused parent category with ID 0, so the real classes are 1 `ABSENT` and 2 `PRESENT`. The importer will offer to skip the unused parent and will store the original IDs.

### Training

- A worker process runs outside Flask, so a web restart does not stop training.
- It claims a queued job through the existing lease engine and starts the trainer with an argument list, never a shell string.
- One lock per GPU covers all projects. The operating system releases it if the worker dies.
- Each run has its own folder for config, logs, checkpoints and the dataset version checksum.
- Metrics come from D-FINE's `log.txt`, which has one JSON line per epoch.
- Preflight checks free GPU memory. The GPU has 12 GB and also serves live inspection, so the default is to refuse training while a live inspection is running.

The earlier D-FINE run finished 220 epochs. Its best result was epoch 180, with mAP50-95 0.453 and mAP50 0.972; the last epoch was lower at 0.359 and 0.871. Validation had only 14 images, so these numbers are a weak basis for choosing a production model.

### Registry and activation

- A finished run becomes a package with its checkpoint, checksum, classes, input size, dataset version and metrics.
- Activation records the previous model, so rollback is one step.
- D-FINE inference reads the active package and falls back to today's checkpoint path when none is active.
- YOLO models still reach `ws/` only through the existing `update_production_model` step.

## 9. Implementation sequence

Each phase ends with tests, a report and your approval before the next one.

| Phase | Create | Modify | Main tests |
| --- | --- | --- | --- |
| 2 Import | `annotation/importing/`, `migrations.py`, `platform_jobs/`, first `/platform` page | `annotation/store.py`, `routes.py`, `app.py` (register only) | Unsafe ZIPs, bad COCO files, duplicates, crash and resume, the R1-R2 export, pilot database migration |
| 3 Datasets | Dataset, category and statistics routes, dashboard | `store.py`, `project_mgmt/service.py` (duplicate fix, backup scope) | Isolation, splits without overlap, duplicate, removal and restore |
| 4 Studio | `static/platform/` canvas, `annotation/assist.py` | `store.py`, `operator.html`, `sam2_engine/` | Polygon rules, SAM2 unavailable, undo and autosave in the browser |
| 5 Review | `annotation/reviews.py`, review queue | `store.py`, `routes.py` | State changes, roles, comments, AI output never auto-approved |
| 6 Export | `annotation/exporting.py` | `coco_master.py` | Round trip: export then import; pycocotools and Ultralytics both load the result |
| 7 D-FINE | `launcher.py`, `worker.py`, `backends/dfine.py`, metrics | `training/execution/`, `registry.py`, `environment.py` | Fake trainer for control flow, one short real GPU run, kill and recover, GPU lock |
| 8 YOLO | `backends/yolo.py` | `training/registry.py`, two legacy training routes (lock only) | Short real run, no change to `ws/` |
| 9 Evaluation | `training/evaluation.py`, comparison pages | `training/models/` | Metrics checked against pycocotools, activate and roll back |
| 10 Production | Deployment notes | `runtime/dfine_torch.py`, `runtime/guard.py` | Station contract tests, full workflow, large-dataset import |

Phase 2 does not touch station inspection, `ws/`, SAM2 or training.

## 10. Test baseline

All 30 files in `tests/` ran on a copy of the project: **192 passed, 1 failed**.

- The failure is `test_export.py::RunTests::test_onnx_matches_pytorch_and_keeps_metadata`. ONNX export stops because the `onnxscript` package is not installed. It is unrelated to this plan's Phase 2.
- With six files running at once, the suite takes about 3.5 minutes. The slowest file is `test_annotation_import.py`. One file per process, each with its own project folder, worked reliably.
- The tests cover the API and page text. There are no browser tests for drawing, so Phase 4 needs them.
- The GitHub workflows come from upstream YOLOv5; I did not check whether they run these tests.

## 11. Decisions needed

| # | Question | Recommendation |
| --- | --- | --- |
| 1 | Where should platform data live? | Project SQLite for content, PostgreSQL for the station-wide index. Moving everything to PostgreSQL would mean rewriting the annotation and training storage, their tests, and project backup |
| 2 | New `/platform` page or more screens in `operator.html`? | New page with shared drawing code |
| 3 | Should accepted SAM2 masks become pending review? | Yes. Your specification requires it, but it changes current behaviour |
| 4 | Are the D-FINE and YOLO licences approved for your use? | You or your legal contact should decide. D-FINE's licence file is Apache 2.0. The code marks both as unreviewed. This does not block Phases 2 to 6 |
| 5 | What should automatic project backups contain? | Databases and settings on each autosave; images and training files only in a manual full backup |

To use PostgreSQL, add `POSTGRES_PASSWORD` to `.env` yourself. Phase 2 can start without it.

## 12. Phase 2 result: import and validation

| Part | Where |
| --- | --- |
| Schema version 1, backup before upgrade | `annotation/migrations.py` |
| Safe extraction, limits | `annotation/importing/archive.py`, `limits.py` |
| COCO, YOLO and image-only checks | `annotation/importing/scan.py`, `geometry.py` |
| Job steps, saving, resume | `annotation/importing/jobs.py` |
| Background thread | `platform_jobs/runner.py` |
| API and page | `annotation/importing/routes.py`, `templates/platform.html`, `static/platform/` |
| Tests | `tests/test_dataset_import_readers.py`, `tests/test_dataset_import_api.py` |

Differences from the plan:

- Uploads have their own routes: `PUT /annotation/imports/<id>/archive` for a ZIP and `POST .../files` for batches of files. `POST .../scan` and `.../resume` were added.
- The station-wide PostgreSQL index moves to Phase 3, where the dashboard first uses it. Import jobs are stored in the project database.
- Only the columns that import needs were added. Later phases add theirs as new schema versions.

Behaviour to know:

- Imported annotations have `source = 'import'` and `status = 'draft'`.
- One polygon is stored as a polygon. Several polygons, or a COCO mask, are stored as a mask image.
- Annotations are skipped and reported when the stated image size differs from the real one, or when a box passes the image edge by more than 1 pixel.
- Identical images are kept once, choosing the copy with the most annotations.
- Uploads wait in `projects/_imports/` until they are saved or discarded.
- Images without a split use the existing `capture` value. Choosing split percentages belongs to Phase 3.
- An import that has started saving cannot be cancelled. It can be resumed after a crash.

## 13. Phase 3 result: dataset management, dashboard, copies, and backups

| Part | Where |
| --- | --- |
| Schema version 2: removed images, split history, dataset history | `annotation/migrations.py` |
| Details, images, categories, archive | `annotation/datasets/manage.py` |
| Train, validation, and test splits | `annotation/datasets/splits.py` |
| Counts and statistics, copies, thumbnails | `annotation/datasets/stats.py`, `copying.py`, `thumbnails.py` |
| Station-wide index and `GET /platform/overview` | `platform_index/` |
| New project ID for copied and imported projects | `project_mgmt/rebind.py` |
| Settings and full backups, restore by name | `project_mgmt/service.py` |
| Pages | `templates/platform.html`, `static/platform/common.js`, `dashboard.js`, `datasets.js` |
| Tests | `tests/test_dataset_management.py`, `tests/test_platform_projects.py` |

Differences from the plan:

- Removed images move to a `removed_images` table instead of getting a status. Existing exports, versions, and training code read `images` directly, so they cannot pick up a removed image.
- `DELETE /annotation/datasets/<id>` archives. Nothing in this phase deletes images, annotations, or datasets for good.
- Images are removed in groups with `POST .../images/remove`. There is no `DELETE /annotation/images/<id>`.
- Recent activity is part of `GET /platform/overview`.
- Category colours, version notes, and parent versions were not added, because nothing uses them yet.
- When PostgreSQL is not in use, the index is a separate file, `projects/_platform/index.db`. The station history file is not used for it.

Behaviour to know:

- Deleting an unused category moves later category IDs up by one, because published versions need IDs without gaps. Published versions keep their own category list.
- A split keeps Roboflow copies of one photo together. It does not recognise separate frames of the same scene.
- Each save writes a settings backup without images, masks, versions, or models, and the newest 10 are kept. Full backups are never removed automatically.
- Restoring a settings backup also puts back missing files from the newest full backup. The state before a restore is saved first.
- A copied project gets a new project ID, and its published versions get new checksums. Its training jobs and inspection results stay with the original.

Found in this phase, fixed in Phase 7: training jobs created in the same second were queued in the order of their random IDs.

## 14. Phase 4 result: Annotation Studio

| Part | Where |
| --- | --- |
| Open an image, save its changes, masks, undo of deletions | `annotation/studio.py` |
| Assistance models (SAM2 now, others by registration) | `annotation/assist.py` |
| HTTP API | `annotation/studio_routes.py` |
| Drawing code shared with the station's Annotate screen | `static/platform/shapes.js` |
| Studio page | `static/platform/studio.js`, `templates/platform.html` |
| Tests | `tests/test_annotation_studio.py`, `tests/test_annotation_studio_browser.py`, `tests/js/shapes.test.js` |

How saving works:

- `POST /annotation/images/<id>/changes` applies all changes to one image or none of them.
- The browser chooses the ID of a new annotation, so a repeated request has no second effect.
- Each annotation carries its last revision number. A change made from an older revision gets status 409 and is not saved.
- A changed shape or category returns the annotation to draft. Undo restores the shape, but not an earlier acceptance.
- Every edit of a mask writes a new mask file. Undo points back to the earlier file, so the original mask returns exactly.

Changed behaviour:

- A SAM2 mask kept on the station's Annotate screen is now a draft (decision 3). It used to be accepted at once. Existing annotations were not changed.
- SAM2 keeps the last image it read, so further points on the same image are fast. It holds at most 30 previews.

Limits to know:

- A polygon has one outline. It cannot hold a hole or several parts. A mask edited as a polygon keeps only its largest part, and the studio says so.
- Old mask files stay on disk. Nothing removes them yet.
- SAM2 shares the GPU with live inspection. It uses about 1.3 GB and unloads after 5 minutes without use.
- The browser tests need Chrome, and the drawing code tests need Node.js. They are skipped when these are missing.

## 15. Phase 5 result: review

| Part | Where |
|---|---|
| Comments, corrections, accepting many, history, audit file | `annotation/reviews.py` |
| Review decisions on one annotation (accept, reject, return, reopen) | `annotation/studio.py` |
| API | `annotation/studio_routes.py` |
| Close-ups of annotations | `annotation/datasets/thumbnails.py` |
| Review page | `static/platform/review.js`, `templates/platform.html` |
| Comments and history in the studio | `static/platform/studio.js` |
| Database version 3: `needs_correction` on images and annotations, `review_comments` | `annotation/migrations.py` |
| Tests | `tests/test_annotation_reviews.py`, `tests/test_annotation_studio_browser.py` |

How review works:

- The stored statuses stay `draft`, `accepted`, and `rejected`. "Needs correction" is a draft with a flag, so exports, versions, and training leave it out without a change to their code.
- Sending work back needs a reason. Changing the annotation, or marking it as corrected, returns it to review.
- A whole image can also be sent back, for example when a part was not annotated. That flag ends only when someone marks the image as corrected.
- Accepting many takes only drafts that were drawn by hand or imported, that did not change after the page was loaded, and that were not sent back. Annotations made by a model have to be opened and accepted one by one.
- Comments cannot be edited or deleted. Dataset copies carry them, and they return with a restored image.
- The history shows edits in a row by one person as one entry. The CSV file on the dataset page has every single entry.

Changed behaviour:

- Edits and decisions on the station's Annotate screen now record who made them. Earlier entries have no name.
- "Annotations to review" on the dashboard no longer counts work that was sent back. That is shown beside it.

Limits to know:

- One person at a time can have a project open for changes. This was so before. A second reviewer has to wait until the first closes it.
- An imported file does not say whether a person or a model made its annotations. They count as imported.
- An image that was sent back keeps its accepted annotations, and a version still includes them. Section 16 describes how exports treat such images.
- The station's Annotate screen shows work that was sent back as a normal draft, without the reason.

## 16. Phase 6 result: export

| Part | Where |
|---|---|
| Choice of images, COCO and YOLO writers, background job | `annotation/exporting.py` |
| API | `annotation/export_routes.py` |
| Export page | `static/platform/export.js`, `templates/platform.html` |
| Database version 4: `export_jobs` | `annotation/migrations.py` |
| Box and outline conversion, shared with versions | `annotation/coco_export.py` |
| Tests | `tests/test_dataset_export.py`, `tests/test_annotation_studio_browser.py` |

What a ZIP file holds:

- COCO: `images/<split>/` and one `annotations.json`, or `annotations/instances_<split>.json` for each split. Outlines and masks are included.
- YOLO: `images/<split>/`, `labels/<split>/`, and `data.yaml`. Boxes only.

How it works:

- The source is a published version or the annotations accepted now. Drafts and rejected annotations are never exported.
- An image that still has drafts or needs correction is left out, unless the user chooses otherwise. Parts without an annotation would teach a model that nothing is there.
- The job reads a snapshot of the database, so people can keep working.
- Every photo is compared with its stored checksum. A changed or missing photo is left out and named. In a published version it stops the export.
- A photo with a rotation tag loses that tag, because boxes follow the stored pixels and training tools would turn the photo.
- ZIP files are kept in `projects/_exports/`, outside the project, so backups and project copies stay small. Someone with maintenance or admin rights has to delete them.

Changed behaviour:

- Mask conversion reads the mask as a whole instead of pixel by pixel. The result is the same.
- An annotation with a mask but no polygon can now be part of a version. Before, it stopped publishing.

Limits to know:

- A published version keeps partly reviewed images. The dialog that creates a version now says so.
- YOLO export has no outlines. A dataset for segmentation training needs COCO.
- An export that was interrupted has to be started again.
- The older COCO export on the station's Annotate screen is unchanged. It writes annotation files without images.

## 17. Phase 7 result: D-FINE training

| Part | Where |
|---|---|
| Runs: start, pause, resume, stop, results | `training/runs.py` |
| API under `/training/runs` | `training/run_routes.py` |
| Worker process, its start, GPU lock, station signal | `training/process/` |
| D-FINE settings, command, metrics | `training/backends/dfine.py` |
| The process that trains | `training/backends/dfine_entry.py` |
| Pages | `static/platform/training.js`, `static/platform/chart.js`, `templates/platform.html` |
| Tests | `tests/test_training_runs.py`, `tests/fake_dfine.py`, `tests/test_annotation_studio_browser.py` |

How it works:

- A run uses a published dataset version. Its files are compared with their checksums at the start and again before training.
- A run is a normal training job in the existing queue. The worker claims it with the existing lease engine. Jobs that were only planned in the older screens are never started.
- One worker trains one run at a time, for all projects. A file lock that the operating system releases makes sure of that.
- The worker is no child of the web application. Restarting or stopping the application does not stop training.
- Each run has its own folder: `projects/<name>/tools/tool_001/training_runs/<job>`. A folder inside `D-FINE/` is refused, so the model for inspection cannot be overwritten.
- D-FINE's own files are not changed.
- Checkpoints are written to a second file first, so a crash cannot damage the last good one. The best model is kept across a pause.

The station goes first:

- Training waits while the camera line is armed, during an inspection, and for 5 seconds after it.
- Training leaves 3 GB of GPU memory free (`AIE_TRAINING_GPU_RESERVE_MB`).
- Measured with the 70 photos of R1-R2 on the RTX 4070: a D-FINE inspection took about 85 ms alone and 91 ms during training (median), 183 ms at most. Training used up to 5.7 GB.

Changed behaviour:

- Jobs queued in the same second now keep their order.
- A project cannot be renamed, deleted, or recovered while it trains. A copy of a project has no trainings.

Limits to know:

- D-FINE learns boxes only, not outlines.
- Only the start weights for size Small are installed.
- A pause during the last tenth of a run repeats that last part.
- The older `/trigger_retrain` and `/new_part/train` got the GPU lock in Phase 8.
- Trained models cannot be used for inspection yet. That is Phases 9 and 10.
- Run folders take a few hundred MB each and cannot be deleted from the page yet.
- The licences of D-FINE and YOLO are still to be confirmed before commercial use.

## 18. Phase 8 result: YOLO training

| Part | Where |
|---|---|
| YOLO settings, dataset folder, metrics | `training/backends/yolo.py` |
| The process that trains | `training/backends/yolo_entry.py` |
| Shared by D-FINE and YOLO | `training/backends/common.py`, `training/backends/child.py` |
| Choice of backend | `training/backends/__init__.py`, `training/runs.py`, `training/process/worker.py` |
| GPU lock for all trainings | `training/process/gpu.py`, `/trigger_retrain` and `/new_part/train` in `app.py` |
| Page | `static/platform/training.js`, `templates/platform.html` |
| Tests | `tests/test_training_yolo.py`, `tests/fake_dfine.py`, `tests/test_annotation_studio_browser.py` |

How it works:

- YOLO uses the runs, queue, worker, pause, charts, and station guard of Phase 7. It trains with the installed Ultralytics package, which is not changed.
- YOLO11 and YOLOv8 are offered in the sizes whose start weights are in `yolo/`: YOLO11 Nano, Large, and Extra large, and YOLOv8 Nano. Nothing is downloaded.
- Ultralytics repairs damaged photos in place and writes caches beside the labels. So each start gets a `work` folder with links to the photos and copies of the labels. It is removed when the run ends or pauses.
- A photo that Ultralytics would repair, or turn because of a rotation tag, is copied instead of linked.
- The training process has no network access. Ultralytics would otherwise download files, install packages, and send usage data.
- Too little GPU memory ends the run with a message. Ultralytics alone would continue with a smaller batch than the user chose.
- A run cannot write into `ws/` or `yolo/`.

The older retrain functions:

- They take the GPU lock, and the training process keeps it until it ends. While another training runs, they answer with an error and change nothing.
- Trainings from the page wait while an older retrain runs, and the page says so.
- What they train and which weights they replace is unchanged. They do not wait for inspections.

Measured with the 70 photos of R1-R2 on the RTX 4070: 100 epochs of YOLO11 Nano took 92 seconds and 1.3 GB of GPU memory. A D-FINE inspection took 88 ms alone and 85 ms during training (median), 190 ms at most.

Limits to know:

- YOLO learns boxes only here, not outlines.
- The YOLOv5 sizes can be planned in the older screens but not trained here. The installed `yolov5x6.pt` has a format that Ultralytics does not read.
- A pause before the first epoch is saved starts the run from the beginning.
- Ultralytics is licensed under AGPL-3.0. Commercial use needs a legal check or a licence from Ultralytics.

Found in this phase and fixed in Phase 9: `/trigger_retrain` needed no sign-in and put `camera_view` into Python code that it runs. `/new_part/train` needed no sign-in either.

## 19. Phase 9 result: evaluation and model registry

| Part | Where |
|---|---|
| Matching boxes, precision, recall, confusion matrix, mAP | `training/detection.py` |
| Evaluations: start, stop, results, comparison | `training/evaluation.py` |
| The process that runs a model on photos | `training/backends/evaluate_entry.py` |
| Evaluations in the worker | `training/process/evaluate.py`, `training/process/children.py`, `training/process/worker.py` |
| Trained weights into the registry | `training/packages.py` |
| Versions, activate, deactivate, go back, integrity | `training/models/registry.py`, `training/models/schema.py` |
| HTTP | `training/evaluation_routes.py` |
| Pages | `static/platform/models.js`, `static/platform/evaluation.js`, `templates/platform.html` |
| Tests | `tests/test_model_evaluation.py`, `tests/fake_evaluate.py`, `tests/test_annotation_studio_browser.py` |

Registry:

- A finished run is added with a copy of its best weights and their checksum in `model_packages/<model_id>/`. It keeps the dataset version, settings, metrics, and date of the training.
- The D-FINE model of the station can be added as a copy, to compare new models with it.
- Changed or missing weights are refused when a model is activated, evaluated, or downloaded.
- Going back returns to the model that was active before, one step at a time.
- Activating a model only records the choice. Section 20 describes how inspection uses it.
- Loading a checkpoint can run code. So only weights of this application's own runs and of the station can be added. A project package can also contain weights, so import only packages from people you trust.

Evaluation:

- A model is measured on the training, validation, or test photos of a published version, or tried on up to 60 chosen images.
- The worker runs evaluations before waiting trainings, one at a time, and pauses them for inspections. A running training is finished first.
- mAP is calculated by pycocotools. A test compares it with faster-coco-eval.
- Precision, recall, and the confusion matrix can be shown for any confidence from 5%. The start value is 40%, as in the D-FINE inspection.
- Photos with which the model was trained are counted and reported.
- YOLO photos are shrunk exactly as in training. Ultralytics' `predict` rounds differently, which lowered mAP50-95 from 0.447 to 0.399 for the small parts here.
- Results are in `model_registry.db` and `evaluations/<id>/result.json`. Settings backups leave the result files out.

The older retrain functions need a sign-in now, and `/trigger_retrain` accepts only LHS, TOP, and RHS.

Limits to know:

- Models and evaluations cannot be deleted from the page yet.
- Boxes are measured, outlines are not.
- Any signed-in user, also an operator, can start the older retrain functions.

Found in this phase and fixed in Phase 10: other `/new_part/*` routes needed no sign-in either and did not check `part_id` before using it in a folder path.

## 20. Phase 10 result: production integration

| Part | Where |
|---|---|
| Choice and loading of the project's model | `runtime/project_model.py` |
| D-FINE inspection with that model | `runtime/dfine_torch.py`, `/detect_dfine`, `/analyze_dfine`, and `/dfine/status` in `app.py` |
| Activation loads the model first | `training/routes.py`, `training/evaluation_routes.py` |
| Station screens show the model in use | `templates/operator.html`, `templates/index.html` |
| Sign-in and safe names for new parts | `app.py`, `new_part_workflow.py` |
| Faster large imports | `annotation/importing/jobs.py`, `annotation/store.py` |
| Tests | `tests/test_production_integration.py`, `tests/test_annotation_studio_browser.py`, `tests/test_dataset_import_api.py` |

Which model inspects:

- D-FINE inspection uses the active D-FINE model of the project that is open in the session of the user. Without an open project it refuses with "Open a project first". When the open project has no active model that can inspect, it uses the station's own model. A photo whose parts are at the places of another camera view than the chosen one gets no result, only an error that names the right view.
- YOLO inspection is unchanged. YOLO weights reach `ws/` only through the older update step. An active YOLO model from the platform is not used by inspection, because the YOLO inspection needs the checkpoints 1 to 29 and their class names.
- A model needs a category ABSENT (in any case). Without one it could never report a missing part, so the station keeps its own model and says why.
- An active model with changed or missing weights stops the inspection with an error. Another model is never used silently.

Activation:

- The model is loaded and checked before the switch. A model that does not load is refused, and the active one stays.
- A D-FINE model whose training photos have no ABSENT annotation is refused, also when going back, because it would report missing parts as OK. The model page says why and has no "Activate" button. If the dataset version is not in the project, as after an import from another project, this cannot be checked and the model is accepted.
- Going back takes effect with the next photo. Deactivating returns to the station's own model.
- Checkpoints are loaded as plain data, so they cannot run code. This also holds for models from imported project packages.
- `runtime/guard.py` still refuses packages in the general runtime, because the licences are not confirmed. The D-FINE inspection does not go through it, as before.

Deployment:

1. Train, evaluate on test photos, and compare with "Station D-FINE" in the Model Registry.
2. Activate the model, then open the project at the station and choose D-FINE. The analyze screen names the model in use, and so does the live screen after each cycle.
3. Check the first photos by hand. "Go back" or "Deactivate" undoes the change at once.

Measured on the RTX 4070 with photos of R1-R2: activation 0.5 s. Inspections took 90 ms with the station's own model and 80 ms with a registered copy of it (83 ms during a training), with identical results. The slowest inspection during a switch took 425 ms.

Large imports: 3,000 photos with 12,000 boxes were saved in 7.6 s instead of 36 s, and 10,000 photos in 64 s with at most 175 MB of memory. Before, saves every 20 photos kept other requests waiting until they failed.

Limits to know:

- D-FINE inspections are still not stored in the station history, as before.
- One project has one active model for all three camera views.
- Any signed-in user can use the new-part functions, also to replace the YOLO weights.

After Phase 10, `/clear_detection_history`, `/clear_results`, `/upload_training_zip`, and `/upload_annotated_image` got the sign-in requirement too. The last one also accepts only LHS, TOP, and RHS now.

Found but not changed: `/export_feedback`, `/report_mistake`, and the `/florence2/*` functions need no sign-in.

## 21. Guided steps and automatic annotation

The platform page leads through seven steps: upload dataset, annotate by hand, auto annotate, review, download, train model, use model. `GET /platform/workflow` tells how far a dataset is. All earlier pages and addresses still work.

| What | Where |
|---|---|
| Learning from samples | `annotation/autolabel/teach.py` |
| Background job and API | `annotation/autolabel/jobs.py`, `annotation/autolabel/routes.py` |
| SAM2 features and outlines for many cut-outs | `annotation/sam2_engine/runtime.py`, `annotation/sam2_engine/lifecycle.py` |
| Table `autolabel_jobs` (schema version 5, added with a backup) | `annotation/migrations.py` |
| Progress of the steps | `platform_index/workflow.py`, `static/platform/workflow.js` |
| Pages | `static/platform/auto.js`, `templates/platform.html`, `static/platform/platform.css` |
| Tests | `tests/test_auto_annotation.py`, `tests/test_annotation_studio_browser.py` |

Automatic annotation:

- Samples are photos where every annotation was made or accepted by a person. The goal is 20 per dataset, at least 3 are needed, and at most 60 are used.
- Shared image points place each sample on a new photo. The SAM2 features then show the exact place and the most similar sample, which gives the category. Samples with boxes give boxes, samples with outlines give outlines.
- Results are drafts with the source `sam2-auto`. A place that looks different from all samples, or where the samples disagree, is marked as needs correction. A photo unlike all samples stays empty and is listed.
- Photos with annotations are never changed. "Redo" replaces only drafts that nobody touched.
- The camera line, inspections, and trainings go first on the GPU.
- In the review, a person can now accept chosen photos together with the annotations made by SAM2. The API needs `include_model` for that. Unsure annotations always stay behind.

Measured with 20 samples: 242 of 250 parts on 50 photos of R1-R2 in 45 s with 1 extra box, and all 822 parts in two runs on the Basler photos. The right category was found each time. These photos show few different vehicles, so new vehicles can give worse results. No place in them has both PRESENT and ABSENT, so telling the two apart was only tested with photos where parts were painted out.

RT-DETR is the fourth training method:

| What | Where |
|---|---|
| Settings, start weights, and problems | `training/backends/rtdetr.py`, which reuses the file handling of `yolo.py` |
| Training and evaluation process | `training/backends/yolo_entry.py`, `training/backends/evaluate_entry.py` |
| Trainer and model family | `training/registry.py`, `training/models/families.py` |
| Start weights | `yolo/rtdetr-l.pt` from the Ultralytics assets release v8.4.0, SHA-256 `6de60b10d4bc566f00cda0f5b4d64afe4b66d48dc9695d2171effb7859d8e73f` |

- It learns after every batch. Ultralytics normally collects 64 photos first. With 49 training photos the model then learned nothing in 20 epochs.
- Photos are stretched to a square in training and in the evaluation.
- It uses the YOLO files of a dataset version, so older versions can be trained too.
- Station inspection cannot use it. Its licence must be verified before commercial use, as for the other Ultralytics models.

The platform is the start page: `/` leads to `/platform`, which has its own sign-in form. The station screens are unchanged and moved from `/` to `/station`. `/advanced` and all API addresses are as before.

Each user can change the own password on `/platform#account` (`POST /auth/password`, `new_part/auth.py`). New passwords are stored with the scrypt hash of Werkzeug, older ones keep working until they are changed. A change ends the other sign-ins of that account. Tests use accounts of their own (`tests/conftest.py`, `AIE_USERS_FILE`).

Image sizes for training are in `training/backends/common.py` (`IMAGE_SIZES`). 2448 × 2048 is a whole photo of the Basler cameras. The networks need multiples of 32, so D-FINE gets 2464 × 2048 and Ultralytics a side of 2464. Measured on an RTX 4070 with 12 GB: D-FINE Small fits with batch size 1, YOLO11 Nano and YOLOv8 Nano with 2; YOLO11 Large and Extra large and RT-DETR Large do not fit. On 12 photos YOLOv8 Nano reached mAP50 0.91 after 60 epochs and D-FINE Small 0.12 after 90. Registered models keep the network size, 2464 × 2048; the pages show the size that was chosen.
