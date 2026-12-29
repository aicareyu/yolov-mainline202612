# Stage 12 — Shared COCO master dataset

This stage adds one immutable COCO version that both trainers read. It does not train a model, run inference, export ONNX, or change a licence.

## Existing architecture reused

- Working annotations stay in `annotation/store.py`: datasets, classes, images, annotations, and revisions in `tools/tool_001/annotations.db`.
- Box checks reuse `validate_box()`. COCO box conversion reuses `annotation/coco_export.py` `_coco_annotation()`.
- Version metadata stays in the existing project database `tools/tool_001/training_dataset_management.db`.
- The older YOLO version builder, `annotation/training_dataset_builder.py` `build_dataset()`, is unchanged. Those versions remain draft, verified, or archived.
- Training jobs still go through `training/jobs.py` `create_job()` and `training/dataset_adapter.py` `assess_dataset()`.
- `training/execution/process.py` `DisabledProcessLauncher` is unchanged and remains disabled.
- The annotation screen in `templates/operator.html` gained one panel. The existing dataset, COCO export, and YOLO builder controls remain.

## Canonical COCO master format

`annotation/coco_master.py` `publish_master()` writes a new folder:

`tools/tool_001/coco_masters/<version_id>/`

| File | Role |
| --- | --- |
| `master_manifest.json` | Version record and checksum |
| `coco/instances_train.json` | Train COCO document |
| `coco/instances_val.json` | Validation COCO document |
| `coco/instances_test.json` | Test COCO document |
| `images/<split>/<filename>` | Copy of the source image |
| `yolo/labels/<split>/<stem>.txt` | Derived YOLO text |
| `yolo/dataset.yaml` | Derived class map |
| `yolo/export_manifest.json` | YOLO preparation record |
| `dfine/input_reference.json` | D-FINE pointer at the same COCO files |

Each COCO document has `images`, `annotations`, and `categories`. Image records keep width, height, file name, source image id, source relative path, and sha256. Annotation records keep the COCO bbox, category id, source annotation id, and source. Categories use the stored class id and name. Class ids are not renumbered.

Draft and rejected boxes are listed under `excluded` and are not written as ground truth. An accepted polygon or mask that cannot be converted is an error, and the version is not published. A box with no polygon is stored as a box.

## Dataset version lifecycle

| State | Meaning |
| --- | --- |
| Working dataset | Editable rows in `annotations.db`. |
| Validation report | `validate_master()` reads those rows and writes nothing. |
| Published | One new folder and one `coco_master_versions` row. `status` is `published`. `editable` is false. |

A change to the working dataset does not alter a published folder. `POST /annotation/coco-master/versions/<id>/edit` returns 409: "A published dataset version cannot be edited. Create a new version." There is no update statement for a published manifest.

The older YOLO builder versions are a separate lifecycle (`draft`, `verified`, `archived`). Publishing a COCO master does not rewrite them.

## Split-generation procedure

`split_mode` is either `preserve` or `seeded`.

- `preserve` uses the image's current `split`: `train`, `valid`, or `test`. `valid` is stored as COCO/YOLO `val`. A capture image, or any other split, is an error. No seed is invented.
- `seeded` assigns every image that has an accepted box. The seed and ratios are stored in `master_manifest.json` under `split`. Images are ordered by `image_id`, shuffled with `random.Random(seed)`, and counted with `_split_counts()`. The same images and the same seed produce the same assignment. An image is placed in one split. With three or more images, each split receives at least one image when the ratios are positive and sum to 1. Fewer images, an empty dataset, or a ratio that cannot fill a split returns a validation error and does not publish.

Class ids and names are the dataset class list on every split.

## Manifest and checksum structure

`master_manifest.json` records dataset id, version id, project id, version name, status, image count, annotation count, class mapping, split mode, seed, ratios, assignments, creation time, relative directory, file paths, and a sha256 for each image, COCO file, YOLO label, and `dataset.yaml`.

`manifest_sha256` is the sha256 of that document with the checksum field cleared. `verify_master()` recomputes it and re-hashes the listed files. It also checks that both trainer reference files name the same version id and checksum.

The new table `coco_master_versions` in `training_dataset_management.db` stores the same identity fields. The annotation database schema was not changed.

## YOLO preparation flow

`prepare_trainer(..., "yolo_compatible")` returns the existing `yolo/export_manifest.json` reference. It does not rewrite files. Labels use the canonical class id and the normalized box from the accepted annotation. Image membership comes from the published assignment. The reference stores `dataset_version_id` and `manifest_sha256`.

## D-FINE preparation flow

`prepare_trainer(..., "dfine")` returns `dfine/input_reference.json`. That file points at the same COCO documents and the same version id. `separate_ground_truth` is false. No second annotation set is written. D-FINE training and inference stay disabled.

## Training job snapshot integration

`training/jobs.py` `create_job()` adds `dataset_master` to the job snapshot:

- dataset id
- dataset version id
- manifest checksum
- class mapping
- split configuration, including seed when the version is a COCO master
- trainer preparation reference

A published master is accepted by `assess_dataset()` when its checksum matches and its class map matches the configuration. An older YOLO training version still resolves through `version_details()`. Its snapshot source is `yolo_training_dataset`, with `split.mode` `preserved` and `seed` null, because that builder did not store a seed.

Existing job rows are not rewritten. `DisabledProcessLauncher.available` remains false. Creating a job record does not launch a process.

The configuration document still stores `dataset_format` as `YOLO detection` because `Trainer.dataset_formats` allows only that value. The D-FINE preparation reference records format `COCO`.

## API and UI changes

New routes, all inside the open project:

| Method | Path | Action |
| --- | --- | --- |
| POST | `/annotation/coco-master/validate` | Read-only validation |
| POST | `/annotation/coco-master/publish` | Publish after `confirm: true` |
| GET | `/annotation/coco-master/versions` | List published versions |
| GET | `/annotation/coco-master/versions/<id>` | Version details |
| GET | `/annotation/coco-master/versions/<id>/verify` | Checksum verification |
| POST | `/annotation/coco-master/versions/<id>/prepare` | Return a trainer reference |
| POST | `/annotation/coco-master/versions/<id>/edit` | Always 409 |

The annotation screen has a "COCO master version" panel with validate and publish. It states that a published version cannot be edited. It does not offer an edit control.

## Database changes

One additive table, `coco_master_versions`, in the existing `tools/tool_001/training_dataset_management.db`. It is created on publish. No annotation table, training-job table, or station table was altered. No existing dataset files were deleted.

## Tests

The suite that existed before the final regression tests:

`python3 -m unittest discover -s tests -p 'test_*.py'`

**167 passed, 0 failed, 0 skipped, 217.906s.**

Focused file after the regression tests: `python3 -m unittest discover -s tests -p 'test_coco_master.py'`

**11 passed, 0 failed, 0 skipped, 17.815s.**

Full suite after those tests: `python3 -m unittest discover -s tests -p 'test_*.py'`

**173 passed, 0 failed, 0 skipped, 236.539s.**

The focused file covers COCO publication, image and category references, deterministic seeded splits, disjoint splits, immutability, checksum failure after a label change, YOLO and D-FINE references to the same version, training-job snapshots, invalid boxes, an empty dataset, and an empty version list. The final regression tests add:

- a missing image file blocks validation and publication, and the image record remains listed
- class id `9` is rejected as a category that does not match the class mapping, and no version folder is created
- changing `manifest_sha256` in a published manifest makes verification fail with "The manifest checksum does not match its contents." and blocks both trainer preparations
- `POST .../edit` returns 409, a second publish creates a new version, and the first version's files and management row stay byte-for-byte the same
- two seeded validations and two seeded publications with seed `17` store the same `image_id` assignment

`list_images()` orders by `created_at`. That order is not a filename order and is not the split key. Seeded assignment sorts `image_id` and then shuffles with the stored seed. The earlier filename-order check failed because it required `a.jpg`, `b.jpg`, `c.jpg` from the image list. Listing order was left unchanged.

One regression test publishes a COCO master and then builds the older YOLO version from the same working dataset. `annotations.db` bytes are unchanged after both writes. The YOLO `dataset.yaml` still maps class `0` to `present`, and the COCO checksum and split assignment are unchanged. The older builder tests remain in the full suite.

Production dataset compatibility has not yet been verified. `projects/project_list.json` has no projects, and these tests use temporary projects only. No production annotation project was created.

## Known limitations and next-stage dependencies

- **PARTIALLY READY** for comparison data. A published version can be shared. No project dataset is selected in `projects/project_list.json`, and no lot, part, or day split rule is implemented.
- **BLOCKED** for training and D-FINE execution. The launcher, licence gates, and ONNX adapter are unchanged.
- **NOT IMPLEMENTED** for evaluation, shadow run, and R1/R2 splitting.
- The older COCO export under `tools/tool_001/exports/coco/` is still a separate write. It is not the published master.
- The older YOLO builder can still create its own version from the working annotations. New comparison jobs should use a published COCO master so both trainers share one checksum.
- `dataset_format` on a training configuration remains `YOLO detection` even when the D-FINE preparation points at COCO.
- Seeded assignment identity is `image_id`. Two separately registered copies of the same picture are different images.
- Image listing order is `created_at`. Equal timestamps do not produce a filename order. That display order was not changed.
- Production dataset compatibility has not yet been verified. There is no stored production annotation project to open.

## Status

| Item | Status |
| --- | --- |
| COCO master publication | READY |
| Immutable published version | READY |
| Deterministic seeded split | READY |
| Preserved existing splits | READY |
| YOLO text derived from the master | READY |
| D-FINE COCO reference to the same master | READY |
| Training job snapshot | READY |
| Trainer execution | BLOCKED |
| Evaluation, shadow run, R1/R2 | NOT IMPLEMENTED |
| Production dataset compatibility | NOT VERIFIED |
