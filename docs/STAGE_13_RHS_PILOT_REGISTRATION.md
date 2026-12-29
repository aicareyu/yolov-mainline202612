# Stage 13 — RHS pilot registration

This registration copies the existing 640×640 Roboflow export into one isolated project. It does not approve that export as the final production-resolution dataset.

The earlier source investigation remains in `docs/STAGE_13_RHS_PRODUCTION_SOURCE_INVESTIGATION.md`. The original 3840×2160 captures are still unlabeled. No 2480-pixel source was found.

## Project

| Field | Value |
| --- | --- |
| Project ID | `75d4dc10-41d7-4a22-bf9a-fb781471ba30` |
| Project name | `RHS - 640px Roboflow Pilot` |
| Project folder | `/home/careyu/Desktop/yolov5-Mainline/projects/RHS - 640px Roboflow Pilot` |
| Dataset ID | `364d16a2-4c44-4c45-acfc-42d2cf64fab9` |
| Dataset name | `RHS_Roboflow_Import` |
| View | RHS |
| Created | 2026-12-19T10:37:27+05:30 |
| Last opened | null |

The requested name used an en dash. The project API accepts letters, digits, spaces, `_`, and `-` only. The registered name uses a hyphen.

Registration used `project_mgmt.service.create_project()` and `annotation.roboflow_import.import_source()`. Those are the functions behind `POST /projects` and `POST /annotation/imports/rhs`. The project was not opened.

## Source

| Field | Value |
| --- | --- |
| Source path | `/home/careyu/Desktop/yolov5-Mainline/datasets/rhs` |
| Source ZIP | `/home/careyu/Downloads/mainline_rhs_2.v2i.yolov8.zip` |
| ZIP SHA-256 | `256cc25c6ec4a6a98a62e6aff03218de3342bbbcd225ff661399100d969c76c3` |
| Source tree SHA-256 | `9ee20d17afc4573ea2b34240ccc36a1c0e57e1ce8c46b592b7db96389d9fd699` |
| Roboflow project | `mainline_rhs_2`, version 2 |
| Image size | 640×640 |
| Nature | Resized and stretched Roboflow export |

The project description records the source path, the 640×640 size, the ZIP path, the source checksum, and that this is not the final production-resolution dataset.

LHS, TOP, the seven-image 3840×2160 export, and the 306-image collection were not imported.

## Imported counts

| Item | Count |
| --- | --- |
| Images | 28 |
| Annotations | 209 |
| Train images | 20 |
| Validation images | 4 |
| Test images | 4 |
| Class | `0` `present` |
| Skipped images | 0 |
| Duplicate records | 0 |
| Invalid labels | 0 |
| Missing labels | 0 |
| Missing images | 0 |

The existing importer stores each box as a draft manual box. All 209 annotations have status `draft`, source `manual`, class id `0`, and class name `present`. They were not accepted and were not published.

## Validation

Read from the project annotation database after import:

- One dataset, view RHS, project id `75d4dc10-41d7-4a22-bf9a-fb781471ba30`.
- Class mapping is only `0` = `present`.
- 28 images, all stored as 640×640.
- Split counts are train 20, valid 4, test 4.
- 209 boxes. Every box is normalized, inside the image, and has positive width and height.
- Each copied image SHA-256 matches the source image with the same checksum.
- Each image kept the source split.
- Each image's stored boxes match the source label file for that checksum.
- Import report `source_unchanged` is true and `checksums_match` is true.
- `dataset_imports.manifest_sha256` is `9ee20d17afc4573ea2b34240ccc36a1c0e57e1ce8c46b592b7db96389d9fd699`.

## Source immutability

| Check | Before | After |
| --- | --- | --- |
| `datasets/rhs` tree SHA-256 | `9ee20d17afc4573ea2b34240ccc36a1c0e57e1ce8c46b592b7db96389d9fd699` | same |
| ZIP SHA-256 | `256cc25c6ec4a6a98a62e6aff03218de3342bbbcd225ff661399100d969c76c3` | same |

`/home/careyu/vision_inspection_/rhs_imges` and `/home/careyu/Downloads/mainline_rhs_2.yolov8` were not written. No other project existed before this registration.

## Isolation

- `projects/project_list.json` contains only this pilot project.
- `lastOpened` is null. `create_project()` does not open the project and does not bind an inspection session.
- Station inspection uses a session project only after `POST /projects/open`. That route was not called.
- No `coco_masters` folder exists in the project.
- The project template wrote `tools/tool_001/models/v1/model.json` with `"file": null` and `"active": true`. That is the blank project slot. No model file was attached, and no model package was activated.

## Warnings

- The imported boxes are drafts. A later COCO publish would exclude them until they are accepted.
- This pilot uses the 640×640 stretched export. It is not the 3840×2160 capture set.
- The project name uses a hyphen because the en dash is outside the project-name character set.

No registration failure occurred.

## Status

`REGISTRATION_STATUS: COMPLETED`

`COCO_PUBLISHING_STATUS: STOPPED`

`TRAINING_STATUS: NOT STARTED`
