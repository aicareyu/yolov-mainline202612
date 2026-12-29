# Stage 13 — Production dataset discovery

Phase 1 only. This inspection did not register, publish, train, or change any image, label, or database.

Stage 12 remains closed. Production dataset compatibility is still **NOT VERIFIED**.

## 1. Dataset discovery summary

No annotation project is open. `projects/project_list.json` contains `"projects": []`. No `annotations.db` exists under the repository.

The configured view datasets are three Roboflow YOLOv8 exports:

- `datasets/lhs` — project `mainline_lhs-1`, version 1
- `datasets/rhs` — project `mainline_rhs_2`, version 2
- `datasets/top` — project `mainline_top_1`, version 1

Each export uses class `0` `present`, normalized YOLO boxes, and train/valid/test folders. The matching ZIP archives are in `/home/careyu/Downloads`. `datasets/incoming` does not contain those archives. `AIE_LHS_ZIP`, `AIE_RHS_ZIP`, `AIE_TOP_ZIP`, and `AIE_PROJECTS_ROOT` are unset.

These exports are the only annotated datasets the application configuration names for the three inspection views. A later read-only measurement of `datasets/rhs` is in section 13. Those 28 files are 640×640 JPEG images. No RHS image with a 2480-pixel side was found in the repository or in Downloads. A separate RHS folder, `/home/careyu/Downloads/mainline_rhs_2.yolov8`, contains 7 images at 3840×2160. The original camera files were not found as unlabeled captures.

The existing RHS importer preview read `datasets/rhs` and reported it ready: 28 images and 209 boxes, class `0` `present`, no invalid labels, no missing labels, and no duplicate records. The preview wrote nothing. Source tree SHA-256: `9ee20d17afc4573ea2b34240ccc36a1c0e57e1ce8c46b592b7db96389d9fd699`.

## 2. Candidate dataset inventory

| Candidate | Path | Format | Images | Boxes | Classes | Size | Splits | Classification |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LHS Roboflow export | `datasets/lhs` | YOLO detection | 22 | 85 | `0` `present` | 640×640 | train 16, valid 2, test 4 | Export |
| RHS Roboflow export | `datasets/rhs` | YOLO detection | 28 | 209 | `0` `present` | 640×640, measured | train 20, valid 4, test 4 | Derived export |
| TOP Roboflow export | `datasets/top` | YOLO detection | 19 | 47 | `0` `present` | 640×640 | train 13, valid 2, test 4 | Export |
| LHS archive | `/home/careyu/Downloads/mainline_lhs-1.v1i.yolov8.zip` | Roboflow YOLOv8 ZIP | 22 | 22 label files | `present` | same export | train/valid/test | Archive of the derived export |
| RHS archive | `/home/careyu/Downloads/mainline_rhs_2.v2i.yolov8.zip` | Roboflow YOLOv8 ZIP | 28 | 28 label files | `present` | 640×640, measured | train/valid/test | Archive of the derived export |
| TOP archive | `/home/careyu/Downloads/mainline_top_1.v1i.yolov8.zip` | Roboflow YOLOv8 ZIP | 19 | 19 label files | `present` | same export | train/valid/test | Archive of the derived export |
| Separate RHS folder | `/home/careyu/Downloads/mainline_rhs_2.yolov8` | YOLO detection | 7 | 55 | `0` `present` | 3840×2160, measured | train only | Separate export with no resize recorded |
| Group 0 | `train0`, `valid0`, `test0` | YOLO detection | 1238 | 18083 | `0` and `1` | 2048×1152 | 1083 / 103 / 52 | Older annotated set, later used for training |
| Group 1 | `train1`, `valid1`, `test1` | YOLO detection | 516 | 7509 | `0` and `1` | 3840×2160 | 361 / 103 / 52 | Older annotated set, later used for training |
| Group 3 | `train3`, `valid3`, `test3` | YOLO detection | 747 | 11271 | `0` and `1` | 2048×1152 and 2048×1536 | 654 / 62 / 31 | Older annotated set, later used for training |
| New-part sample | `incoming_annotations/new_parts/lhs/new_part_001` | YOLO labels plus manifest | 6 | 6 | label class `3` | 3840×2160 | none | Small new-part capture set |
| DINO staging | `incoming_annotations/dino_staging` | images only | 12 | 0 | none | not a labeled set | none | Unlabeled staging images |

`data.yaml` for each view export records `nc: 1` and `names: [present]`. The extracted YAML `path` was rewritten to the absolute dataset folder. Image and label bytes otherwise match the ZIP archives. The ZIP README records `Resize to 640x640 (Stretch)` and no augmentation.

Group folders have no `data.yaml` and no camera-view name. Each contains `labels.cache`. Their image filenames do not overlap `datasets/lhs`, `datasets/rhs`, or `datasets/top`.

No COCO `instances_*.json` master and no annotation database were found. `runs/train` and `runs/detect` are training and detection outputs, not annotation sources.

Unconfigured archives in Downloads, including `hanger-inspection.zip`, contain images and no label files. They are not the configured mainline annotation dataset. Two `vani-mainline-yolo-careyu` ZIP files are 246 bytes and contain no images.

## 3. Original versus generated classification

| Source | Classification |
| --- | --- |
| ZIP archives in Downloads for the three view exports | Archives of the Roboflow exports. The RHS archive images are the same 640×640 bytes as `datasets/rhs` |
| `datasets/lhs`, `datasets/rhs`, `datasets/top` | Extracted copies of those exports, with `data.yaml` paths rewritten. `datasets/rhs` is a derived 640×640 set |
| `/home/careyu/Downloads/mainline_rhs_2.yolov8` | Separate RHS export. Its README records no preprocessing. Images measure 3840×2160 |
| `train0`/`valid0`/`test0`, group 1, and group 3 | Older annotated image sets. `labels.cache` shows they were used as training folders. They are not copies of the current view exports |
| `incoming_annotations/new_parts` | Captured new-part images with labels |
| `incoming_annotations/dino_staging` | Unlabeled images |
| `runs/` | Generated training or detection output |
| Annotation project | None |

The 640×640 RHS images in `datasets/rhs` are derived export images. The ZIP README states that each image was auto-oriented and stretched to 640×640. They are real inspection frames after that export step. They are not the measured original capture size. No 2480-pixel RHS image was found.

## 4. Image and annotation statistics

View exports, all boxes are class `0`:

| View | Train images / boxes | Valid images / boxes | Test images / boxes | Total images / boxes |
| --- | --- | --- | --- | --- |
| LHS | 16 / 63 | 2 / 6 | 4 / 16 | 22 / 85 |
| RHS | 20 / 151 | 4 / 31 | 4 / 27 | 28 / 209 |
| TOP | 13 / 35 | 2 / 4 | 4 / 8 | 19 / 47 |

Every view image has a label file. No label file is empty. No image is unreadable. No duplicate image checksum was found inside a view export.

Group totals:

| Group | Images | Boxes | Class 0 | Class 1 |
| --- | --- | --- | --- | --- |
| 0 | 1238 | 18083 | 788 | 17295 |
| 1 | 516 | 7509 | 332 | 7177 |
| 3 | 747 | 11271 | 598 | 10673 |

Group 0 and group 1 split box counts match a complete image-to-label pairing. Group 3 has 704 images at 2048×1152 and 43 at 2048×1536.

## 5. Class mapping

| Source | Mapping |
| --- | --- |
| `datasets/lhs`, `datasets/rhs`, `datasets/top` | `0` = `present` |
| Annotation store `create_dataset()` | Always creates class `0` `present` only |
| Group 0, 1, and 3 | Two class ids, `0` and `1`. No class-name file is stored beside the labels. An older analysis report named them `Missing` and `Present`. That naming was not re-derived from a YAML file in this inspection |
| New-part manifest | `present`, `new_part_001`, `front-wheel-nut`, `front-wheel-bolt`. Every stored label line uses class id `3` |

The Stage 12 publisher keeps stored class ids and requires them to be contiguous from 0. It does not rename classes.

## 6. Annotation compatibility

View-export labels are YOLO detection rows: `class cx cy width height`, five fields, normalized to the exported image. Sample RHS row: `0 0.2140625 0.775 0.034375 0.04296875`.

Checks on `datasets/lhs`, `datasets/rhs`, and `datasets/top`:

- Every box uses class `0`.
- Every coordinate is between 0 and 1, and every width and height is positive.
- No box extends outside the normalized image.
- No duplicate box was found on the same image.
- No polygon, mask, or keypoint row was found.
- No missing image or missing label was found.

The same structural checks on groups 0, 1, and 3 found five-field normalized boxes, no missing pairs, no empty label files, and no out-of-range boxes. Those groups use class ids `0` and `1`.

The annotation store can hold the view-export boxes because it creates class `present` and stores normalized center boxes. It cannot store group class `1` or new-part class `3` without a class-list change. This phase did not change that class list.

The RHS importer copies boxes as drafts. The COCO master publishes accepted boxes only. Import alone would not make a version publishable.

## 7. Data-quality issues

- No annotation project currently holds these images.
- The view exports are small. RHS has 28 images. TOP validation has 2 images and 4 boxes.
- `datasets/rhs` images measure 640×640. The export README records a stretch to that size. A separate RHS folder has 7 images at 3840×2160 and only a train split. No 2480×2480 or other 2480-pixel RHS image was found.
- Filenames are consecutive capture times, for example RHS `WIN_20251215_13_18_26` and `WIN_20251215_13_18_27`. A random split can place near-duplicate frames in different splits. The current exports already have fixed splits.
- The view exports label only `present`. They do not label a missing class.
- Group datasets have no view name and no class-name file.
- The new-part labels use class id `3`, which does not match the manifest order if ids are read as 0-based positions.
- `datasets/incoming` is missing, so the trainer script cannot find its default ZIP path. The archives are in Downloads.

No annotation was corrected.

## 8. Stage 12 onboarding compatibility

The COCO master reads an annotation project database. It does not read `datasets/rhs` directly.

A safe path that leaves the export untouched is:

1. Create a new isolated project. Do not reuse a production project, because none exists.
2. Copy images and boxes into that project's annotation database through the existing store. For RHS, the existing importer already copies `datasets/rhs` and checks that the source tree hash is unchanged.
3. Keep imported boxes as drafts until they are reviewed and accepted.
4. Run `validate_master()` with the existing train/valid/test assignments. Validation writes nothing.
5. Publish only after validation succeeds. Publishing creates a new folder under `tools/tool_001/coco_masters/<version_id>/`.
6. Prepare YOLO and D-FINE from that same version id and manifest checksum.

This path can leave `datasets/rhs` and the ZIP archive unchanged. Registration and publishing were not performed.

LHS and TOP use the same label format, but the bulk importer accepts only the RHS source and only class `present`.

Groups 0, 1, and 3 are not compatible with the current annotation store, because that store creates only class `present`.

## 9. Recommended production dataset

The recommended pilot source is `datasets/rhs`, the Roboflow export `mainline_rhs_2` version 2.

Reasons:

- It is the RHS dataset the application already names.
- The existing importer preview reports it ready.
- Class `0` `present` matches the annotation store.
- Train, valid, and test splits are present.
- Label checks found no invalid, missing, duplicate, or out-of-range boxes.
- The ZIP archive and the extracted image and label bytes match.

It is suitable only as a pilot of the derived 640×640 export. It is not yet an onboarded annotation project. The files in `datasets/rhs` are not 2480 pixels, and they are not the 3840×2160 export.

LHS and TOP are the matching exports for the other views. They can be compared later, after a separate import decision. They should not be mixed into the RHS class map.

Groups 0, 1, and 3 are larger real annotated sets, but they are a different class scheme and are not the configured view datasets. They are not the recommended pilot source.

If the required production dataset is a 2480-pixel source, that location was not found. Provide that path before any import. The 3840×2160 folder is a different export and was not selected.

## 10. Required user decisions

1. Confirm that `datasets/rhs` is the dataset to onboard for the pilot, or provide the actual production dataset location.
2. Confirm whether the measured 640×640 stretched export in `datasets/rhs` is acceptable. A 2480-pixel RHS source was not found. The separate 3840×2160 folder is incomplete and was not selected.
3. Confirm whether LHS and TOP should be onboarded in this pilot or left for a later view.
4. Confirm that groups `train0`/`train1`/`train3` are out of scope for this pilot.
5. Confirm that the next phase may create one isolated project and copy the approved source into it, without changing the source files.

## 11. Safe onboarding implementation sequence

This sequence starts only after approval. It was not executed.

1. Record the source tree SHA-256 of the approved dataset.
2. Create one isolated project.
3. Import or register the approved images and boxes into that project only.
4. Recheck the source tree SHA-256 and confirm the source files are unchanged.
5. Review draft boxes and accept only the boxes that should become ground truth.
6. Validate with the preserved splits.
7. Publish one immutable COCO master version.
8. Verify the manifest checksum.
9. Prepare YOLO and D-FINE references and confirm they share the version id, checksum, class mapping, and split assignments.
10. Record any class-mapping or annotation problems. Do not train.

## 12. Git safety confirmation

This phase did not run `git clean`, `git reset`, `git checkout`, `git stash`, or a restore. It did not stage or commit. It did not restore the missing `data/` and `segment/` files. It did not modify `datasets/lhs`, `datasets/rhs`, `datasets/top`, the Downloads archives, or any annotation database.

The only file created is this report.

`annotation/` and `training/` remain untracked, so Git still has no committed before-image of those modules.

## Status

| Item | Status |
| --- | --- |
| Dataset discovery | READY |
| Annotation project already holding production data | NOT VERIFIED |
| RHS export readable and structurally valid | READY |
| RHS importer preview | READY |
| RHS `datasets/rhs` image size measured | READY |
| RHS 2480-pixel source | NOT VERIFIED |
| Original full-resolution production source | NOT VERIFIED |
| Stage 12 onboarding path identified | PARTIALLY READY |
| Registration and publishing | NOT IMPLEMENTED |
| Production dataset compatibility | NOT VERIFIED |
| Training, inference, ONNX, model activation | BLOCKED |

## 13. RHS resolution verification

This check was read-only. No image was resized, copied, registered, or published.

### Files in `datasets/rhs`

28 image files and 28 label files.

| Property | Measured value |
| --- | --- |
| Width | 640 on every image |
| Height | 640 on every image |
| Channels | 3 |
| Mode | RGB |
| Format | JPEG |
| 2480×2480 | Not present |
| Any side equal to 2480 | Not present |

The JPEG start-of-frame header of every file also records 640×640 and 3 components. One sample file has no EXIF block.

Train has 20 images, valid has 4, and test has 4.

### Labels against the measured image size

All 209 boxes are normalized YOLO rows. Scaled by the measured 640×640 size, every box stays inside the image. The smallest box side is 3.5 pixels. The largest box edge is 622.25 pixels. No box is empty or outside the frame.

These normalized labels align with the 640×640 files that sit beside them. They were not checked against a 2480-pixel image, because no such RHS image was found.

### 640×640 copies

`datasets/rhs` and `/home/careyu/Downloads/mainline_rhs_2.v2i.yolov8.zip` contain the same 28 images. Each image SHA-256 matches. The 28 label files also match. The only extracted file that differs is `data.yaml`, whose `path` was rewritten after extraction.

Those 640×640 files are the derived export. They are not a second copy made from a 2480-pixel source in this repository.

### Separate higher-resolution RHS folder

`/home/careyu/Downloads/mainline_rhs_2.yolov8` contains 7 JPEG images, all 3840×2160, RGB, 3 channels, plus 7 label files and 55 boxes. Its README says: "No pre-processing or augmentation was applied." The boxes align with 3840×2160.

Four capture names also appear in `datasets/rhs`. The normalized label text is close but not identical. Example for `WIN_20251215_13_18_34_Pro`:

- 640 export: `0 0.2125 0.77890625 0.03984375 0.06015625`
- 3840 export: `0 0.21237760416666665 0.7787499999999999 0.039486979166666665 0.060236111111111115`

The two folders are separate exports. The 3840×2160 files are not 2480 pixels.

### Preprocessing evidence

The 640×640 ZIP README records:

- Auto-orientation of pixel data, with EXIF orientation stripped
- Resize to 640×640 (Stretch)
- No augmentation

The 3840×2160 README records no preprocessing and no augmentation.

A search of the repository and Downloads opened the available images and found no file whose width or height is 2480. The reported 2480-pixel RHS source was not located.

### Registration implication

Registering `datasets/rhs` would register the derived 640×640 export. It would not register a 2480-pixel source or the 3840×2160 export. Registration remains stopped until the source resolution is approved.

