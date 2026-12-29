# Stage 13 — RHS pilot annotation quality and COCO readiness audit

This audit is read-only. It inspects the registered pilot project before any COCO master is published. No annotation was accepted, edited, rejected, or deleted. No image or source label was changed. No COCO version was written. No training, inference, or model activation was started. The project was not opened, and Flask was not started.

The earlier registration remains in `docs/STAGE_13_RHS_PILOT_REGISTRATION.md`. This project is the 640×640 stretched Roboflow export. It is not the unlabeled 3840×2160 capture set, and it is not an approved production-resolution master.

## Project

| Field | Value |
| --- | --- |
| Project ID | `75d4dc10-41d7-4a22-bf9a-fb781471ba30` |
| Project name | `RHS - 640px Roboflow Pilot` |
| Project folder | `/home/careyu/Desktop/yolov5-Mainline/projects/RHS - 640px Roboflow Pilot` |
| Dataset ID | `364d16a2-4c44-4c45-acfc-42d2cf64fab9` |
| Dataset name | `RHS_Roboflow_Import` |
| View | RHS |
| Last opened | null |
| Source | `/home/careyu/Desktop/yolov5-Mainline/datasets/rhs` |

`project.aieproj` and `projects/project_list.json` both record this project ID and name. The dataset row records the same project ID. `lastOpened` is still null.

## 1. Integrity results

| Check | Result |
| --- | --- |
| Project ID | Matches `75d4dc10-41d7-4a22-bf9a-fb781471ba30` |
| Dataset ID | Matches `364d16a2-4c44-4c45-acfc-42d2cf64fab9` |
| Images | 28 |
| Annotations | 209 |
| Image size | 28 of 28 are 640×640 and readable |
| Train / valid / test images | 20 / 4 / 4 |
| Train / valid / test boxes | 151 / 31 / 27 |
| Class mapping | Only `0` = `present` |
| Missing image files | 0 |
| Images without boxes | 0 |
| Orphan annotations | 0 |
| Duplicate image IDs | 0 |
| Duplicate annotation IDs | 0 |

Every project image SHA-256 matches the checksum stored on the image row, and matches the source file of the same name in `datasets/rhs`. Every image kept the source split. Every stored box matches the source YOLO label for that filename, compared at six decimal places. Source label count is 28.

Annotation rows do not store a per-box checksum. Annotation integrity was checked by matching each stored box to the source label file.

| Checksum | Value |
| --- | --- |
| `datasets/rhs` tree SHA-256 | `9ee20d17afc4573ea2b34240ccc36a1c0e57e1ce8c46b592b7db96389d9fd699` |
| Source label-tree SHA-256 | `d2f583604e22d6abf59e28ae84b107b0120acf3883e9672fc0092129a4a4ac47` |
| ZIP SHA-256 | `256cc25c6ec4a6a98a62e6aff03218de3342bbbcd225ff661399100d969c76c3` |
| `dataset_imports.manifest_sha256` | `9ee20d17afc4573ea2b34240ccc36a1c0e57e1ce8c46b592b7db96389d9fd699` |
| Project `annotations.db` SHA-256 | `0487884153ab0af4f5a9d9baade8969fbc90c6e44a084e65ccbb57c1618ce417` |

The source tree SHA-256, ZIP SHA-256, and project database hash were unchanged after this audit. No `coco_masters` folder exists. `training_dataset_management.db` does not exist yet.

The project label folder `tools/tool_001/labels` exists and is empty. That is expected while every box is still a draft. Label files are written only for accepted boxes.

## 2. Annotation quality

All 209 boxes passed `validate_box()`:

- Normalized center, width, and height are between 0 and 1.
- Width and height are positive.
- The box edges stay inside the image.

Invalid boxes: 0. Boxes outside the image: 0. Non-positive width or height: 0. Exact duplicate boxes: 0.

| Measure | Minimum | Maximum | Mean |
| --- | --- | --- | --- |
| Pixel width | 3.5 | 37.5 | 20.47 |
| Pixel height | 6.5 | 156.5 | 46.84 |
| Normalized area | 0.000056 | 0.009297 | 0.002493 |

No box covers more than 1% of the image.

Boxes per image: 5 on 1 image, 6 on 3 images, 7 on 9 images, 8 on 12 images, 9 on 3 images.

### Smallest and largest boxes

| Role | Annotation ID | Image | Split | Pixel size | Normalized XYWH |
| --- | --- | --- | --- | --- | --- |
| Smallest area, width, and height | `69f4e5c8-af31-438a-833e-3a35a638d371` | `WIN_20251215_13_19_37_Pro_jpg.rf.da0f903dc5ea8f7531bcc41df0d7d971.jpg` | train | 3.5×6.5 | `0.1, 0.24765625, 0.00546875, 0.01015625` |
| Largest area | `1b120258-a91e-4e07-aa8a-5e69fb4596cf` | `WIN_20251215_13_19_39_Pro_jpg.rf.0ed65c240cc966be255b81e92e1eda4f.jpg` | train | 32.0×119.0 | `0.42421875, 0.86015625, 0.05, 0.1859375` |
| Largest width | `5c5c3130-01fb-4c6a-8120-e9ca55ca32a5` | `WIN_20251215_13_18_42_Pro-3-_jpg.rf.f5fe98fcda25d29b1448e513b01bde8f.jpg` | train | 37.5×56.5 | `0.07578125, 0.3890625, 0.05859375, 0.08828125` |
| Largest height | `7c9edc13-4ebb-455b-8b2a-081eb8f187de` | `WIN_20251215_13_18_27_Pro_jpg.rf.2a6951502a93823187ea24e424cf11e8.jpg` | valid | 18.5×156.5 | `0.44296875, 0.85, 0.02890625, 0.24453125` |

The largest boxes are tall part boxes, not full-image boxes. They are not treated as invalid.

### Small boxes

The audit flagged a box when either pixel side is under 8 px, or normalized area is under 0.001. That rule flagged 24 boxes. None of these were changed.

| Split | Image | Width px | Height px | Area | Annotation ID |
| --- | --- | --- | --- | --- | --- |
| train | `WIN_20251215_13_18_28_Pro_jpg.rf.c1ade854197cd2283bbee78401f26049.jpg` | 14.0 | 26.0 | 0.000889 | `3c3b00ad-f6c1-49fa-ad2e-f8be79461038` |
| train | `WIN_20251215_13_18_29_Pro_jpg.rf.5edf3f43c700b21e1b1035d68832b1e3.jpg` | 15.0 | 24.5 | 0.000897 | `1f8f8547-b022-48f8-9b25-5e51ed4a3f84` |
| train | `WIN_20251215_13_18_31_Pro_jpg.rf.05c6c979e241e8e890c71e121c39defb.jpg` | 11.5 | 35.5 | 0.000997 | `57d9cafc-0bf4-4910-947a-9d5931e7af9f` |
| train | `WIN_20251215_13_18_31_Pro_jpg.rf.05c6c979e241e8e890c71e121c39defb.jpg` | 9.0 | 26.5 | 0.000582 | `a8dbb940-6a26-4697-9988-e76de9dcd006` |
| train | `WIN_20251215_13_18_32_Pro_jpg.rf.78b09d86f06697ff1f9ec2b3f87a8a05.jpg` | 11.0 | 24.0 | 0.000645 | `4fb5d7c9-548a-44c8-8a8a-5d07c7034142` |
| train | `WIN_20251215_13_18_34_Pro-3-_jpg.rf.44930df1814ed33d0bca94e724f02875.jpg` | 11.0 | 27.5 | 0.000739 | `55e9e7d9-765a-440e-9498-f5f861ab2bed` |
| train | `WIN_20251215_13_18_34_Pro_jpg.rf.30e6c82499315e2145dce7fc0b2496d3.jpg` | 12.0 | 26.5 | 0.000776 | `b252e404-7660-45a3-978c-098fbab2530d` |
| train | `WIN_20251215_13_18_35_Pro_jpg.rf.5c803fedfdc5510b3cd9478fcd74c186.jpg` | 11.0 | 25.5 | 0.000685 | `66d5bc8b-d410-4025-9b65-182c15739375` |
| train | `WIN_20251215_13_18_35_Pro_jpg.rf.5c803fedfdc5510b3cd9478fcd74c186.jpg` | 14.5 | 27.5 | 0.000974 | `fd49d0e1-7bb0-43fa-a7e0-f51f8b0aa2d0` |
| train | `WIN_20251215_13_18_42_Pro_jpg.rf.5e3344a2bbbd6f8b546f6301ed7fbdef.jpg` | 11.5 | 22.5 | 0.000632 | `309557e9-1385-4683-9516-798cb675e142` |
| train | `WIN_20251215_13_18_42_Pro_jpg.rf.5e3344a2bbbd6f8b546f6301ed7fbdef.jpg` | 10.5 | 26.5 | 0.000679 | `c9bff6a4-0444-423b-baf7-b5c59deb3c0a` |
| train | `WIN_20251215_13_19_36_Pro_jpg.rf.356f245766ab8e2dc47f1442ab047b76.jpg` | 8.5 | 36.0 | 0.000747 | `0b915682-367f-46d0-82ff-8c83f4b4b2c2` |
| train | `WIN_20251215_13_19_37_Pro_jpg.rf.da0f903dc5ea8f7531bcc41df0d7d971.jpg` | 3.5 | 6.5 | 0.000056 | `69f4e5c8-af31-438a-833e-3a35a638d371` |
| train | `WIN_20251215_13_19_39_Pro-3-_jpg.rf.0a913f166f0f5129117e0ea1a3a13165.jpg` | 14.5 | 26.0 | 0.000920 | `fadcb874-1ed4-4a13-b105-01d1d8f8126c` |
| train | `WIN_20251215_13_19_39_Pro_jpg.rf.0ed65c240cc966be255b81e92e1eda4f.jpg` | 11.0 | 34.5 | 0.000927 | `f4270cbb-3ba4-4f06-8369-c40a0ed9080d` |
| train | `WIN_20251215_13_19_39_Pro_jpg.rf.0ed65c240cc966be255b81e92e1eda4f.jpg` | 10.0 | 31.5 | 0.000769 | `3ab94c32-9622-4595-8ee9-fd728d90b100` |
| train | `WIN_20251215_13_19_39_Pro_jpg.rf.0ed65c240cc966be255b81e92e1eda4f.jpg` | 11.5 | 24.0 | 0.000674 | `0fc5e651-81e0-4645-9f17-b5e935e8c670` |
| train | `rhs1_jpg.rf.69a843de810d2e5fafc99d9077fa65e8.jpg` | 10.5 | 34.0 | 0.000872 | `0a3db2c2-6e84-4a62-b835-1991ad082c9d` |
| train | `rhs1_jpg.rf.69a843de810d2e5fafc99d9077fa65e8.jpg` | 13.5 | 24.5 | 0.000807 | `2cf0e088-dafd-4f7e-a6a3-65cfec0b00a7` |
| valid | `WIN_20251215_13_18_27_Pro_jpg.rf.2a6951502a93823187ea24e424cf11e8.jpg` | 10.0 | 37.0 | 0.000903 | `15c090fb-587e-4a84-8cc6-aa58e3bf7f01` |
| valid | `WIN_20251215_13_18_27_Pro_jpg.rf.2a6951502a93823187ea24e424cf11e8.jpg` | 10.5 | 21.5 | 0.000551 | `074d5bee-2c14-49e2-a8ab-08df3cc2bc55` |
| valid | `WIN_20251215_13_18_30_Pro_jpg.rf.9d59807bb75e887f2d9583a66c31b29d.jpg` | 14.0 | 21.0 | 0.000718 | `e61f46db-cf9e-4e15-b5c9-a93137233b2e` |
| valid | `WIN_20251215_13_18_35_Pro-3-_jpg.rf.3ca1bdd9da9bc2753c9fbbe4d6eed3f4.jpg` | 10.0 | 35.0 | 0.000854 | `e17c791b-ab3d-4e59-bee9-70102d733494` |
| test | `WIN_20251215_13_19_40_Pro_jpg.rf.75bec2566867c5abc096ab638f1613e0.jpg` | 16.5 | 23.5 | 0.000947 | `33900ec1-dad7-473e-99ae-1ea930eb6d27` |

A close crop of the smallest box places it on a small bright metal feature beside a red bracket. It is a review item because of its size. It is not an invalid coordinate.

### Overlaps

Six pairs have a positive intersection. Every pair has IoU below 0.5. All six pairs are in the train split.

| Image | IoU | Box sizes px |
| --- | --- | --- |
| `WIN_20251215_13_19_37_Pro-2-_jpg.rf.f1577644dd293ee74b6dcf515984c13a.jpg` | 0.0022 | 26.5×53.0 and 29.0×108.0 |
| `WIN_20251215_13_19_37_Pro_jpg.rf.da0f903dc5ea8f7531bcc41df0d7d971.jpg` | 0.0027 | 17.0×61.5 and 26.5×117.0 |
| `WIN_20251215_13_19_37_Pro_jpg.rf.da0f903dc5ea8f7531bcc41df0d7d971.jpg` | 0.0076 | 18.0×63.5 and 3.5×6.5 |
| `WIN_20251215_13_19_38_Pro-3-_jpg.rf.154a3fdfc6796cf44cf1b3605f9b01f1.jpg` | 0.0034 | 21.5×43.5 and 22.0×113.0 |
| `WIN_20251215_13_19_39_Pro-3-_jpg.rf.0a913f166f0f5129117e0ea1a3a13165.jpg` | 0.0003 | 18.5×35.0 and 30.0×92.5 |
| `WIN_20251215_13_19_39_Pro_jpg.rf.0ed65c240cc966be255b81e92e1eda4f.jpg` | 0.0155 | 23.0×52.5 and 32.0×119.0 |

These overlaps are slight edge contacts, not duplicate labels. They should be reviewed. They were not corrected.

Every annotation `image_id` points at an image in this dataset. Every image belongs to dataset `364d16a2-4c44-4c45-acfc-42d2cf64fab9`.

### Potentially problematic annotations

These are review items. None were edited.

1. The 3.5×6.5 px box `69f4e5c8-af31-438a-833e-3a35a638d371` on `WIN_20251215_13_19_37_Pro_jpg.rf.da0f903dc5ea8f7531bcc41df0d7d971.jpg`.
2. The other 23 boxes with area under 0.001.
3. The six partial-overlap pairs listed above.
4. All 209 boxes, because they remain drafts and have not been accepted.

## 3. Draft-state explanation

All 209 boxes have status `draft` and source `manual`. There are 209 revision rows, all with action `created`.

This is expected import behavior. `annotation/roboflow_import.py` creates each imported box through `create_annotation()`. That function always inserts `status = 'draft'` and `source = 'manual'`. The importer then checks that the created row is still a draft manual box. The import screen says: "Copy RHS Roboflow images into this project as draft boxes. The original files stay unchanged."

Accepting or editing a box writes the project `annotations.db` and, on accept or edit, the project label folder. `_set_status()` and `update_annotation()` use the open project folder. They do not write `datasets/rhs`. An edit returns the box to draft. Accepting a draft would make it eligible for a later COCO publish. That acceptance was not performed.

## 4. Annotation UI display

The live annotation screen was not opened. The project `lastOpened` value is still null, Flask was not running, and opening the project would write `lastOpened`. Display correctness was checked from the UI implementation and from the stored records.

The annotation screen can display these imported boxes after the project is opened:

1. `GET /annotation/datasets/<dataset_id>/images` returns each image with `draft_count`, `accepted_count`, and `rejected_count`. The image list shows those counts.
2. `GET /annotation/images/<image_id>/file` serves the project image file. All 28 copied images open as 640×640.
3. `GET /annotation/images/<image_id>/annotations` calls `list_annotations()`, which returns every box for that image. It does not hide drafts.
4. `annOpenImage()` stores those rows in `annBoxes`.
5. `annRender()` draws every box with the same center-to-corner conversion used by the stored YOLO values:

```text
left = (bbox_cx - bbox_width / 2) * image width
top = (bbox_cy - bbox_height / 2) * image height
width = bbox_width * image width
height = bbox_height * image height
```

Draft boxes are drawn in amber. Accepted boxes are green. Rejected boxes are red. The box list shows class, status, and center coordinates.

All 209 stored boxes convert to positive pixel rectangles inside the 640×640 image using that UI formula. No display conversion error was found.

Annotation routes refuse the request until a project is open in the session: "Open a project before annotating." That is a session prerequisite. It is not a defect in the stored boxes.

## 5. COCO conversion compatibility

The stored records are compatible with this application's COCO conversion. Publication is still blocked because no box is accepted.

| Check | Result |
| --- | --- |
| Image IDs | 28 unique UUIDs. A publish would assign new integer COCO image IDs, starting at 1 inside each split document, and keep the UUID as `source_image_id`. |
| Image dimensions | Every image row stores width 640 and height 640. |
| Annotation IDs | 209 unique UUIDs. A publish would assign new integer COCO annotation IDs and keep the UUID as `source_annotation_id`. |
| Category IDs and names | Class `0` `present`. Every annotation uses class ID 0 and name `present`. Class IDs are contiguous from 0. |
| YOLO to COCO conversion | `_coco_annotation()` converted all 209 boxes with 0 errors. Converting the COCO pixel box back to normalized center form stayed within 0.0001 of the stored values. |
| Split preservation | Stored splits are train, valid, and test. Preserve mode maps `valid` to `val`. There is no `capture` image. |

Sample conversions, using the first stored box of one image in each split:

| Split | YOLO class cx cy w h | COCO bbox `[left, top, width, height]` |
| --- | --- | --- |
| train | `0 0.2140625 0.775 0.034375 0.04296875` | `[126.0, 482.25, 22.0, 27.5]` |
| valid | `0 0.21171875 0.775 0.03359375 0.08671875` | `[124.75, 468.25, 21.5, 55.5]` |
| test | `0 0.2078125 0.76875 0.0375 0.03984375` | `[121.0, 479.25, 24.0, 25.5]` |

The conversion is:

```text
left = (cx - width / 2) * image_width
top = (cy - height / 2) * image_height
pixel_width = width * image_width
pixel_height = height * image_height
```

`validate_master()` was run earlier in this audit with split mode `preserve`. It writes nothing.

| Field | Result |
| --- | --- |
| Eligible | false |
| Error | `insufficient`: The dataset has no accepted boxes to publish. |
| Image count | 0 |
| Annotation count | 0 |
| Split counts | train 0, val 0, test 0 |
| Excluded | 209 `draft` and 28 `no_accepted_box` |

The publisher includes only accepted boxes. Drafts are excluded. After that validation, the project database hash was unchanged.

Conversion characteristics of this application's master, not defects in the imported boxes:

- Categories keep stored class ID `0`. Class IDs are not renumbered. Some external COCO tools expect category IDs to start at 1.
- COCO `info.version_name` is written as `unpublished`. The real version name is stored on `master_manifest.json`.
- Annotation rows have no polygon or mask. A published box would be a bounding box only.
- The images are the 640×640 stretched export. A published pilot master would not be the 3840×2160 capture set.

No COCO file was generated.

## 6. Publish immutability

A later successful publish would not modify `datasets/rhs` or the existing annotation records.

`publish_master()` first runs the same read used by `validate_master()`. If validation fails, it raises and writes nothing. The current dataset fails that check, so a publish attempt now would leave the project and the source dataset unchanged.

If boxes were later accepted and publication succeeded, the writer would:

- Copy each eligible project image into `tools/tool_001/coco_masters/<version_id>/images/<split>/`.
- Write new COCO JSON, YOLO labels, and trainer reference files in that new folder.
- Insert one `coco_master_versions` row in `tools/tool_001/training_dataset_management.db`.

`annotation/coco_master.py` contains no `UPDATE`, `INSERT`, or `DELETE` against the `annotations` table. The only insert is into `coco_master_versions`. Image copies use `shutil.copy2` from the project image path. The source tree `datasets/rhs` is not a publish input path.

Accepting boxes is a separate action. Acceptance would change project annotation status. It would still not write `datasets/rhs`. This audit did not accept any box and did not publish.

## 7. Visual verification

Representative project images were read directly. Temporary overlays were drawn outside the project, under `/tmp/rhs-pilot-audit`, so the boxes could be seen. Project images and the annotation database were not modified.

| Split | Image | Boxes | Finding |
| --- | --- | --- | --- |
| train | `WIN_20251215_13_18_26_Pro_jpg.rf.29d713e48e6ee795fa1c6ad91fd34547.jpg` | 8 | Boxes sit on scooter fasteners, brackets, and the hanging cable. |
| valid | `WIN_20251215_13_18_27_Pro_jpg.rf.2a6951502a93823187ea24e424cf11e8.jpg` | 9 | Boxes sit on the same kind of parts. One tall box follows the hanging cable. Two boxes on this image are in the small-box list. |
| test | `WIN_20251215_13_18_35_Pro-2-_jpg.rf.f94f6a319fb535138f7db850b4a951fa.jpg` | 7 | Boxes sit on fasteners, brackets, and the hanging cable. |
| train | `WIN_20251215_13_19_37_Pro_jpg.rf.da0f903dc5ea8f7531bcc41df0d7d971.jpg` | 8 | Includes the smallest box. The close crop places that box on a small metal feature. |
| train | `WIN_20251215_13_19_39_Pro_jpg.rf.0ed65c240cc966be255b81e92e1eda4f.jpg` | 9 | Includes the highest measured overlap. The boxes remain on distinct parts. |

The sample is five images, not all 28. The visible boxes on those images follow parts on the scooter. The 640×640 stretch is visible: the frame is square, and the scene is compressed relative to the original 3840×2160 captures.

## Blocking issues

1. All 209 boxes are drafts. The publisher excludes drafts. `validate_master()` reports that the dataset has no accepted boxes to publish. This blocks COCO publication now.
2. The project has not been opened, so the annotation UI cannot review these drafts until an editor opens the project. Opening was not done in this audit.

These findings need review before acceptance. They do not by themselves make the stored geometry invalid:

- 24 small boxes, including one 3.5×6.5 px box.
- 6 partial overlaps, all with IoU below 0.5.
- The dataset is the 640×640 stretched pilot, not the original-resolution captures.

Unresolved after this audit:

- The drafts have not been reviewed or accepted in the live annotation UI.
- The 24 small boxes and 6 overlap pairs have not been accepted or rejected by an editor.
- This pilot remains a 640×640 stretched export. The original 3840×2160 captures are still unlabeled.

## Final decision

**NOT READY FOR COCO PUBLICATION**

Exact reasons:

1. All 209 imported boxes are still `draft`. The COCO master publisher writes only accepted boxes.
2. `validate_master()` with preserve splits is not eligible. The error is "The dataset has no accepted boxes to publish."
3. A publish attempt now would exclude all 209 drafts and all 28 images, and would write no version.

Integrity, geometry, UI display conversion, and COCO box conversion all passed. Those results do not make the dataset publishable while every box remains a draft.

Publication should wait until the drafts are reviewed in the annotation UI and accepted boxes exist. This audit did not accept those boxes and did not publish a version.

Even after a later acceptance, a published version from this project would be a 640×640 pilot master. It would not replace the unlabeled 3840×2160 captures as the production-resolution dataset.

## Status

`AUDIT_STATUS: COMPLETED`

`COCO_PUBLISHING_STATUS: STOPPED`

`TRAINING_STATUS: NOT STARTED`

`COCO_READINESS: NOT READY FOR COCO PUBLICATION`
