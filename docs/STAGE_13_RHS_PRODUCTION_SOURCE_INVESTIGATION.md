# Stage 13 — RHS production source investigation

Read-only investigation. No project was created. No image, label, or manifest was changed.

The 640×640 export is not treated as the approved production master.

## 1. Search scope

Inspected:

- `/home/careyu/Desktop/yolov5-Mainline`
- `/home/careyu/Desktop/yolo-tank`
- `/home/careyu/Downloads`
- `/home/careyu/Documents`
- `/home/careyu/Pictures`
- `/home/careyu/Videos`
- `/home/careyu/vision_inspection_`
- ZIP archives under Downloads and `/home/careyu/vision_inspection_.zip`

11,397 images under Desktop and Downloads were opened. Additional images under Documents, Pictures, `vision_inspection_`, and `yolo-tank` were opened. No opened image had a width or height of 2480.

## 2. 2480-pixel result

No image with a 2480-pixel dimension was found. That includes 2480×2480, 2480×1860, and any other size containing 2480.

The RHS capture files that were found are 3840×2160.

## 3. Candidate datasets

| Candidate | Path | Images | Labels | Dimensions | Format | Annotation | Classes | Splits | Pairs |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Original RHS captures | `/home/careyu/vision_inspection_/rhs_imges` | 28 | 0 | 3840×2160, all 28 | JPEG, RGB, 3 channels | none | none | none | Images have no labels |
| Capture archive | `/home/careyu/vision_inspection_.zip` | 28 RHS images | 0 | same files | JPEG | none | none | none | ZIP bytes match the extracted folder |
| 640×640 RHS export | `/home/careyu/Desktop/yolov5-Mainline/datasets/rhs` | 28 | 28 | 640×640, all 28 | JPEG, RGB, 3 channels | YOLO detection | `0` `present` | train 20, valid 4, test 4 | Complete |
| 640×640 RHS archive | `/home/careyu/Downloads/mainline_rhs_2.v2i.yolov8.zip` | 28 | 28 | 640×640 | JPEG | YOLO detection | `present` | train/valid/test | Image and label bytes match `datasets/rhs` |
| Higher-resolution RHS export | `/home/careyu/Downloads/mainline_rhs_2.yolov8` | 7 | 7 | 3840×2160, all 7 | JPEG, RGB, 3 channels | YOLO detection | `0` `present` | train only | Complete for these 7 |
| LHS captures | `/home/careyu/vision_inspection_/lhs_images` | 22 | 0 | 3840×2160 | JPEG | none | none | none | Unlabeled |
| TOP captures | `/home/careyu/vision_inspection_/top_side_images` | 19 | 0 | 3840×2160 | JPEG | none | none | none | Unlabeled |
| Older mainline PNG set | `/home/careyu/Documents/Data-Main-Line/All` | 306 | 0 | sample `563 (19th copy).png` is 3840×2160 PNG | PNG | none in this folder | none | none | Unlabeled. Filenames are `n*.png` and `563*.png`, not the RHS `WIN_20251215_13_18` captures |

`datasets/rhs/data.yaml` records class `0` `present`. The 3840×2160 export `data.yaml` records the same class.

Sibling capture folders are listed only to show the RHS folder is part of a three-view capture set. They are not RHS sources.

## 4. Original captures

`/home/careyu/vision_inspection_/rhs_imges` contains 28 JPEG files. Every file measures 3840×2160, RGB, 3 channels. There is no label file in that folder.

The folder SHA-256, using relative path plus file bytes, is:

`60f852daaea41ee5df7ce3d564364353fd97c956590deb9959e975eb83272da4`

`/home/careyu/vision_inspection_.zip` contains the same 28 RHS filenames. All 28 ZIP members match the extracted files by SHA-256.

These files keep the camera-style names, such as `WIN_20251215_13_18_26_Pro.jpg` and `WIN_20251215_13_18_34_Pro (2).jpg`. They are the original-resolution captures found in this search. They are not annotated.

## 5. The seven higher-resolution annotated images

Path: `/home/careyu/Downloads/mainline_rhs_2.yolov8`

- 7 images and 7 labels. Every label stem matches an image stem.
- All 7 images are 3840×2160 JPEG, RGB, 3 channels.
- 55 boxes. Every row has 5 fields, class `0`, normalized coordinates, positive width and height, and a box inside 3840×2160.
- No invalid box was found.
- Only a train split is present. `data.yaml` still names valid and test paths, and those folders are absent.
- README: exported May 22, 2026 at 8:40 AM GMT. "No pre-processing or augmentation was applied."
- Folder SHA-256: `7078e9b1d76dc75ddac506cb03cc6be2b04f9079308c5722e6e5a0fa3fd4de0a`

Each of the 7 image SHA-256 values matches one original capture:

| Export image | Matching capture |
| --- | --- |
| `WIN_20251215_13_18_34_Pro_jpg.rf.wHZ8VvhqCyfORNkQaDqN.jpg` | `WIN_20251215_13_18_34_Pro.jpg` |
| `WIN_20251215_13_18_34_Pro (2)_jpg.rf.lwakY7GElEwdcppgphis.jpg` | `WIN_20251215_13_18_34_Pro (2).jpg` |
| `WIN_20251215_13_18_34_Pro (3)_jpg.rf.iYgnj4NdmJRB2tx7npLq.jpg` | `WIN_20251215_13_18_34_Pro (3).jpg` |
| `WIN_20251215_13_19_36_Pro_jpg.rf.piKSrszU2wp6zLgqJMFZ.jpg` | `WIN_20251215_13_19_36_Pro.jpg` |
| `WIN_20251215_13_19_37_Pro_jpg.rf.oQXpq9TMnIFTatT4yEVL.jpg` | `WIN_20251215_13_19_37_Pro.jpg` |
| `WIN_20251215_13_19_39_Pro_jpg.rf.QmA1sFe1GjmekMzWLEuE.jpg` | `WIN_20251215_13_19_39_Pro.jpg` |
| `WIN_20251215_13_19_39_Pro (2)_jpg.rf.ncT8UIc2KNLjj8vbCN1w.jpg` | `WIN_20251215_13_19_39_Pro (2).jpg` |

The seven images are a subset of the 28 captures. The other 21 captures are absent from this export. Label text was not used as proof of image identity. Identity is the matching SHA-256.

## 6. The 640×640 export

Path: `/home/careyu/Desktop/yolov5-Mainline/datasets/rhs`

- 28 images, 28 labels, 209 boxes.
- All images are 640×640 JPEG, RGB, 3 channels.
- Folder SHA-256: `9ee20d17afc4573ea2b34240ccc36a1c0e57e1ce8c46b592b7db96389d9fd699`
- The ZIP README records auto-orientation and `Resize to 640x640 (Stretch)`.

All 28 capture names map to one 640×640 export name. Roboflow changed ` (2)` to `-2-` and ` (3)` to `-3-`.

Scene check, without using labels: each 3840×2160 capture was stretched in memory to 640×640 and compared with the export image of the same capture name. Mean absolute pixel difference was between 4.919 and 5.238. A control comparison of the stretched `WIN_20251215_13_18_26_Pro.jpg` against the unrelated `rhs1` export image was 63.348. The 640×640 files are derived from the 28 captures. They are not the original captures.

## 7. Completeness

| Question | Result |
| --- | --- |
| Are the 28 original captures present? | Yes, at 3840×2160, with no labels |
| Are the 28 captures annotated at original resolution? | No complete original-resolution label set was found |
| Are the 7 higher-resolution annotated images complete? | No. They are 7 of 28 |
| Is the 640×640 export complete as an annotated set? | Yes, 28 image-label pairs. It is a stretched export |
| Was a 2480-pixel source found? | No |

## 8. Comparison and recommendation

| Source | Resolution | Annotated | Complete for the 28 RHS captures | Role |
| --- | --- | --- | --- | --- |
| `vision_inspection_/rhs_imges` | 3840×2160 | No | Images yes, labels no | Original captures |
| `Downloads/mainline_rhs_2.yolov8` | 3840×2160 | Yes | No, 7 images | Higher-resolution annotated subset |
| `datasets/rhs` | 640×640 | Yes | Yes, as a derived export | Temporary pilot only, if later approved |
| 2480-pixel dataset | not found | — | — | Missing |

**Recommendation: no suitable dataset found for an approved production master.**

The original-resolution images are present and unannotated. The only original-resolution annotations cover 7 of those 28 images. The complete annotated set is the stretched 640×640 export, and that export is not the production master.

The missing source is the annotation set for the 28 captures in `/home/careyu/vision_inspection_/rhs_imges`, or another approved original-resolution annotated folder.

## 9. Outstanding questions

1. Where are the labels for the 28 original 3840×2160 RHS captures?
2. Should the 7-image 3840×2160 export be kept only as a partial reference?
3. If original-resolution labels cannot be provided, may the 640×640 export be used later as a temporary pilot only?
4. Confirm that `/home/careyu/vision_inspection_/rhs_imges` is the camera capture folder for RHS.

## 10. Status

Original-resolution annotated dataset: **NOT VERIFIED**

2480-pixel source: **NOT VERIFIED**

Higher-resolution annotated export: **PARTIALLY READY** as a 7-image subset

640×640 export: **READY** only as a derived temporary pilot, not as the production master

Registration: stopped

`REGISTRATION_STATUS: STOPPED`

`PUBLISHING_STATUS: STOPPED`

`TRAINING_STATUS: NOT STARTED`
