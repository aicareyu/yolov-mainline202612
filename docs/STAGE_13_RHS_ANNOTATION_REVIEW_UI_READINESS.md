# Stage 13 — RHS annotation review UI readiness

This phase prepares the registered RHS pilot for manual annotation review. It does not accept, reject, or edit any pilot annotation. It does not publish COCO, train a model, or activate a model.

The earlier audit remains in `docs/STAGE_13_RHS_PILOT_ANNOTATION_QUALITY_AUDIT.md`. That audit found 28 images, 209 draft manual boxes, 24 small boxes, and 6 partial-overlap pairs. COCO publication is still blocked because no box is accepted.

## Project

| Field | Value |
| --- | --- |
| Project | `RHS - 640px Roboflow Pilot` |
| Project ID | `75d4dc10-41d7-4a22-bf9a-fb781471ba30` |
| Dataset ID | `364d16a2-4c44-4c45-acfc-42d2cf64fab9` |
| Last opened after this phase | null |
| Annotation database SHA-256 | `0487884153ab0af4f5a9d9baade8969fbc90c6e44a084e65ccbb57c1618ce417` |

Application startup does not open this project. This phase did not open it, did not change the active inspection dataset, and did not write `datasets/rhs`.

A read-only flag check against the pilot database found the same audit counts: 28 images, 209 drafts, 24 small boxes, 12 overlapping annotations in 6 pairs. The database hash was unchanged after that read.

## Existing functionality

These review features were already present:

- Project opening is a manual `POST /projects/open`. Startup does not open a project.
- The image list shows filename, dimensions, split, and draft / accepted / rejected counts.
- Opening an image loads every stored box, including drafts.
- The canvas draws draft boxes in amber, accepted boxes in green, and rejected boxes in red.
- Image dimensions appear in the image list and image header.
- Zoom in, zoom out, fit, pan, and wheel zoom already exist.
- An annotation can be selected from the box list.
- The detail panel already showed status, source, and normalized `cx`, `cy`, width, and height.
- Accept, reject, save, and edit already act on the selected annotation only.
- Accept, reject, and edit write the open project database. They do not write `datasets/rhs`.
- Each create, edit, accept, and reject already stores a revision row.

## Newly implemented functionality

The existing screen could display drafts, but it could not filter the audit findings, show pixel size, select a box by clicking it, step through images, zoom to one box, or show revision history. Those review features were added on the existing annotation routes and screen.

| Feature | Implementation |
| --- | --- |
| Review flags | `GET /annotation/datasets/<dataset_id>/review-flags` reads the project database and returns small-box and partial-overlap flags. It does not change status. |
| Small-box rule | Either pixel side under 8 px, or normalized area under 0.001. This is the Phase 4 audit rule. |
| Partial-overlap rule | Any pair on the same image with IoU greater than 0. |
| Filters | All, Draft, Accepted, Rejected, Small boxes, Partial overlap. Filters hide unmatched images and boxes. They do not accept or reject anything. |
| Visual indicators | Small boxes get an orange outer stroke. Overlap boxes get a purple outer stroke. The box list marks `small` and `overlap`. |
| Status legend | Draft, accepted, rejected, small, and overlap are labeled on the review screen. |
| Image navigation | Previous image and Next image walk the current filtered image list. |
| Selection | Clicking a box on the canvas selects it. The list still selects a box. |
| Coordinates and size | The detail panel now shows class, status, normalized box, and pixel width and height. |
| Zoom to box | Zooms the canvas to the selected box so a small box can be inspected. |
| Revision history | `GET /annotation/annotations/<annotation_id>/revisions` returns the stored history. The detail panel lists each action and time. |

The existing quality-review thresholds were left unchanged. That review still uses its own small-side and high-overlap rules. The new review flags use the Phase 4 audit rules so the 24 small boxes and 6 overlap pairs from that audit appear on this screen.

## Review workflow

Individual review is available after the project is opened:

1. Select one annotation from the list or by clicking the box.
2. Accept changes only that annotation to `accepted`.
3. Reject changes only that annotation to `rejected`.
4. Save draft or Apply box edits only that annotation and returns it to `draft`.
5. Each of those actions appends a revision row. Earlier revision rows stay in place.
6. Label files, when written, are written under the open project. Source images and source YOLO labels in `datasets/rhs` are not written.

No pilot annotation was accepted, rejected, or edited in this phase.

## Tests

Focused tests:

```text
python3 -m unittest discover -s tests -p 'test_annotation_review.py'
```

Result: 6 tests, OK.

Those tests cover:

- Draft annotation loading and rendering fields.
- Bounding-box data used by the canvas.
- Annotation selection helpers in the page.
- Individual acceptance and rejection.
- Revision history.
- Project isolation.
- Source immutability.

Full suite:

```text
python3 -m unittest discover -s tests -p 'test_*.py'
```

Result: 179 tests, OK.

The review tests used temporary projects. They confirmed that `datasets/rhs` and the RHS pilot annotation database were unchanged.

## Browser check

The application was started only long enough to confirm the served page contains the new review controls. The login overlay blocked an unsigned click into Annotate. The RHS pilot was not opened. After that check, `lastOpened` was still null and the pilot annotation database hash was unchanged.

A signed-in review of the 28 pilot images was not performed in this phase. That review is the next manual step.

## Remaining blockers

1. All 209 pilot boxes are still drafts. COCO publication remains blocked until accepted boxes exist.
2. The 24 small boxes and 6 partial-overlap pairs still need a signed-in visual review.
3. This project is still the 640×640 stretched pilot, not the unlabeled 3840×2160 captures.
4. The project has not been opened. Opening it is required before the review screen can load these images.

## Manual testing instructions

1. Sign in as an editor.
2. Open **Projects**.
3. Open `RHS - 640px Roboflow Pilot`. Do not import another dataset.
4. Open **Dataset Annotate**.
5. Select dataset `RHS_Roboflow_Import`.
6. Confirm the image list shows 28 images, each with dimensions and draft counts.
7. Open one train image, one valid image, and one test image. Confirm the draft boxes appear in amber.
8. Use **Next image** and **Previous image**.
9. Select a box from the list, then click another box on the canvas. Confirm class, status, normalized coordinates, pixel size, and revision history.
10. Use **Zoom to box** on the smallest box, `69f4e5c8-af31-438a-833e-3a35a638d371`.
11. Use the **Small boxes** and **Partial overlap** filters. Confirm they only hide boxes and do not change status.
12. Do not publish COCO. Accept or reject a box only after you have reviewed it.

## Status

`REVIEW_UI_STATUS: READY FOR MANUAL REVIEW`

`ANNOTATION_APPROVAL_STATUS: NOT STARTED`

`COCO_PUBLISHING_STATUS: STOPPED`

`TRAINING_STATUS: NOT STARTED`

`COCO_READINESS: NOT READY FOR COCO PUBLICATION`
