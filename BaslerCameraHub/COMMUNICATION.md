# Camera Hub to Flask contract

The .NET Camera Hub and the Flask inspection app are separate processes. The folder simulator remains available and uses `/camera-simulator/*`. Physical cycles use this contract.

## Authentication

Image uploads send header `X-Camera-Hub-Token`. Flask compares it with `AIE_CAMERA_HUB_TOKEN`. A missing or wrong token returns 401. The token is not a project id.

An operator arms the destination from the signed-in browser:

- `POST /camera-hub/arm` with `{}` arms the project already open in that session.
- `POST /camera-hub/arm` with `{"storage":"station"}` explicitly arms station storage.
- `POST /camera-hub/disarm` clears the arm.

The hub does not choose the project. If it sends `projectId` and that value differs from the armed project, Flask returns 409. If the armed project is gone, Flask returns 409, keeps the images under `camera_hub_hold/`, and does not write station history.

## Hub health

`GET http://127.0.0.1:5088/health`

```json
{
  "mode": "PHYSICAL CAMERA MODE",
  "simulation": false,
  "pylonBuild": false,
  "discovered": 0,
  "cameras": [
    {
      "id": "R1",
      "name": "CAM-03",
      "connected": false,
      "serialNumber": "",
      "ipAddress": "",
      "frameCounter": 0,
      "triggerCounter": 0,
      "incompleteFrames": 0,
      "error": "No discovered camera matches R1"
    }
  ]
}
```

Flask exposes the same view to the operator at `GET /camera-hub/status`.

## Cycle upload

`POST /camera-hub/cycles` as `multipart/form-data`.

| Part | Content |
| --- | --- |
| `metadata` | JSON document |
| `R1` | PNG bytes when R1 captured |
| `R2` | PNG bytes when R2 captured |

Metadata:

```json
{
  "cycleId": "cycle_20261215_ab12cd34",
  "clientRequestId": "optional-idempotency-key",
  "status": "complete",
  "error": null,
  "observations": [
    {
      "cameraId": "R1",
      "cameraName": "CAM-03",
      "captureStatus": "captured",
      "capturedAt": "2026-12-15T11:30:00+05:30",
      "frameCounter": 12,
      "pixelFormat": "BayerRG8",
      "width": 2448,
      "height": 2048,
      "error": null
    }
  ]
}
```

`captureStatus` is `captured`, `missing`, `timeout`, `failed`, or `invalid`.

Responses:

| Code | Meaning |
| --- | --- |
| 200 | Cycle stored. `inspection` is `separate` when both images were inspected, or `incomplete` when a camera failed. There is no fused verdict. |
| 400 | Metadata is missing or not JSON. |
| 401 | Hub token rejected. |
| 409 | Not armed, armed project missing, or the supplied project id does not match. Images are held. |
| 500 | Inspection result was not saved. |

A repeated `clientRequestId` returns the original cycle and `duplicate: true`.

## Timeouts and retries

- Pairing timeout defaults to 300 ms. One late camera makes the cycle incomplete. The frame that arrived is kept.
- The hub retries upload 3 times, waiting 200 ms then 400 ms, when Flask cannot be reached or returns 500.
- 400, 401, and 409 are not retried. The local `.raw` and `.png` spool files stay on disk.

## Pixel data

The hub copies the camera buffer and releases the grab result before any file or HTTP work. PNG is the lossless file sent to Flask. The original bytes are also kept as `.raw` in the hub spool. Bayer conversion uses the pixel format string read from the camera. An unrecognized format is rejected rather than assigned a guessed pattern.
