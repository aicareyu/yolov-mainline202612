# Hardware validation

These stages use the two acA2440-20gc cameras on the line PC. None of them have been run. Physical capture is not complete until each stage has a recorded result.

The wired Ethernet port on the development PC had no link when this hub was built, and pylon discovery returned no cameras. Serial numbers in `appsettings.json` are blank on purpose.

Before Stage A:

1. Connect both cameras to the GigE port and confirm the link is up.
2. Confirm the path MTU before setting `applyPacketSize` to true. The proposed packet size is 8192 bytes. Leave it false while the NIC MTU is 1500.
3. Leave `line2Strobe` false until the Line2 wiring is checked. Both cameras use Line1, rising edge, one frame per trigger.

## Stage A — Discover both cameras

Run `PylonGigEConfigurator list` and the hub health endpoint. Record both serial numbers, models, and IP addresses. Write the serial numbers into `Configuration/appsettings.json`. Set DeviceUserID `CAM-03_R1` on the R1 camera and `CAM-04_R2` on the R2 camera. Restart the hub and confirm each logical id is `bound`, not assigned by discovery order.

## Stage B — Connect each camera independently

Disable R2 and connect R1 alone. Then disable R1 and connect R2 alone. Each connection must report its own serial and IP.

## Stage C — Resolution and pixel format

Grab one free-running or software frame from each camera before enabling the photo-eye. Record width, height, and the pixel format string the camera returns. Expected size is 2448 × 2048. Do not type a Bayer pattern into the configuration. The hub reads it.

## Stage D — Hardware trigger on each camera

Enable trigger mode, Line1, rising edge. Pulse the photo-eye once for R1 alone, then once for R2 alone. Each pulse must produce one frame. `AcquisitionFrameCount` is not set.

## Stage E — Simultaneous R1 and R2

Enable both cameras. One photo-eye pulse must produce one R1 frame and one R2 frame with the same cycle id.

## Stage F — Repeated triggers and pairing

Pulse at a steady rate. Every pulse gets a new cycle id. A frame that arrives after the 300 ms pairing window stays on disk, the cycle is `incomplete`, and Flask does not return a successful inspection verdict.

## Stage G — Disconnect and reconnect

Unplug one camera during an idle period. Health must show it disconnected and must not keep counting good frames. Plug it back in and confirm the hub reconnects on the heartbeat interval.

## Stage H — Queue backpressure and retention

Stop Flask or fill the inspection queue of 4. The next cycle must be refused with a log line. Frames already queued must remain. The refused cycle's raw bytes must remain in the hub spool. Restoring Flask must upload the queued cycles. An armed project that is deleted must return HTTP 409, hold the PNGs, and must not write station history.
