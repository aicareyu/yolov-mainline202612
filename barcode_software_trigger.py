"""Barcode camera as the software trigger for Left / Top / Right inspection.

Every POLL_SEC seconds the barcode camera blinks (heartbeat scan).
The first successful read of a barcode fires one trigger.
Later scans of the SAME barcode are ignored. A different barcode starts a new cycle.

One-camera test (no LHS/TOP/RHS):
  python3 barcode_software_trigger.py --demo --barcode 0

Full station:
  python3 barcode_software_trigger.py --barcode 0 --lhs 1 --top 2 --rhs 3

Press Q in a camera window to stop demo.
"""

import argparse
import json
import os
import sys
import threading
import time
from datetime import datetime

import cv2
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from app import (  # noqa: E402
    DEFAULT_VIEW_WEIGHTS,
    _decode_barcodes,
    get_inference_imgsz,
    _station_view_engine,
    inspect_frame_yolo,
    load_calibrated_checkpoints,
)
from checkpoint_calibration import get_view_detection_config  # noqa: E402
import app as app_module  # noqa: E402

POLL_SEC = 5.0
VIEWS = ("LHS", "TOP", "RHS")
LOG_PATH = os.path.join(SCRIPT_DIR, "logs", "barcode_triggers.jsonl")
SIGNAL_PATH = os.path.join(SCRIPT_DIR, "logs", "station_trigger.signal")
CAPTURE_DIR = os.path.join(SCRIPT_DIR, "results", "station_triggers")


def _safe(code):
    return "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in (code or "code"))[:48]


def open_camera(index, name):
    cap = cv2.VideoCapture(int(index), cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_V4L2)
    if not cap.isOpened():
        cap = cv2.VideoCapture(int(index))
    if not cap.isOpened():
        raise RuntimeError(f"{name} camera index {index} did not open. Try --barcode 0 or 1.")
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 30)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def grab(cap, name, warmup=2):
    frame = None
    for _ in range(max(warmup, 1)):
        ok, frame = cap.read()
        if not ok:
            frame = None
    if frame is None:
        raise RuntimeError(f"No frame from {name} camera.")
    return frame


def decode_code_fast(frame):
    """Quick QR / Code128 read — used by the live preview so the camera does not freeze."""
    if frame is None or getattr(frame, "size", 0) == 0:
        return ""
    if len(frame.shape) == 2:
        gray = frame
    elif frame.shape[2] == 4:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGRA2GRAY)
    else:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]
    if max(h, w) > 720:
        s = 720.0 / max(h, w)
        gray = cv2.resize(gray, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    try:
        from pyzbar.pyzbar import ZBarSymbol, decode as zbar_decode
        symbols = [ZBarSymbol.QRCODE, ZBarSymbol.CODE128]
        for obj in zbar_decode(gray, symbols=symbols) or []:
            text = (obj.data or b"").decode("utf-8", errors="ignore").strip()
            if text:
                return text
    except Exception:
        pass
    try:
        val, _pts, _ = cv2.QRCodeDetector().detectAndDecode(gray)
        if val:
            return val.strip()
    except Exception:
        pass
    return ""


def decode_code(frame):
    text = decode_code_fast(frame)
    if text:
        return text
    rows = _decode_barcodes(frame) or []
    if not rows:
        return ""
    return (rows[0].get("text") or "").strip()


def inspect_view(frame, view, models):
    view = view.upper()
    cfg = get_view_detection_config(view)
    conf = cfg.get("conf_default", 0.01)
    model = models[view]
    path = DEFAULT_VIEW_WEIGHTS[view]
    imgsz = get_inference_imgsz(path, int(cfg.get("imgsz_default") or 1280), frame.shape)
    annotated, checkpoints, detections, counts, verdict, present, missing = inspect_frame_yolo(
        frame.copy(), model, view, conf=conf, imgsz=imgsz
    )
    return {
        "view": view,
        "verdict": verdict,
        "pass": verdict == "OK",
        "counts": counts,
        "present": present,
        "missing": missing,
        "detections": len(detections or []),
        "checkpoints": checkpoints,
        "annotated": annotated,
    }


def write_jsonl(row):
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=True) + "\n")


def write_signal(code, verdict, paths):
    os.makedirs(os.path.dirname(SIGNAL_PATH), exist_ok=True)
    payload = {
        "ts": datetime.now().isoformat(timespec="seconds"),
        "barcode": code,
        "verdict": verdict,
        "paths": paths,
        "pulse": 1,
    }
    with open(SIGNAL_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
        f.write("\n")


def build_trigger_window(code, frame):
    """Green panel + captured barcode image: SOFTWARE TRIGGERED."""
    h, w = frame.shape[:2]
    scale = 640 / max(h, 1)
    vis = cv2.resize(frame, (int(w * scale), int(h * scale)))
    banner_h = 140
    canvas = np.zeros((vis.shape[0] + banner_h, max(vis.shape[1], 720), 3), dtype=np.uint8)
    canvas[:] = (32, 110, 40)
    cv2.putText(canvas, "SOFTWARE TRIGGERED", (24, 58), cv2.FONT_HERSHEY_SIMPLEX, 1.35, (255, 255, 255), 3)
    cv2.putText(canvas, f"Barcode: {code}", (24, 108), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (220, 255, 220), 2)
    canvas[banner_h:banner_h + vis.shape[0], :vis.shape[1]] = vis
    return canvas


class BarcodeSoftwareTrigger:
    """Software trigger point: first barcode read → one signal. Same code ignored."""

    def __init__(self, barcode=0, lhs=1, top=2, rhs=3, poll_sec=POLL_SEC, on_trigger=None, demo=False):
        self.demo = bool(demo)
        self.indexes = {"BARCODE": barcode} if self.demo else {
            "BARCODE": barcode, "LHS": lhs, "TOP": top, "RHS": rhs
        }
        self.poll_sec = float(poll_sec)
        self.on_trigger = on_trigger or (self.show_demo_trigger if self.demo else self.run_inspection)
        self.caps = {}
        self.models = {}
        self.last_seen = ""
        self.triggered_for = ""
        self.empty_polls = 0
        self.busy = False
        self._last_barcode_frame = None

    def start_cameras(self):
        for name, idx in self.indexes.items():
            self.caps[name] = open_camera(idx, name)
            print(f"[trigger] {name} camera opened on index {idx}")

    def load_models(self):
        if self.demo:
            print("[trigger] one-camera demo — no Left/Top/Right inspect")
            return
        app_module.CHASSIS_CHECKPOINTS = load_calibrated_checkpoints()
        for view in VIEWS:
            path = DEFAULT_VIEW_WEIGHTS[view]
            if not os.path.isfile(path):
                raise RuntimeError(f"Missing weights for {view}: {path}")
            model, load_error = _station_view_engine(path)
            if model is None:
                raise RuntimeError(load_error or f"Missing weights for {view}.")
            self.models[view] = model
            print(f"[trigger] loaded {view} → {os.path.basename(path)}")

    def close(self):
        for cap in self.caps.values():
            try:
                cap.release()
            except Exception:
                pass
        self.caps.clear()
        if self.demo:
            cv2.destroyAllWindows()

    def poll_barcode(self):
        frame = grab(self.caps["BARCODE"], "BARCODE", warmup=1)
        code = decode_code(frame)
        print(f"[trigger] heartbeat {datetime.now().strftime('%H:%M:%S')} blink barcode={code or '(none)'}")
        return code, frame

    def capture_views(self, barcode_frame=None):
        if self.demo:
            frame = barcode_frame if barcode_frame is not None else grab(self.caps["BARCODE"], "BARCODE", warmup=1)
            return {"BARCODE": frame}
        frames = {}
        for view in VIEWS:
            frames[view] = grab(self.caps[view], view, warmup=3)
        return frames

    def show_demo_trigger(self, code, frames):
        frame = frames.get("BARCODE")
        if frame is None:
            frame = next(iter(frames.values()))
        panel = build_trigger_window(code, frame)
        cv2.namedWindow("SOFTWARE TRIGGERED", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("SOFTWARE TRIGGERED", 1000, 700)
        cv2.moveWindow("SOFTWARE TRIGGERED", 80, 60)
        cv2.imshow("SOFTWARE TRIGGERED", panel)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        os.makedirs(CAPTURE_DIR, exist_ok=True)
        snap = os.path.join(CAPTURE_DIR, f"demo_{stamp}_{_safe(code)}.jpg")
        cv2.imwrite(snap, panel)
        event = {
            "ts": datetime.now().isoformat(timespec="seconds"),
            "barcode": code,
            "verdict": "TRIGGERED",
            "demo": True,
            "snapshot": snap,
        }
        write_jsonl(event)
        write_signal(code, "TRIGGERED", {"demo": snap})
        print(f"[trigger] SOFTWARE TRIGGERED barcode={code} — new window opened")
        return event

    def run_inspection(self, code, frames):
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = os.path.join(CAPTURE_DIR, f"{stamp}_{_safe(code)}")
        os.makedirs(out_dir, exist_ok=True)
        results = []
        paths = {}
        for view in VIEWS:
            raw_path = os.path.join(out_dir, f"{view}.jpg")
            cv2.imwrite(raw_path, frames[view])
            rec = inspect_view(frames[view], view, self.models)
            vis_path = os.path.join(out_dir, f"{view}_result.jpg")
            cv2.imwrite(vis_path, rec["annotated"])
            rec.pop("annotated", None)
            rec.pop("checkpoints", None)
            rec["raw"] = raw_path
            rec["result"] = vis_path
            results.append(rec)
            paths[view] = vis_path
            print(f"[trigger] {view} {rec['verdict']} missing={rec['missing']}")
        station_pass = all(r["pass"] for r in results)
        verdict = "OK" if station_pass else "NG"
        event = {
            "ts": datetime.now().isoformat(timespec="seconds"),
            "barcode": code,
            "verdict": verdict,
            "views": results,
            "dir": out_dir,
        }
        write_jsonl(event)
        write_signal(code, verdict, paths)
        print(f"[trigger] STATION {verdict} barcode={code} saved={out_dir}")
        return event

    def maybe_fire(self, code):
        if not code:
            self.empty_polls += 1
            return None
        self.empty_polls = 0
        if self.busy:
            print("[trigger] blink — capture running, ignore")
            return None
        if code == self.triggered_for:
            print(f"[trigger] blink — {code} already triggered, ignore (no signal)")
            return None
        print(f"[trigger] FIRST READ {code} — software trigger")
        self.busy = True
        try:
            frames = self.capture_views(barcode_frame=self._last_barcode_frame)
            event = self.on_trigger(code, frames)
            self.triggered_for = code
            self.last_seen = code
            return event
        finally:
            self.busy = False

    def loop(self):
        if self.demo:
            self.loop_demo()
            return
        self.start_cameras()
        self.load_models()
        print(f"[trigger] polling barcode every {self.poll_sec:.0f}s. Ctrl+C to stop.")
        try:
            while True:
                t0 = time.time()
                try:
                    code, frame = self.poll_barcode()
                    self._last_barcode_frame = frame
                    self.maybe_fire(code)
                except Exception as e:
                    print(f"[trigger] cycle error: {e}")
                elapsed = time.time() - t0
                time.sleep(max(0.2, self.poll_sec - elapsed))
        except KeyboardInterrupt:
            print("\n[trigger] stopped")
        finally:
            self.close()

    def loop_demo(self):
        """Smooth live preview. Every 5s blink + background decode. New barcode opens trigger window."""
        self.start_cameras()
        self.load_models()
        cv2.namedWindow("Barcode camera", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Barcode camera", 960, 540)
        last_blink = 0.0
        blink_until = 0.0
        scan_lock = threading.Lock()
        result = {"ready": False, "code": ""}
        scanning = {"on": False}

        def scan_worker(snap):
            try:
                code = decode_code_fast(snap)
                with scan_lock:
                    result["code"] = code
                    result["ready"] = True
            finally:
                scanning["on"] = False

        print("[trigger] Yellow SCAN every 5s continues after trigger. Press Q to stop.")
        try:
            while True:
                ok, frame = self.caps["BARCODE"].read()
                if not ok or frame is None:
                    continue
                vis = frame.copy()
                now = time.time()
                h, w = vis.shape[:2]
                with scan_lock:
                    ready = result["ready"]
                    code = result["code"]
                    if ready:
                        result["ready"] = False
                if ready:
                    print(f"[trigger] {datetime.now().strftime('%H:%M:%S')} barcode={code or '(none)'}")
                    self._last_barcode_frame = frame.copy()
                    if code and code != self.triggered_for:
                        self.maybe_fire(code)
                if now - last_blink >= self.poll_sec:
                    last_blink = now
                    blink_until = now + 0.5
                    if not scanning["on"]:
                        scanning["on"] = True
                        threading.Thread(target=scan_worker, args=(frame.copy(),), daemon=True).start()
                blinking = now < blink_until
                if blinking:
                    cv2.rectangle(vis, (8, 8), (w - 8, h - 8), (0, 255, 255), 10)
                    cv2.putText(vis, "SCAN", (24, 64), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 255, 255), 3)
                status = ("TRIGGERED " + self.triggered_for) if self.triggered_for else "waiting for barcode"
                cv2.putText(vis, status, (16, h - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
                cv2.imshow("Barcode camera", vis)
                if self.triggered_for:
                    out = build_trigger_window(self.triggered_for, frame)
                    if blinking:
                        cv2.rectangle(out, (8, 8), (out.shape[1] - 8, out.shape[0] - 8), (0, 255, 255), 12)
                        cv2.putText(out, "SCAN", (24, 48), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 255, 255), 3)
                    cv2.namedWindow("SOFTWARE TRIGGERED", cv2.WINDOW_NORMAL)
                    cv2.imshow("SOFTWARE TRIGGERED", out)
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q"), ord("Q")):
                    break
        except KeyboardInterrupt:
            print("\n[trigger] stopped")
        finally:
            self.close()


def parse_args():
    p = argparse.ArgumentParser(description="Barcode software trigger")
    p.add_argument("--demo", action="store_true", help="One camera only: open SOFTWARE TRIGGERED window")
    p.add_argument("--barcode", type=int, default=0, help="Barcode camera index")
    p.add_argument("--lhs", type=int, default=1, help="Left camera index")
    p.add_argument("--top", type=int, default=2, help="Top camera index")
    p.add_argument("--rhs", type=int, default=3, help="Right camera index")
    p.add_argument("--poll", type=float, default=POLL_SEC, help="Barcode poll interval in seconds")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    BarcodeSoftwareTrigger(
        barcode=args.barcode,
        lhs=args.lhs,
        top=args.top,
        rhs=args.rhs,
        poll_sec=args.poll,
        demo=args.demo,
    ).loop()
