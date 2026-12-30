from flask import Flask, render_template, request, jsonify, send_file, session, redirect
import cv2
import os
import subprocess
import sys
import base64
import json
from datetime import datetime, timezone
import shutil
from werkzeug.utils import secure_filename
import psycopg2
import psycopg2.extras
from psycopg2.pool import SimpleConnectionPool
import requests

import os_compat
from checkpoint_calibration import (
    apply_calibration_to_checkpoints,
    calibrate_all_views,
    get_view_detection_config,
    COMMON_COUNTS,
)
from feedback_manager import (
    export_feedback_to_dataset,
    get_feedback_stats,
    save_mistake_report,
)
from dataset_importer import count_dataset, import_roboflow_zip, ensure_incoming_dirs
from vlm_reasoner import check_vlm_status, run_vlm_reasoning
from data_retention import cleanup_expired_records, get_retention_days
from new_part.auth import login_required
from runtime.factory import RuntimeFactory
from app_config import (
    debug as config_debug,
    host as config_host,
    port as config_port,
    db_host,
    db_name,
    db_password,
    db_port,
    db_user,
    downloads_dir,
    incoming_dir,
    APP_ROOT,
    logger,
    model_file,
    projects_root,
    resolve_model_path,
    results_dir,
    results_video_dir,
    safe_error,
    sqlite_path,
    upload_dir,
    video_dir,
)

FALLBACK_WEIGHTS = model_file("bestyolo11-640.pt")
DEFAULT_VIEW_WEIGHTS = {
    "LHS": model_file("lhs_best.pt"),
    "RHS": model_file("rhs_best.pt"),
    "TOP": model_file("top_best.pt"),
}
ANALYZE_WEIGHTS = model_file("best0-3.pt")
STATION_MODEL_FILES = (
    ("ws/lhs_best.pt", DEFAULT_VIEW_WEIGHTS["LHS"]),
    ("ws/top_best.pt", DEFAULT_VIEW_WEIGHTS["TOP"]),
    ("ws/rhs_best.pt", DEFAULT_VIEW_WEIGHTS["RHS"]),
    ("ws/best0-3.pt", ANALYZE_WEIGHTS),
    ("ws/bestyolo11-640.pt", FALLBACK_WEIGHTS),
)


def select_station_model(camera_view, requested=None, kind="view"):
    """Pick one station weight. Analyze uses best0-3.pt. A view uses that view's weight."""
    view = str(camera_view or "LHS").strip().upper()
    if kind == "analyze":
        default = ANALYZE_WEIGHTS
    else:
        default = DEFAULT_VIEW_WEIGHTS.get(view) or FALLBACK_WEIGHTS
    return resolve_model_path(requested, default)


def get_openai_api_key():
    """Environment first, then classify/.env. The key is never logged."""
    env_key = (os.environ.get("OPENAI_API_KEY") or "").strip()
    if env_key:
        return env_key
    try:
        env_path = os.path.join(os.path.dirname(__file__), "classify", ".env")
        if os.path.exists(env_path):
            with open(env_path, "r", encoding="utf-8") as handle:
                for line in handle:
                    if line.strip().startswith("OPENAI_API_KEY="):
                        return line.strip().split("OPENAI_API_KEY=", 1)[1].strip()
    except OSError:
        logger.warning("OpenAI key file could not be read")
    return ""

VIEW_CAMERA_DESCRIPTION = {
    "LHS": (
        "Left-hand side (LHS) profile view of the EV scooter in the inspection booth. "
        "The scooter typically faces right. Inspect handlebar bolts, rear brake clamp, "
        "side-stand sensor, stand spring, brake cable routing, center-stand pivot, "
        "pillion step bolts, and rear cushion bracket bolts along the visible left frame."
    ),
    "TOP": (
        "Top-down view of the scooter chassis. Inspect battery box bolts/screws and "
        "motor cover fasteners visible from above."
    ),
    "RHS": (
        "Right-hand side (RHS) profile view. Inspect handlebar RHS bolt, earth bolt and "
        "cable, main stand spring, TCU orientation/mounting, tail light bolt, and "
        "tail light boot clamp on the visible right side."
    ),
}


def _roi_location_hint(roi):
    rx, ry = roi
    h = "left" if rx < 0.33 else "center" if rx < 0.66 else "right"
    v = "upper" if ry < 0.33 else "middle" if ry < 0.66 else "lower"
    return f"{v}-{h} area (norm x={rx:.2f}, y={ry:.2f})"


def _encode_image_for_gpt(image_path, max_dim=1536):
    """Read image, optionally downscale, return base64 JPEG for GPT Vision."""
    img = cv2.imread(image_path)
    if img is None:
        with open(image_path, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")
    h, w = img.shape[:2]
    if max(h, w) > max_dim:
        scale = max_dim / max(h, w)
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        with open(image_path, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")
    return base64.b64encode(buf).decode("utf-8")


def _find_reference_image(camera_view):
    """Optional booth reference photo from dataset (not required for GPT inspect)."""
    view_key = camera_view.lower()
    ref_dir = os.path.join(os.path.dirname(__file__), "datasets", view_key, "train", "images")
    if not os.path.isdir(ref_dir):
        return None
    for name in sorted(os.listdir(ref_dir)):
        if name.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
            return os.path.join(ref_dir, name)
    return None


def _build_gpt_checkpoint_prompt(camera_view, view_checkpoints):
    lines = []
    for cp in view_checkpoints:
        hint = _roi_location_hint(cp["roi"])
        lines.append(
            f"  - id={cp['id']}, acpd={cp['acpd']}: \"{cp['name']}\" "
            f"[{cp['status']}] — expected near {hint}"
        )
    checkpoint_block = "\n".join(lines)
    view_desc = VIEW_CAMERA_DESCRIPTION.get(camera_view, camera_view)
    return f"""You are an expert EV scooter assembly QA vision inspector (Mainline booth).

Camera view: {camera_view}
Scene: {view_desc}

Inspect EVERY checkpoint below on the FACTORY PHOTO (last image). Use the RFQ part names and expected regions — no YOLO training labels are needed.

Checkpoints (use exact "id" in your JSON):
{checkpoint_block}

Rules:
- "Common" checkpoints: status MUST be "Present" or "Missing" (never skip).
- "Part NA" checkpoints: status MUST be "Part NA".
- Factory assembly line: assume parts are installed unless clearly absent.
- "Present" = part/bolt/spring/clamp visible and reasonably installed.
- "Missing" ONLY when the part is clearly absent, not installed, or obviously wrong — NOT when uncertain.
- For "orientation" checks: mark Present unless the part is clearly reversed or missing.
- Do NOT return bounding boxes — only status and reason per checkpoint.

Return ONLY this JSON (no markdown):
{{
  "checkpoints": [
    {{
      "id": 1,
      "status": "Present",
      "reason": "brief observation"
    }}
  ],
  "summary": "one-line overall verdict"
}}"""


def _parse_gpt_bbox(item):
    """Extract normalized [cx, cy, w, h] from GPT checkpoint item."""
    raw = item.get("bbox") or item.get("box")
    if raw is None:
        return None
    if isinstance(raw, dict):
        vals = [raw.get("cx"), raw.get("cy"), raw.get("w"), raw.get("h")]
    elif isinstance(raw, (list, tuple)) and len(raw) >= 4:
        vals = list(raw[:4])
    else:
        return None
    try:
        cx, cy, w, h = [float(v) for v in vals]
    except (TypeError, ValueError):
        return None
    if not all(0 <= v <= 1 for v in (cx, cy)):
        return None
    w = max(0.02, min(w, 0.35))
    h = max(0.02, min(h, 0.35))
    return [cx, cy, w, h]


def apply_gpt_results(checkpoint_results, gpt_checkpoints):
    """Merge GPT status/reason into checkpoint list (boxes assigned separately)."""
    gpt_map = {}
    for item in gpt_checkpoints:
        if "id" in item and item["id"] is not None:
            gpt_map[int(item["id"])] = item
        elif "acpd" in item and item["acpd"] is not None:
            gpt_map[f"acpd_{item['acpd']}"] = item

    for cp in checkpoint_results:
        gpt_item = gpt_map.get(cp["id"]) or gpt_map.get(f"acpd_{cp['acpd']}")
        if gpt_item:
            cp["current_status"] = gpt_item.get("status", "Not Detected")
            cp["reason"] = gpt_item.get("reason", "")
            cp["confidence"] = float(gpt_item.get("confidence", 0.85))
            cp["bbox"] = None
        elif cp["status"] == "Common":
            cp["current_status"] = "Not Detected"
            cp["reason"] = "GPT did not return this checkpoint."
            cp["bbox"] = None
        else:
            cp["current_status"] = "Part NA"
            cp["reason"] = "Excluded configuration."
            cp["bbox"] = None


def reconcile_gpt_checkpoints(checkpoint_results):
    """Avoid false NG on orientation checks when the related part is clearly present."""
    by_id = {cp["id"]: cp for cp in checkpoint_results}
    for presence_id, orient_id in ((8, 9), (24, 23)):
        part = by_id.get(presence_id)
        orient = by_id.get(orient_id)
        if not part or not orient:
            continue
        if (part.get("current_status") == "Present"
                and orient.get("current_status") == "Missing"):
            orient["current_status"] = "Present"
            orient["reason"] = (
                "Companion part visible — orientation accepted unless clearly reversed."
            )
    return checkpoint_results


def make_bolt_bbox(cx, cy, w=0.036, h=0.054):
    """Normalized YOLO-style box [cx, cy, w, h] sized like training annotations."""
    return [float(cx), float(cy), float(w), float(h)]


def merge_yolo_with_gpt(checkpoint_results, detections, camera_view):
    """If YOLO sees a bolt near the ROI, confirm Present (fixes GPT false negatives)."""
    import math
    threshold = get_view_detection_config(camera_view).get("match_threshold", 0.12)
    for cp in checkpoint_results:
        if cp["status"] != "Common":
            continue
        rx, ry = cp["roi"]
        for det in detections:
            bbox = det.get("bbox", [])
            if len(bbox) < 2:
                continue
            if math.hypot(bbox[0] - rx, bbox[1] - ry) <= threshold:
                cp["current_status"] = "Present"
                cp["confidence"] = max(cp.get("confidence", 0), det.get("confidence", 0.5))
                break


def assign_boxes_at_roi(checkpoint_results):
    """Place annotation-sized box at calibrated ROI center — bolt/nut only."""
    for cp in checkpoint_results:
        if cp["status"] != "Common" or cp["current_status"] not in ("Present", "Missing"):
            cp["bbox"] = None
            continue
        rx, ry = cp["roi"]
        bw, bh = cp.get("bolt_wh", [0.036, 0.054])
        cp["bbox"] = make_bolt_bbox(rx, ry, bw, bh)


def assign_boxes_to_gpt_checkpoints(checkpoint_results, detections, camera_view):
    assign_boxes_at_roi(checkpoint_results)


def run_yolo_detections_for_boxes(frame_bgr, model_path, camera_view, conf, img_size):
    """Lightweight YOLO pass — detection locations only (used with GPT status)."""
    from ultralytics import YOLO
    if not os.path.exists(model_path):
        return []
    model = YOLO(model_path)
    auto_imgsz = get_inference_imgsz(model_path, img_size)
    results, _ = predict_adaptive_conf(model, frame_bgr, conf, auto_imgsz)
    detections, _ = extract_yolo_detections(results[0])
    view_cfg = get_view_detection_config(camera_view)
    detections = filter_detections_in_zone(detections, camera_view)
    return deduplicate_detections(
        detections, dist_threshold=view_cfg.get("dedup_dist", 0.04))


def run_gpt_detection(image_path, camera_view):
    """Call GPT-4o Vision — inspect all RFQ checkpoints without YOLO training data."""
    api_key = get_openai_api_key()
    if not api_key:
        raise ValueError("OpenAI API Key not found! Please check classify/.env.")

    base64_image = _encode_image_for_gpt(image_path)
    view_checkpoints = CHASSIS_CHECKPOINTS.get(camera_view, [])
    prompt = _build_gpt_checkpoint_prompt(camera_view, view_checkpoints)

    content_parts = [{"type": "text", "text": prompt}]
    ref_path = _find_reference_image(camera_view)
    if ref_path:
        ref_b64 = _encode_image_for_gpt(ref_path, max_dim=1024)
        content_parts.append({
            "type": "text",
            "text": "Reference booth photo (same camera angle — use only for layout context):",
        })
        content_parts.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/jpeg;base64,{ref_b64}", "detail": "low"},
        })
    content_parts.append({
        "type": "text",
        "text": "FACTORY PHOTO TO INSPECT (draw bboxes on this image):",
    })
    content_parts.append({
        "type": "image_url",
        "image_url": {"url": f"data:image/jpeg;base64,{base64_image}", "detail": "high"},
    })

    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"}
    payload = {
        "model": "gpt-4o",
        "response_format": {"type": "json_object"},
        "messages": [{"role": "user", "content": content_parts}],
        "max_tokens": 4096,
        "temperature": 0.1,
    }

    response = requests.post(
        "https://api.openai.com/v1/chat/completions",
        headers=headers,
        json=payload,
        timeout=120,
    )
    if not response.ok:
        err_body = response.text[:500]
        raise RuntimeError(f"OpenAI API error {response.status_code}: {err_body}")
    api_response = response.json()
    content = api_response["choices"][0]["message"]["content"]
    return json.loads(content)


def verify_gpt_api_key():
    """Quick check that the OpenAI key is configured and valid."""
    api_key = get_openai_api_key()
    if not api_key:
        return {"configured": False, "working": False, "message": "No API key in classify/.env"}
    try:
        r = requests.get(
            "https://api.openai.com/v1/models",
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=15,
        )
        if r.ok:
            return {"configured": True, "working": True, "message": "GPT-4o Vision ready"}
        return {"configured": True, "working": False, "message": f"API rejected key ({r.status_code})"}
    except Exception as e:
        return {"configured": True, "working": False, "message": str(e)}

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = upload_dir
app.config['VIDEO_FOLDER'] = video_dir
app.config['RESULTS_FOLDER'] = results_dir
app.config['RESULTS_VIDEO_FOLDER'] = results_video_dir
app.config['DOWNLOADS_FOLDER'] = downloads_dir
app.config['PROJECTS_ROOT'] = projects_root
app.config['MAX_CONTENT_LENGTH'] = 500 * 1024 * 1024  # 500MB for video uploads

# Database identity only. The password stays in the environment.
app.config['DB_HOST'] = db_host
app.config['DB_PORT'] = db_port
app.config['DB_NAME'] = db_name
app.config['DB_USER'] = db_user

# Create directories if they don't exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['VIDEO_FOLDER'], exist_ok=True)
os.makedirs(app.config['RESULTS_FOLDER'], exist_ok=True)
os.makedirs(app.config['RESULTS_VIDEO_FOLDER'], exist_ok=True)
os.makedirs(app.config['DOWNLOADS_FOLDER'], exist_ok=True)
os.makedirs(app.config['PROJECTS_ROOT'], exist_ok=True)
os.makedirs('static', exist_ok=True)
ensure_incoming_dirs()
app.config['INCOMING_FOLDER'] = incoming_dir
app.config['RETENTION_DAYS'] = get_retention_days()
try:
    from new_part.routes import register_dino_part_routes
    register_dino_part_routes(app)
except Exception as _dino_route_err:
    print(f"DINO new-part routes not loaded: {_dino_route_err}")
try:
    from project_mgmt.routes import register_project_routes
    register_project_routes(app)
except Exception as _project_route_err:
    print(f"Project routes not loaded: {_project_route_err}")
try:
    from camera_simulator.routes import register_camera_routes
    register_camera_routes(app)
except Exception as _camera_route_err:
    print(f"Camera simulator routes not loaded: {_camera_route_err}")
try:
    from camera_hub.routes import register_camera_hub_routes
    register_camera_hub_routes(app)
except Exception as _hub_route_err:
    print(f"Camera hub routes not loaded: {_hub_route_err}")
try:
    from inspection_map.routes import register_camera_map_routes
    register_camera_map_routes(app)
except Exception as _map_route_err:
    print(f"Camera map routes not loaded: {_map_route_err}")
try:
    from annotation.routes import register_annotation_routes
    register_annotation_routes(app)
except Exception as _annotation_route_err:
    print(f"Annotation routes not loaded: {_annotation_route_err}")
try:
    from training.routes import register_training_routes
    register_training_routes(app)
except Exception as _training_route_err:
    print(f"Training configuration routes not loaded: {_training_route_err}")
try:
    from platform_index.routes import register_platform_routes
    # The connection helpers are defined further down, so they are looked up when a request arrives.
    register_platform_routes(
        app,
        get_connection=lambda: get_db_connection(),
        return_connection=lambda conn: return_db_connection(conn),
        uses_postgres=lambda: not use_sqlite and db_pool is not None,
        station_models=lambda: sum(1 for _name, path in STATION_MODEL_FILES if path and os.path.isfile(path)),
    )
except Exception as _platform_route_err:
    print(f"Platform dashboard routes not loaded: {_platform_route_err}")

# Connection pool for PostgreSQL and SQLite fallback
db_pool = None
use_sqlite = False
sqlite_db_path = sqlite_path
import sqlite3

def init_database():
    """Initialize the PostgreSQL database (or fall back to SQLite if unavailable)"""
    global db_pool, use_sqlite
    try:
        logger.info(
            "Connecting to PostgreSQL %s:%s/%s as %s",
            app.config['DB_HOST'],
            app.config['DB_PORT'],
            app.config['DB_NAME'],
            app.config['DB_USER'],
        )
        
        # Create connection pool
        db_pool = SimpleConnectionPool(
            1, 20,  # min and max connections
            host=app.config['DB_HOST'],
            port=app.config['DB_PORT'],
            database=app.config['DB_NAME'],
            user=app.config['DB_USER'],
            password=db_password,
        )
        
        # Get connection from pool
        conn = db_pool.getconn()
        cursor = conn.cursor()
        
        print("Creating detection_results table in PostgreSQL...")
        
        # Create detection_results table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS detection_results (
                id SERIAL PRIMARY KEY,
                image_name VARCHAR(255) NOT NULL,
                image_path TEXT NOT NULL,
                detection_timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                total_detections INTEGER DEFAULT 0,
                present_count INTEGER DEFAULT 0,
                missing_count INTEGER DEFAULT 0,
                image_resolution VARCHAR(50),
                yolo_image_size INTEGER,
                confidence_scores JSONB,
                detection_details JSONB,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        # Create indexes for better performance
        cursor.execute('''
            CREATE INDEX IF NOT EXISTS idx_detection_timestamp 
            ON detection_results(detection_timestamp DESC)
        ''')
        
        cursor.execute('''
            CREATE INDEX IF NOT EXISTS idx_image_name 
            ON detection_results(image_name)
        ''')
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS station_request_ids (
                client_request_id TEXT PRIMARY KEY,
                record_id INTEGER NOT NULL,
                created TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        conn.commit()
        
        # Return connection to pool
        db_pool.putconn(conn)
        
        print("✅ PostgreSQL database initialized successfully!")
        
    except Exception as e:
        logger.warning("PostgreSQL unavailable (%s). Falling back to SQLite.", safe_error(e))
        print("🔄 Falling back to SQLite database...")
        try:
            use_sqlite = True
            conn = sqlite3.connect(sqlite_db_path)
            cursor = conn.cursor()
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS detection_results (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    image_name TEXT NOT NULL,
                    image_path TEXT NOT NULL,
                    detection_timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    total_detections INTEGER DEFAULT 0,
                    present_count INTEGER DEFAULT 0,
                    missing_count INTEGER DEFAULT 0,
                    image_resolution TEXT,
                    yolo_image_size INTEGER,
                    confidence_scores TEXT,
                    detection_details TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            ''')
            cursor.execute('''
                CREATE INDEX IF NOT EXISTS idx_detection_timestamp 
                ON detection_results(detection_timestamp DESC)
            ''')
            cursor.execute('''
                CREATE INDEX IF NOT EXISTS idx_image_name 
                ON detection_results(image_name)
            ''')
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS station_request_ids (
                    client_request_id TEXT PRIMARY KEY,
                    record_id INTEGER NOT NULL,
                    created TEXT NOT NULL
                )
            ''')
            conn.commit()
            conn.close()
            print("✅ SQLite database initialized successfully!")
        except Exception as sqle:
            print(f"❌ Error initializing SQLite database: {sqle}")

def get_db_connection():
    """Get a connection from the pool or SQLite connection"""
    global db_pool, use_sqlite
    if use_sqlite:
        conn = sqlite3.connect(sqlite_db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn
    elif db_pool:
        return db_pool.getconn()
    else:
        raise Exception("Database pool not initialized")

def return_db_connection(conn):
    """Return a connection to the pool or close SQLite connection"""
    global db_pool, use_sqlite
    if conn:
        if use_sqlite:
            conn.close()
        elif db_pool:
            db_pool.putconn(conn)

def _reading_cursor(conn):
    """A cursor whose rows are read by column name in both databases."""
    return conn.cursor() if use_sqlite else conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)

def _recorded_at(value):
    """The local time of a record. SQLite keeps it as text in UTC."""
    if not isinstance(value, str):
        return value
    return datetime.fromisoformat(value).replace(tzinfo=timezone.utc).astimezone().replace(tzinfo=None)

def save_detection_to_db(image_name, image_path, detection_data, image_resolution, yolo_size):
    """Save detection results to the active database (PostgreSQL or SQLite)"""
    global use_sqlite
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        
        # Extract data
        total_detections = detection_data.get('total_detections', 0)
        present_count = detection_data.get('counts', {}).get('Present', 0)
        missing_count = detection_data.get('counts', {}).get('Missing', 0)
        
        # Store confidence scores and detection details as JSON
        detections = detection_data.get('detections', [])
        confidence_scores = [det.get('confidence', 0) for det in detections]
        
        if use_sqlite:
            cursor.execute('''
                INSERT INTO detection_results 
                (image_name, image_path, total_detections, present_count, missing_count, 
                 image_resolution, yolo_image_size, confidence_scores, detection_details)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                image_name,
                image_path,
                total_detections,
                present_count,
                missing_count,
                str(image_resolution),
                yolo_size,
                json.dumps(confidence_scores),
                json.dumps(detections)
            ))
            record_id = cursor.lastrowid
            conn.commit()
        else:
            cursor.execute('''
                INSERT INTO detection_results 
                (image_name, image_path, total_detections, present_count, missing_count, 
                 image_resolution, yolo_image_size, confidence_scores, detection_details)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                RETURNING id
            ''', (
                image_name,
                image_path,
                total_detections,
                present_count,
                missing_count,
                str(image_resolution),
                yolo_size,
                json.dumps(confidence_scores),
                json.dumps(detections)
            ))
            record_id = cursor.fetchone()[0]
            conn.commit()
        
        return_db_connection(conn)
        
        print(f"✅ Detection result saved to database with ID: {record_id}")
        return record_id
        
    except Exception as e:
        print(f"❌ Error saving to database: {e}")
        if 'conn' in locals():
            if not use_sqlite:
                conn.rollback()
            return_db_connection(conn)
        return None


def _relative_storage_ref(path):
    """Return an application-relative path. Never an absolute machine path."""
    try:
        relative = os.path.relpath(path, APP_ROOT)
    except (TypeError, ValueError):
        relative = os.path.basename(path or "")
    relative = relative.replace("\\", "/")
    if not relative or relative.startswith("../") or os.path.isabs(relative):
        return os.path.basename(path or "")
    return relative


def public_model_fields(model_path):
    """Fields safe to return to a browser. The loader keeps the absolute path."""
    ref = _relative_storage_ref(model_path)
    return {
        "model_ref": ref,
        "model_path": ref,
        "model_name": os.path.basename(model_path or ""),
        "model_version": "station",
    }


def public_tree(value):
    """Replace absolute paths in a JSON-ready value with application-relative ones."""
    if isinstance(value, dict):
        return {key: public_tree(item) for key, item in value.items()}
    if isinstance(value, list):
        return [public_tree(item) for item in value]
    if isinstance(value, str) and (value.startswith("/") or value.startswith("\\\\") or os.path.isabs(value)):
        return _relative_storage_ref(value)
    return value


def ensure_station_request_table(cursor):
    """Idempotency keys live beside detection_results. That table is not altered."""
    if use_sqlite:
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS station_request_ids (
                client_request_id TEXT PRIMARY KEY,
                record_id INTEGER NOT NULL,
                created TEXT NOT NULL
            )
            """
        )
    else:
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS station_request_ids (
                client_request_id TEXT PRIMARY KEY,
                record_id INTEGER NOT NULL,
                created TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )


def _station_request_row(cursor, request_id):
    if not request_id:
        return None
    if use_sqlite:
        cursor.execute(
            "SELECT record_id FROM station_request_ids WHERE client_request_id = ?",
            (request_id,),
        )
    else:
        cursor.execute(
            "SELECT record_id FROM station_request_ids WHERE client_request_id = %s",
            (request_id,),
        )
    row = cursor.fetchone()
    if not row:
        return None
    if hasattr(row, "keys"):
        return row["record_id"]
    return row[0]


def save_station_inspection(image_name, image_path, detection_data, image_resolution, yolo_size, client_request_id=None):
    """Insert one station history row. A repeated client request id returns the original id."""
    global use_sqlite
    conn = None
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        ensure_station_request_table(cursor)
        conn.commit()
        if use_sqlite:
            cursor.execute("BEGIN IMMEDIATE")
        existing = _station_request_row(cursor, client_request_id)
        if existing is not None:
            conn.commit()
            return_db_connection(conn)
            return existing, True

        total_detections = detection_data.get("total_detections", 0)
        present_count = detection_data.get("counts", {}).get("Present", 0)
        missing_count = detection_data.get("counts", {}).get("Missing", 0)
        detections = detection_data.get("detections", [])
        confidence_scores = [det.get("confidence", 0) for det in detections]
        if use_sqlite:
            cursor.execute(
                """
                INSERT INTO detection_results
                (image_name, image_path, total_detections, present_count, missing_count,
                 image_resolution, yolo_image_size, confidence_scores, detection_details)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    image_name,
                    image_path,
                    total_detections,
                    present_count,
                    missing_count,
                    str(image_resolution),
                    yolo_size,
                    json.dumps(confidence_scores),
                    json.dumps(detections),
                ),
            )
            record_id = cursor.lastrowid
            if client_request_id:
                cursor.execute(
                    "INSERT INTO station_request_ids (client_request_id, record_id, created) VALUES (?, ?, ?)",
                    (client_request_id, record_id, datetime.now().astimezone().isoformat(timespec="seconds")),
                )
        else:
            cursor.execute(
                """
                INSERT INTO detection_results
                (image_name, image_path, total_detections, present_count, missing_count,
                 image_resolution, yolo_image_size, confidence_scores, detection_details)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                RETURNING id
                """,
                (
                    image_name,
                    image_path,
                    total_detections,
                    present_count,
                    missing_count,
                    str(image_resolution),
                    yolo_size,
                    json.dumps(confidence_scores),
                    json.dumps(detections),
                ),
            )
            record_id = cursor.fetchone()[0]
            if client_request_id:
                cursor.execute(
                    "INSERT INTO station_request_ids (client_request_id, record_id) VALUES (%s, %s)",
                    (client_request_id, record_id),
                )
        conn.commit()
        return_db_connection(conn)
        print(f"✅ Detection result saved to database with ID: {record_id}")
        return record_id, False
    except Exception as exc:
        print(f"❌ Error saving to database: {exc}")
        if conn is not None:
            try:
                conn.rollback()
            except Exception:
                pass
            if client_request_id:
                try:
                    existing = _station_request_row(conn.cursor(), client_request_id)
                except Exception:
                    existing = None
                return_db_connection(conn)
                if existing is not None:
                    return existing, True
            else:
                return_db_connection(conn)
        return None, False


def _compact_checkpoints(checkpoint_results):
    compact = []
    for item in checkpoint_results or []:
        compact.append({
            "id": item.get("id"),
            "name": item.get("name"),
            "status": item.get("status"),
            "current_status": item.get("current_status"),
            "confidence": item.get("confidence"),
        })
    return compact


def persist_inspection_result(data, filename, model_path, camera_view, checkpoint_results,
                              detections, counts, verdict, processing_ms, source,
                              station_image_path, image_resolution="", yolo_size=0, image_ref=None):
    """Store one finished inspection on the session project, or on the station history.

    The process-wide editor lock is not the inspection target. A missing session
    project fails the save instead of writing the station database.
    """
    from project_mgmt.context import inspection_target
    from project_mgmt.results import insert_inspection
    from project_mgmt.storage import ProjectError

    target = inspection_target((data or {}).get("projectId"))
    request_id = str((data or {}).get("clientRequestId") or "").strip() or None
    present_count = int((counts or {}).get("Present") or 0)
    missing_count = int((counts or {}).get("Missing") or 0)
    scores = [item.get("confidence", 0) for item in (detections or [])]
    image_name = os.path.basename(filename or "")
    if not image_ref:
        image_ref = f"uploads/{image_name}" if image_name else ""
    model_name = os.path.basename(model_path or "")
    model_ref = _relative_storage_ref(model_path)

    if target is None:
        record_id, duplicate = save_station_inspection(
            image_name=image_name,
            image_path=station_image_path,
            detection_data={
                "counts": counts or {},
                "detections": detections or [],
                "total_detections": len(detections or []),
                "checkpoint_results": checkpoint_results or [],
                "camera_view": camera_view,
                "model_ref": model_ref,
                "mode": source,
            },
            image_resolution=str(image_resolution),
            yolo_size=yolo_size,
            client_request_id=request_id,
        )
        if record_id is None:
            raise ProjectError("Inspection result was not saved.", 500)
        return {
            "storage": "station",
            "project_id": None,
            "project_name": None,
            "inspection_id": None,
            "db_record_id": record_id,
            "duplicate": duplicate,
            **public_model_fields(model_path),
        }

    try:
        saved = insert_inspection(target["database"], {
            "project_id": target["projectId"],
            "project_name": target["name"],
            "image_name": image_name,
            "image_path": image_ref,
            "camera_view": camera_view,
            "model_name": model_name,
            "model_version": "station",
            "model_ref": model_ref,
            "checkpoint_ids": [item.get("id") for item in (checkpoint_results or []) if item.get("id") is not None],
            "detection_details": _compact_checkpoints(checkpoint_results),
            "confidence_scores": scores,
            "present_count": present_count,
            "missing_count": missing_count,
            "verdict": verdict,
            "processing_ms": processing_ms,
            "error": None,
            "client_request_id": request_id,
            "source": source,
        })
    except ProjectError:
        raise
    except Exception as exc:
        raise ProjectError("Inspection result was not saved.", 500) from exc
    saved["db_record_id"] = None
    saved.update(public_model_fields(model_path))
    return saved

# Initialize database when app starts
init_database()


def run_data_retention_cleanup():
    """Delete inspection records and media older than RETENTION_DAYS."""
    try:
        summary = cleanup_expired_records(
            get_db_connection,
            return_db_connection,
            use_sqlite,
            app.config.get('UPLOAD_FOLDER'),
        )
        if summary['deleted_records'] or summary['deleted_files']:
            print(
                f"🗑️ Data retention ({summary['retention_days']} days): "
                f"removed {summary['deleted_records']} DB rows, "
                f"{summary['deleted_files']} files"
            )
        else:
            print(f"✅ Data retention OK — keeping last {summary['retention_days']} days locally")
        if summary['errors']:
            print(f"⚠️ Retention cleanup warnings: {summary['errors']}")
        return summary
    except Exception as e:
        print(f"⚠️ Data retention cleanup skipped: {e}")
        return None


run_data_retention_cleanup()

ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'bmp', 'tiff', 'tif', 'webp'}
VIDEO_EXTENSIONS = {'mp4', 'avi', 'mov', 'mkv', 'wmv', 'm4v', 'webm'}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def allowed_video(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in VIDEO_EXTENSIONS

def get_inference_imgsz(weights_path, img_size=640, frame_shape=None):
    """Pick inference size — factory 4K photos need 1280+ for small bolts."""
    model_name = os.path.basename(weights_path).lower()
    if '1280' in model_name:
        return 1280
    if '832' in model_name:
        return 832
    if '640' in model_name and 'best' not in model_name:
        return 640
    # View-specific best weights + 4K factory frames
    if frame_shape is not None:
        h, w = frame_shape[:2]
        long_edge = max(h, w)
        if long_edge >= 3000:
            return max(int(img_size or 1280), 1536)
        if long_edge >= 1920:
            return max(int(img_size or 640), 1280)
    if any(tag in model_name for tag in ('lhs_best', 'rhs_best', 'top_best')):
        return max(int(img_size or 640), 1280)
    return max(int(img_size or 640), 640)

def run_yolo_detection(source, img_size, weights_path=FALLBACK_WEIGHTS, conf=0.10):
    """Run YOLO detection using ultralytics API. Returns (success, results_list_or_error_str)"""
    try:
        from ultralytics import YOLO
        import os as _os

        print(f"Loading model: {weights_path}")
        model = YOLO(weights_path)

        # ── Auto-detect imgsz from model filename to prevent resolution mismatch ──
        model_name = _os.path.basename(weights_path).lower()
        auto_imgsz = get_inference_imgsz(weights_path, img_size)
        print(f"Auto-detected imgsz={auto_imgsz} from model name '{model_name}'")

        try:
            import torch
            device = '0' if torch.cuda.is_available() else 'cpu'
        except Exception:
            device = 'cpu'

        print(f"Running inference on: {source} | imgsz={auto_imgsz} | device={device} | conf={conf}")

        results = model.predict(
            source=source,
            imgsz=auto_imgsz,
            device=device,
            conf=conf,
            iou=0.45,
            verbose=False
        )

        total_boxes = sum(len(r.boxes) for r in results)
        print(f"Inference complete. Total detections: {total_boxes}")
        return True, results

    except Exception as e:
        import traceback
        traceback.print_exc()
        return False, str(e)


def get_class_names(weights_path=FALLBACK_WEIGHTS):
    """Get class names from the YOLO model"""
    try:
        from ultralytics import YOLO
        model = YOLO(weights_path)
        class_names = model.names  # dict {0: 'Missing', 1: 'Present'}
        print(f"Class names from model: {class_names}")
        return class_names
    except Exception as e:
        print(f"Error reading class names from model: {e}")
        return {0: 'Missing', 1: 'Present'}


def parse_detection_results(results_folder, weights_path=FALLBACK_WEIGHTS, image_filename=None):
    """Parse YOLO detection results from saved label txt files"""
    detection_counts = {'Present': 0, 'Missing': 0}
    detections = []

    class_names = get_class_names(weights_path)
    print(f"Class names from model: {class_names}")

    try:
        labels_folder = os.path.join(results_folder, 'labels')
        print(f"Looking for labels in: {labels_folder}")

        if not os.path.exists(labels_folder):
            print("No labels folder found — no objects detected or save_txt not working")
            return detection_counts, detections

        # Prefer the label file matching the result image
        target_label_file = None
        if image_filename:
            base_name = os.path.splitext(image_filename)[0]
            target_label_file = base_name + '.txt'
            print(f"Looking for specific label file: {target_label_file}")

        label_files = [f for f in os.listdir(labels_folder) if f.endswith('.txt')]
        print(f"Found label files: {label_files}")

        if target_label_file and target_label_file in label_files:
            label_files_to_process = [target_label_file]
        elif label_files:
            label_files.sort(
                key=lambda x: os.path.getmtime(os.path.join(labels_folder, x)),
                reverse=True
            )
            label_files_to_process = [label_files[0]]
        else:
            print("No label files found — image may have zero detections")
            return detection_counts, detections

        for label_file in label_files_to_process:
            label_path = os.path.join(labels_folder, label_file)
            print(f"Processing label file: {label_path}")

            with open(label_path, 'r') as f:
                lines = f.readlines()

            print(f"Label file: {len(lines)} detections")

            for line in lines:
                parts = line.strip().split()
                if len(parts) >= 5:
                    class_id = int(parts[0])
                    # bbox is normalized: cx, cy, w, h
                    bbox = [float(x) for x in parts[1:5]]
                    confidence = float(parts[5]) if len(parts) > 5 else 1.0

                    status = class_names.get(class_id, 'Present' if class_id == 1 else 'Missing')
                    print(f"Detection: class_id={class_id} -> {status}, conf={confidence:.2f}")

                    if status in detection_counts:
                        detection_counts[status] += 1
                    else:
                        detection_counts[status] = 1

                    detections.append({
                        'class': status,
                        'class_id': class_id,
                        'class_name': class_names.get(class_id, f'class_{class_id}'),
                        'confidence': confidence,
                        'bbox': bbox   # [cx, cy, w, h] normalized 0-1
                    })

        print(f"Final detection counts: {detection_counts}")

    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"Error parsing results: {e}")

    return detection_counts, detections

@app.route('/')
def index():
    return redirect('/platform')


@app.route('/station')
def station_ui():
    return render_template('operator.html')


@app.route('/advanced')
def advanced_ui():
    return render_template('index.html')

@app.route('/capture_image', methods=['POST'])
def capture_image():
    """Capture image from camera with specified resolution"""
    try:
        data = request.get_json()
        resolution = data.get('resolution', '640')
        img_size = int(resolution)
        
        # Initialize camera
        cap = cv2.VideoCapture(0)
        
        # Set camera resolution (using single value for both width and height)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, img_size)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, img_size)
        
        # Capture frame
        ret, frame = cap.read()
        cap.release()
        
        if not ret:
            return jsonify({'success': False, 'error': 'Failed to capture image'})
        
        # Save captured image
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"captured_{timestamp}.jpg"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        cv2.imwrite(filepath, frame)
        
        # Convert to base64 for display
        _, buffer = cv2.imencode('.jpg', frame)
        img_base64 = base64.b64encode(buffer).decode('utf-8')
        
        return jsonify({
            'success': True,
            'image': img_base64,
            'filename': filename,
            'resolution': img_size
        })
        
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

def _downscale_bgr(img, max_edge=1920):
    """Shrink huge factory photos before preview and detection. YOLO letterboxes to ~1280 anyway."""
    if img is None:
        return img
    h, w = img.shape[:2]
    long_edge = max(h, w)
    if long_edge <= max_edge:
        return img
    scale = max_edge / float(long_edge)
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    return cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)


@app.route('/upload_image', methods=['POST'])
def upload_image():
    """Handle image upload"""
    try:
        if 'file' not in request.files:
            return jsonify({'success': False, 'error': 'No file uploaded'})
        
        file = request.files['file']
        if file.filename == '':
            return jsonify({'success': False, 'error': 'No file selected'})
            
        if file and allowed_file(file.filename):
            filename = secure_filename(file.filename)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"upload_{timestamp}_{filename}"
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)
            
            img = cv2.imread(filepath)
            if img is None:
                import numpy as np
                raw = np.fromfile(filepath, dtype=np.uint8)
                img = cv2.imdecode(raw, cv2.IMREAD_COLOR) if raw.size else None
            if img is None:
                return jsonify({'success': False, 'error': 'Could not read image file'})
            img = _downscale_bgr(img, 1920)
            jpg_name = os.path.splitext(filename)[0] + '.jpg'
            jpg_path = os.path.join(app.config['UPLOAD_FOLDER'], jpg_name)
            cv2.imwrite(jpg_path, img, [cv2.IMWRITE_JPEG_QUALITY, 85])
            if os.path.abspath(jpg_path) != os.path.abspath(filepath) and os.path.exists(filepath):
                try:
                    os.remove(filepath)
                except OSError:
                    pass
            _, buffer = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 80])
            img_base64 = base64.b64encode(buffer).decode('utf-8')
            
            return jsonify({
                'success': True,
                'image': img_base64,
                'filename': jpg_name,
                'resolution': img.shape[1]  # Return width as single value
            })
        else:
            return jsonify({'success': False, 'error': 'Invalid file type'})
            
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})


def _zbar_read(gray):
    found = []
    try:
        from pyzbar.pyzbar import ZBarSymbol, decode as zbar_decode
        symbols = [ZBarSymbol.QRCODE, ZBarSymbol.CODE128, ZBarSymbol.CODE39, ZBarSymbol.EAN13]
        for obj in zbar_decode(gray, symbols=symbols) or []:
            text = (obj.data or b"").decode("utf-8", errors="ignore").strip()
            if text:
                found.append({"text": text, "type": str(getattr(obj, "type", "CODE"))})
    except Exception as e:
        print(f"pyzbar skipped: {e}")
    return found


def _cv_read(bgr_or_gray):
    found = []
    try:
        det_cls = getattr(cv2, "barcode_BarcodeDetector", None)
        if det_cls is None and hasattr(cv2, "barcode"):
            det_cls = cv2.barcode.BarcodeDetector
        if det_cls:
            detector = det_cls()
            src = bgr_or_gray
            if len(src.shape) == 2:
                src = cv2.cvtColor(src, cv2.COLOR_GRAY2BGR)
            _ok, decoded_info, decoded_type, _pts = detector.detectAndDecode(src)
            infos = decoded_info if isinstance(decoded_info, (list, tuple)) else ([decoded_info] if decoded_info else [])
            types = decoded_type if isinstance(decoded_type, (list, tuple)) else ([decoded_type] if decoded_type else [])
            for i, text in enumerate(infos):
                t = (text or "").strip()
                if t:
                    kind = types[i] if i < len(types) else "BARCODE"
                    found.append({"text": t, "type": str(kind)})
    except Exception:
        pass
    try:
        gray = bgr_or_gray if len(bgr_or_gray.shape) == 2 else cv2.cvtColor(bgr_or_gray, cv2.COLOR_BGR2GRAY)
        val, _pts, _ = cv2.QRCodeDetector().detectAndDecode(gray)
        if val:
            found.append({"text": val.strip(), "type": "QRCODE"})
    except Exception:
        pass
    return found


def _barcode_variants(gray):
    h, w = gray.shape[:2]
    crops = [gray]
    if h > 40 and w > 40:
        crops.append(gray[int(h * 0.08):int(h * 0.92), int(w * 0.05):int(w * 0.95)])
        crops.append(gray[int(h * 0.18):int(h * 0.82), int(w * 0.12):int(w * 0.88)])
    out = []
    for crop in crops:
        if crop is None or crop.size == 0:
            continue
        clahe = cv2.createCLAHE(clipLimit=3.5, tileGridSize=(8, 8)).apply(crop)
        blur = cv2.GaussianBlur(clahe, (0, 0), 1.1)
        sharp = cv2.addWeighted(clahe, 1.7, blur, -0.7, 0)
        _, otsu = cv2.threshold(clahe, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        for im in (crop, clahe, sharp, otsu, cv2.bitwise_not(otsu)):
            for scale in (1.0, 1.6, 2.2):
                work = im if scale == 1.0 else cv2.resize(im, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
                out.append(work)
    return out


def _decode_barcodes(img):
    """Read 1D/2D codes from a BGR frame. Empty list if none."""
    if img is None or getattr(img, "size", 0) == 0:
        return []
    if len(img.shape) == 2:
        gray = img
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]
    seen = set()
    uniq = []
    def _add(rows):
        for row in rows or []:
            key = (row.get("text") or "").strip()
            if key and key not in seen:
                seen.add(key)
                uniq.append(row)
        return bool(uniq)
    if _add(_zbar_read(gray)) or _add(_cv_read(img)):
        return uniq
    for work in _barcode_variants(gray):
        if _add(_zbar_read(work)) or _add(_cv_read(work)):
            return uniq
    return uniq


@app.route('/barcode/decode', methods=['POST'])
def barcode_decode():
    """Decode a barcode/QR from the trigger camera frame."""
    try:
        import numpy as np
        f = request.files.get('file')
        if not f:
            return jsonify({'success': False, 'error': 'No image detected.'})
        raw = np.frombuffer(f.read(), dtype=np.uint8)
        img = cv2.imdecode(raw, cv2.IMREAD_COLOR) if raw.size else None
        if img is None:
            return jsonify({'success': False, 'error': 'No image detected.'})
        codes = _decode_barcodes(img)
        code = codes[0]['text'] if codes else ''
        return jsonify({
            'success': True,
            'code': code,
            'codes': codes,
            'found': bool(code),
        })
    except Exception as e:
        print(f"Barcode decode failed: {e}")
        return jsonify({'success': False, 'error': 'Unable to read barcode.'})

@app.route('/upload_video', methods=['POST'])
def upload_video():
    """Handle assembly line video upload."""
    try:
        if 'file' not in request.files:
            return jsonify({'success': False, 'error': 'No file uploaded'})
        file = request.files['file']
        if file.filename == '':
            return jsonify({'success': False, 'error': 'No file selected'})
        if not allowed_video(file.filename):
            return jsonify({'success': False, 'error': 'Invalid video type. Use MP4, AVI, MOV, MKV'})

        filename = secure_filename(file.filename)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"video_{timestamp}_{filename}"
        filepath = os.path.join(app.config['VIDEO_FOLDER'], filename)
        file.save(filepath)

        cap = cv2.VideoCapture(filepath)
        if not cap.isOpened():
            return jsonify({'success': False, 'error': 'Could not read video file'})
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        duration = total_frames / fps if fps > 0 else 0
        ret, frame = cap.read()
        cap.release()
        if not ret:
            return jsonify({'success': False, 'error': 'Video has no readable frames'})

        _, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        preview_b64 = base64.b64encode(buffer).decode('utf-8')

        return jsonify({
            'success': True,
            'filename': filename,
            'preview': preview_b64,
            'fps': round(fps, 2),
            'total_frames': total_frames,
            'duration_sec': round(duration, 1),
            'width': width,
            'height': height,
            'media_type': 'video',
        })
    except Exception as e:
        print(f"upload_video failed: {e}")
        return jsonify({'success': False, 'error': 'Unable to load video. Please use MP4 and retry.'})


@app.route('/inspect_video', methods=['POST'])
def inspect_uploaded_video():
    """Operator one-shot: save video then run YOLO frame inspection."""
    try:
        if 'file' not in request.files:
            return jsonify({'success': False, 'error': 'No video uploaded'})
        file = request.files['file']
        if not file or file.filename == '':
            return jsonify({'success': False, 'error': 'No video selected'})
        if not allowed_video(file.filename):
            return jsonify({'success': False, 'error': 'Invalid video type. Use MP4, AVI, MOV, MKV'})
        camera_view = request.form.get('camera_view', 'LHS') or 'LHS'
        try:
            frame_stride = max(1, int(request.form.get('frame_stride', 3) or 3))
        except (TypeError, ValueError):
            frame_stride = 3
        filename = secure_filename(file.filename)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"video_{timestamp}_{filename}"
        filepath = os.path.join(app.config['VIDEO_FOLDER'], filename)
        file.save(filepath)
        cap = cv2.VideoCapture(filepath)
        ok = cap.isOpened()
        cap.release()
        if not ok:
            return jsonify({'success': False, 'error': 'Could not read video file. Please use MP4.'})
        carried = {
            "username": session.get("username"),
            "role": session.get("role"),
            "active_project_id": session.get("active_project_id"),
            "active_project_name": session.get("active_project_name"),
        }
        with app.test_request_context(json={
            'filename': filename,
            'camera_view': camera_view,
            'model_path': 'auto',
            'frame_stride': frame_stride,
            'clientRequestId': request.form.get('clientRequestId'),
        }):
            for key, value in carried.items():
                if value:
                    session[key] = value
            return detect_video()
    except Exception as e:
        print(f"inspect_video failed: {e}")
        return jsonify({'success': False, 'error': 'Video inspection failed. Please retry or contact administrator.'})


@app.route('/detect_video', methods=['POST'])
def detect_video():
    """Process uploaded video frame-by-frame with YOLO part presence detection."""
    try:
        data = request.get_json() or {}
        filename = data.get('filename')
        camera_view = data.get('camera_view', 'LHS')
        img_size = int(data.get('resolution', 640))
        model_path = data.get('model_path')
        view_cfg = get_view_detection_config(camera_view)
        try:
            confidence = float(data.get('confidence', view_cfg.get('conf_default', 0.01)))
        except (TypeError, ValueError):
            confidence = view_cfg.get('conf_default', 0.01)
        frame_stride = max(1, int(data.get('frame_stride', 3)))

        model_path = select_station_model(camera_view, model_path, "view")
        if not filename:
            return jsonify({'success': False, 'error': 'No video filename'})
        filepath = os.path.join(app.config['VIDEO_FOLDER'], filename)
        if not os.path.exists(filepath):
            return jsonify({'success': False, 'error': 'Video not found'})

        from project_mgmt.context import inspection_target
        from project_mgmt.storage import ProjectError
        try:
            inspection_target(data.get("projectId"))
        except ProjectError as exc:
            return jsonify({'success': False, 'error': exc.message}), exc.status

        if not model_path or not os.path.isfile(model_path):
            return jsonify({'success': False, 'error': 'Inspection model not found. Please contact administrator.'})
        model, load_error = _video_detection_engine(model_path)
        if model is None:
            return jsonify({'success': False, 'error': load_error or 'Inspection model not found. Please contact administrator.'})

        cap = cv2.VideoCapture(filepath)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        auto_imgsz = get_inference_imgsz(model_path, img_size, (height, width))
        if total_frames > 0:
            frame_stride = max(frame_stride, int((total_frames + 89) // 90))

        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_name = f"detected_{ts}_{filename.rsplit('.', 1)[0]}.webm"
        out_path = os.path.join(app.config['RESULTS_VIDEO_FOLDER'], out_name)
        writer, out_name = _open_result_writer(out_path, max(float(fps), 1.0), (max(width, 1), max(height, 1)))
        out_path = os.path.join(app.config['RESULTS_VIDEO_FOLDER'], out_name)
        if writer is None or not writer.isOpened():
            cap.release()
            return jsonify({'success': False, 'error': 'Could not create result video. Please retry with MP4.'})

        import time
        started = time.perf_counter()
        frame_idx = 0
        processed = 0
        ok_frames = 0
        ng_frames = 0
        last_annotated = None
        best_frame_result = None
        max_present = -1
        out_size = (max(width, 1), max(height, 1))

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_idx % frame_stride == 0:
                annotated, cps, dets, counts, verdict, present, missing = inspect_frame_yolo(
                    frame, model, camera_view, conf=confidence, imgsz=auto_imgsz, single_scale=True)
                last_annotated = annotated
                processed += 1
                if verdict == "OK":
                    ok_frames += 1
                else:
                    ng_frames += 1
                if counts.get("Present", 0) > max_present:
                    max_present = counts["Present"]
                    best_frame_result = {
                        'checkpoint_results': cps,
                        'counts': counts,
                        'verdict': verdict,
                        'present_parts': present,
                        'missing_parts': missing,
                        'detections': dets,
                    }
            out_frame = last_annotated if last_annotated is not None else frame
            if out_frame.shape[1] != out_size[0] or out_frame.shape[0] != out_size[1]:
                out_frame = cv2.resize(out_frame, out_size, interpolation=cv2.INTER_AREA)
            writer.write(out_frame)
            frame_idx += 1

        cap.release()
        writer.release()

        preview_b64 = None
        if last_annotated is not None:
            _, buf = cv2.imencode('.jpg', last_annotated, [cv2.IMWRITE_JPEG_QUALITY, 85])
            preview_b64 = base64.b64encode(buf).decode('utf-8')

        summary = best_frame_result or {}
        counts = summary.get('counts', {}) or {}
        counts = {str(k): int(v) for k, v in counts.items()}
        verdict = summary.get('verdict', 'OK')
        try:
            stored = persist_inspection_result(
                data, filename, model_path, camera_view,
                summary.get('checkpoint_results', []),
                summary.get('detections', []),
                counts, verdict, int((time.perf_counter() - started) * 1000),
                "detect_video", filepath,
                image_resolution=f"{width}x{height}",
                yolo_size=auto_imgsz,
                image_ref=_relative_storage_ref(filepath),
            )
        except ProjectError as exc:
            return jsonify({'success': False, 'error': exc.message, 'verdict': verdict}), exc.status
        return jsonify({
            'success': True,
            'media_type': 'video',
            'output_video': out_name,
            'download_url': f'/view_video/{out_name}',
            'preview_url': f'/view_video/{out_name}',
            'preview_image': preview_b64,
            'total_frames': int(total_frames),
            'processed_frames': int(processed),
            'frame_stride': int(frame_stride),
            'ok_frames': int(ok_frames),
            'ng_frames': int(ng_frames),
            'duration_sec': round(total_frames / fps, 1) if fps else 0,
            'camera_view': camera_view,
            'counts': counts,
            'verdict': verdict,
            'checkpoint_results': summary.get('checkpoint_results', []),
            'present_parts': summary.get('present_parts', []),
            'missing_parts': summary.get('missing_parts', []),
            'total_detections': len(summary.get('detections', [])),
            'storage': stored.get('storage'),
            'project_id': stored.get('project_id'),
            'project_name': stored.get('project_name'),
            'inspection_id': stored.get('inspection_id'),
            'db_record_id': stored.get('db_record_id'),
            'duplicate': bool(stored.get('duplicate')),
            'model_ref': stored.get('model_ref'),
            'model_path': stored.get('model_ref'),
            'model_name': stored.get('model_name'),
            'model_version': stored.get('model_version'),
        })
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'success': False, 'error': 'Video inspection failed. Please retry or contact administrator.'})


@app.route('/download_video/<filename>')
def download_video(filename):
    """Download annotated output video."""
    try:
        safe = secure_filename(filename)
        path = os.path.join(app.config['RESULTS_VIDEO_FOLDER'], safe)
        if not os.path.exists(path):
            return jsonify({'success': False, 'error': 'Video not found'}), 404
        return send_file(path, as_attachment=True, download_name=safe)
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/view_video/<filename>')
def view_video(filename):
    """Stream annotated video for in-browser playback."""
    try:
        safe = secure_filename(filename)
        path = os.path.join(app.config['RESULTS_VIDEO_FOLDER'], safe)
        if not os.path.exists(path):
            return jsonify({'success': False, 'error': 'Video not found'}), 404
        mime = 'video/webm' if safe.lower().endswith('.webm') else 'video/mp4'
        return send_file(path, mimetype=mime, as_attachment=False)
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/get_available_models')
def get_available_models():
    """Dynamically discover available YOLO .pt weight files"""
    try:
        models = [
            {"name": name, "path": name, "model_ref": name, "model_version": "station"}
            for name, path in STATION_MODEL_FILES
            if path and os.path.isfile(path)
        ]
        return jsonify({'success': True, 'models': models})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

# Weight paths are set from app_config at import. Files stay in the model directory.

BASE_CHASSIS_CHECKPOINTS = {
    "LHS": [
        {"id": 1, "acpd": 1, "name": "Handle bar LHS bolt presence", "status": "Common", "roi": [0.778, 0.381]},
        {"id": 2, "acpd": 2, "name": "Caliper bolt presence", "status": "Part NA", "roi": [0.12, 0.70]},
        {"id": 3, "acpd": 3, "name": "Front wheel bolt presence", "status": "Part NA", "roi": [0.15, 0.80]},
        {"id": 4, "acpd": 4, "name": "Front wheel assembly area", "status": "Part NA", "roi": [0.18, 0.90]},
        {"id": 5, "acpd": 5, "name": "Rear brake clamp bolt presence", "status": "Common", "roi": [0.078, 0.691]},
        {"id": 6, "acpd": 6, "name": "Side stand sensor plug mounting presence", "status": "Common", "roi": [0.531, 0.697]},
        {"id": 7, "acpd": 7, "name": "Rear brake cable clamp presence", "status": "Common", "roi": [0.779, 0.738]},
        {"id": 8, "acpd": 8, "name": "Presence of the stand spring", "status": "Common", "roi": [0.134, 0.784]},
        {"id": 9, "acpd": 9, "name": "Orientation of the stand spring", "status": "Common", "roi": [0.913, 0.784]},
        {"id": 10, "acpd": 10, "name": "Rear brake cable not passing through U clip", "status": "Common", "roi": [0.229, 0.841]},
        {"id": 11, "acpd": 11, "name": "Center stand - Pivot nut LHS presence", "status": "Common", "roi": [0.622, 0.842]},
        {"id": 12, "acpd": 12, "name": "Step pillion bolt - LH presence", "status": "Common", "roi": [0.877, 0.888]},
        {"id": 13, "acpd": 13, "name": "Rear Cushion bracket bolt 1 presence", "status": "Common", "roi": [0.805, 0.954]},
        {"id": 14, "acpd": 14, "name": "Rear Cushion bracket bolt 2 presence", "status": "Common", "roi": [0.784, 0.958]}
    ],
    "TOP": [
        {"id": 15, "acpd": 1, "name": "Center frame area", "status": "Part NA", "roi": [0.20, 0.50]},
        {"id": 16, "acpd": 2, "name": "Battery box bolt presence", "status": "Common", "roi": [0.147, 0.265]},
        {"id": 17, "acpd": 3, "name": "Motor cover top screw presence", "status": "Common", "roi": [0.416, 0.381]},
        {"id": 18, "acpd": 4, "name": "Motor cover top bolt presence", "status": "Common", "roi": [0.128, 0.403]},
        {"id": 19, "acpd": 5, "name": "Battery box rear mounting", "status": "Part NA", "roi": [0.482, 0.516]}
    ],
    "RHS": [
        {"id": 20, "acpd": 1, "name": "Handle bar RHS bolt presence", "status": "Common", "roi": [0.676, 0.286]},
        {"id": 21, "acpd": 2, "name": "Inspection of earth bolt presence", "status": "Common", "roi": [0.207, 0.396]},
        {"id": 22, "acpd": 3, "name": "Earth bolt cable presence", "status": "Common", "roi": [0.452, 0.739]},
        {"id": 23, "acpd": 4, "name": "Main stand spring orientation -RH Side", "status": "Common", "roi": [0.551, 0.759]},
        {"id": 24, "acpd": 5, "name": "Main stand spring - Pivot presence", "status": "Common", "roi": [0.221, 0.763]},
        {"id": 25, "acpd": 6, "name": "Inspection of TCU fixed the correct side facing out side", "status": "Common", "roi": [0.171, 0.784]},
        {"id": 26, "acpd": 7, "name": "TCU mounting plate area", "status": "Part NA", "roi": [0.55, 0.60]},
        {"id": 27, "acpd": 8, "name": "Rear axle nut presence", "status": "Part NA", "roi": [0.78, 0.80]},
        {"id": 28, "acpd": 9, "name": "Presence of tail light bolt", "status": "Common", "roi": [0.057, 0.800]},
        {"id": 29, "acpd": 10, "name": "Inspection of the tail light booting is clamped on its position", "status": "Common", "roi": [0.421, 0.850]}
    ]
}

def load_calibrated_checkpoints():
    import copy
    calibrate_all_views()
    return apply_calibration_to_checkpoints(copy.deepcopy(BASE_CHASSIS_CHECKPOINTS))

# Apply ROI positions learned from training labels (anchored to RFQ defaults)
try:
    calibrate_all_views()
    CHASSIS_CHECKPOINTS = load_calibrated_checkpoints()
    print("✅ Checkpoint ROIs calibrated from training data")
except Exception as e:
    CHASSIS_CHECKPOINTS = BASE_CHASSIS_CHECKPOINTS
    print(f"⚠️ Checkpoint calibration skipped: {e}")

MATCH_THRESHOLD = 0.35  # fallback; per-view overrides in get_view_detection_config


def normalize_detection_class(class_names, class_id):
    """Map YOLO class id to Present/Missing; supports present/absent/missing labels."""
    raw = class_names.get(class_id, class_names.get(str(class_id), ''))
    if isinstance(raw, str):
        name = raw.strip().lower()
        if name in ('missing', 'absent', 'ng'):
            return 'Missing'
        if name:
            # present, ok, or any new-part label (bolt_cover, etc.) counts as detected
            return 'Present'
    if len(class_names) == 1:
        return 'Present'
    return 'Present'


def nearest_checkpoint_name(cx, cy, camera_view):
    """Return the name of the closest checkpoint to a detection centroid."""
    best_name = "Part detected"
    best_dist = float('inf')
    for cp in CHASSIS_CHECKPOINTS.get(camera_view, []):
        if cp["status"] != "Common":
            continue
        rx, ry = cp["roi"]
        dist = ((cx - rx) ** 2 + (cy - ry) ** 2) ** 0.5
        if dist < best_dist:
            best_dist = dist
            best_name = cp["name"]
    return best_name


def map_detections_to_checkpoints(detections, camera_view, threshold=MATCH_THRESHOLD,
                                 loose_threshold=None):
    import math
    import copy
    view_checkpoints = CHASSIS_CHECKPOINTS.get(camera_view, [])
    results = copy.deepcopy(view_checkpoints)

    for cp in results:
        if cp["status"] == "Common":
            cp["current_status"] = "Not Detected"
            cp["bbox"] = None
        else:
            cp["current_status"] = "Part NA"
            cp["bbox"] = None

    if not detections:
        return results

    pairs = []
    for cp_idx, cp in enumerate(results):
        if cp["status"] != "Common":
            continue
        rx, ry = cp["roi"]
        for det_idx, det in enumerate(detections):
            bbox = det.get('bbox', [])
            if len(bbox) < 4:
                continue
            cx, cy = bbox[0], bbox[1]
            dist = math.hypot(cx - rx, cy - ry)
            pairs.append((dist, cp_idx, det_idx))

    pairs.sort(key=lambda x: x[0])

    matched_cps = set()
    matched_dets = set()

    for dist, cp_idx, det_idx in pairs:
        if dist > threshold or cp_idx in matched_cps or det_idx in matched_dets:
            continue

        matched_cps.add(cp_idx)
        matched_dets.add(det_idx)

        cp = results[cp_idx]
        best_det = detections[det_idx]
        cls_name = best_det.get('class', 'Present')

        # Use YOLO's native box — do not snap to calibrated ROI center/size
        cp["bbox"] = list(best_det["bbox"][:4])
        cp["confidence"] = best_det.get("confidence", 0)
        best_det["checkpoint_id"] = cp["id"]
        best_det["checkpoint_name"] = cp["name"]
        if cls_name == 'Missing':
            cp["current_status"] = "Missing"
        else:
            cp["current_status"] = "Present"

    # Second pass: match leftover detections to unmatched checkpoints (wider radius)
    loose = loose_threshold if loose_threshold is not None else min(threshold + 0.05, 0.20)
    for det_idx, det in enumerate(detections):
        if det_idx in matched_dets:
            continue
        bbox = det.get('bbox', [])
        if len(bbox) < 4:
            continue
        cx, cy = bbox[0], bbox[1]
        best_cp_idx = None
        best_dist = float('inf')
        for cp_idx, cp in enumerate(results):
            if cp["status"] != "Common" or cp_idx in matched_cps:
                continue
            rx, ry = cp["roi"]
            dist = math.hypot(cx - rx, cy - ry)
            if dist < best_dist:
                best_dist = dist
                best_cp_idx = cp_idx
        if best_cp_idx is not None and best_dist < loose:
            matched_cps.add(best_cp_idx)
            matched_dets.add(det_idx)
            cp = results[best_cp_idx]
            cp["bbox"] = list(det["bbox"][:4])
            cp["confidence"] = det.get("confidence", 0)
            det["checkpoint_id"] = cp["id"]
            det["checkpoint_name"] = cp["name"]
            cp["current_status"] = "Present" if det.get('class') != 'Missing' else "Missing"

    return results


VIEW_INSPECTION_ZONES = {
    # Valid region on frame — excludes ceiling, floor strip, factory background
    "LHS": {"cx_min": 0.04, "cx_max": 0.97, "cy_min": 0.24, "cy_max": 0.97, "min_conf": 0.012},
    "TOP": {"cx_min": 0.04, "cx_max": 0.85, "cy_min": 0.16, "cy_max": 0.75, "min_conf": 0.008},
    "RHS": {"cx_min": 0.03, "cx_max": 0.78, "cy_min": 0.24, "cy_max": 0.85, "min_conf": 0.025},
}

# Wheel hub only — tight boxes so frame bolts are never dropped
VIEW_EXCLUDE_ZONES = {
    "LHS": [
        {"cx_min": 0.06, "cx_max": 0.14, "cy_min": 0.56, "cy_max": 0.66},
    ],
    "RHS": [
        {"cx_min": 0.10, "cx_max": 0.20, "cy_min": 0.50, "cy_max": 0.62},
    ],
    "TOP": [],
}

# Per-view bolt size limits from training-label medians
BOLT_BOX_LIMITS_BY_VIEW = {
    "LHS": {"w_min": 0.005, "w_max": 0.080, "h_min": 0.005, "h_max": 0.120, "area_max": 0.010},
    "TOP": {"w_min": 0.003, "w_max": 0.050, "h_min": 0.003, "h_max": 0.050, "area_max": 0.005},
    "RHS": {"w_min": 0.006, "w_max": 0.055, "h_min": 0.006, "h_max": 0.095, "area_max": 0.005},
}

# Training-label bolt sizes (datasets/lhs median ~0.036 x 0.054)
BOLT_BOX_LIMITS = {
    "w_min": 0.006, "w_max": 0.080,
    "h_min": 0.006, "h_max": 0.120,
    "area_max": 0.008,
}


def filter_bolt_sized_detections(detections, camera_view=None):
    """Keep only detections sized like training bolt/nut annotations."""
    lim = BOLT_BOX_LIMITS_BY_VIEW.get(camera_view, BOLT_BOX_LIMITS)
    kept = []
    for det in detections:
        bbox = det.get("bbox", [])
        if len(bbox) < 4:
            continue
        w_n, h_n = bbox[2], bbox[3]
        area = w_n * h_n
        if (lim["w_min"] <= w_n <= lim["w_max"]
                and lim["h_min"] <= h_n <= lim["h_max"]
                and area <= lim["area_max"]):
            kept.append(det)
    return kept


def filter_detections_in_zone(detections, camera_view):
    """Remove detections outside the scooter inspection zone or below min confidence."""
    zone = VIEW_INSPECTION_ZONES.get(camera_view, VIEW_INSPECTION_ZONES["LHS"])
    min_conf = zone.get("min_conf", 0.02)
    filtered = []
    for det in detections:
        if det.get("confidence", 0) < min_conf:
            continue
        bbox = det.get("bbox", [])
        if len(bbox) < 4:
            continue
        cx, cy = bbox[0], bbox[1]
        if (zone["cx_min"] <= cx <= zone["cx_max"] and
                zone["cy_min"] <= cy <= zone["cy_max"]):
            filtered.append(det)
    return filtered


def filter_excluded_zones(detections, camera_view):
    """Drop detections on wheels/tires — not part of RFQ bolt checks."""
    zones = VIEW_EXCLUDE_ZONES.get(camera_view, [])
    if not zones:
        return detections
    kept = []
    for det in detections:
        cx, cy = det["bbox"][0], det["bbox"][1]
        if any(z["cx_min"] <= cx <= z["cx_max"] and z["cy_min"] <= cy <= z["cy_max"]
               for z in zones):
            continue
        kept.append(det)
    return kept


def detection_in_exclude_zone(det, camera_view):
    """True if detection centroid lies on wheel/tire (never an RFQ bolt)."""
    zones = VIEW_EXCLUDE_ZONES.get(camera_view, [])
    bbox = det.get("bbox", [])
    if len(bbox) < 2 or not zones:
        return False
    cx, cy = bbox[0], bbox[1]
    return any(
        z["cx_min"] <= cx <= z["cx_max"] and z["cy_min"] <= cy <= z["cy_max"]
        for z in zones
    )


def _xywh_to_xyxy(bbox):
    cx, cy, w, h = bbox[0], bbox[1], bbox[2], bbox[3]
    return cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2


def bbox_iou_xywh(a, b):
    ax1, ay1, ax2, ay2 = _xywh_to_xyxy(a)
    bx1, by1, bx2, by2 = _xywh_to_xyxy(b)
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def deduplicate_detections_nms(detections, iou_threshold=0.35):
    """Confidence-sorted NMS — keeps distinct bolts, merges true duplicates."""
    if len(detections) <= 1:
        return detections
    sorted_dets = sorted(detections, key=lambda d: d.get("confidence", 0), reverse=True)
    kept = []
    for det in sorted_dets:
        if all(bbox_iou_xywh(det["bbox"], k["bbox"]) < iou_threshold for k in kept):
            kept.append(det)
    return kept


def filter_quality_detections(detections, camera_view):
    """Drop likely false positives while keeping real low-conf bolts."""
    zone = VIEW_INSPECTION_ZONES.get(camera_view, VIEW_INSPECTION_ZONES["LHS"])
    cy_floor = zone.get("cy_max", 0.84)
    floor_conf = 0.045 if camera_view == "RHS" else 0.030 if camera_view == "TOP" else 0.032
    ar_max = 4.0 if camera_view == "RHS" else 5.0 if camera_view == "TOP" else 4.5
    kept = []
    for det in detections:
        cx, cy, w, h = det["bbox"][:4]
        conf = det.get("confidence", 0)
        ar = max(w, h) / max(min(w, h), 1e-6)
        area = w * h
        if cy > cy_floor - 0.02 and conf < floor_conf:
            continue
        if ar > ar_max:
            continue
        if area > 0.006 and conf < 0.028:
            continue
        if w > 0.065 or h > 0.10:
            continue
        kept.append(det)
    return kept


_ANALYZE_MODEL_CACHE = {}
_VIEW_RUNTIME_FACTORY = RuntimeFactory()
_ANALYZE_RUNTIME_FACTORY = RuntimeFactory()


class _DetectFilterEngine:
    """POST /detect keeps the full filter path. The cached engine is not modified."""

    def __init__(self, engine):
        self._engine = engine
        self.skip_bolt_filters = False

    def predict(self, *args, **kwargs):
        return self._engine.predict(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._engine, name)


def _view_detection_engine(model_path):
    """Load a view weight through the runtime factory and force the historical /detect filters."""
    runtime, failure = _VIEW_RUNTIME_FACTORY.resolve(
        "yolo_style",
        model_path,
        purpose="view",
        task="detection",
        model_version="station",
    )
    if failure is not None or runtime is None:
        return None, getattr(failure, "error", None) or "Model loading failed."
    engine = getattr(runtime, "_engine", None)
    if engine is None:
        return None, "Model loading failed."
    return _DetectFilterEngine(engine), None


def _analyze_detection_engine(model_path):
    """Load the analyze weight through its own factory. The cached engine keeps its filter flag."""
    runtime, failure = _ANALYZE_RUNTIME_FACTORY.resolve(
        "yolo_style",
        model_path,
        purpose="analyze",
        task="detection",
        model_version="station",
    )
    if failure is not None or runtime is None:
        return None, getattr(failure, "error", None) or "Model loading failed."
    engine = getattr(runtime, "_engine", None)
    if engine is None:
        return None, "Model loading failed."
    return engine, None


def _video_detection_engine(model_path):
    """Load one view weight for a video request. The cached engine keeps its filter flag."""
    runtime, failure = _VIEW_RUNTIME_FACTORY.resolve(
        "yolo_style",
        model_path,
        purpose="view",
        task="detection",
        model_version="station",
    )
    if failure is not None or runtime is None:
        return None, getattr(failure, "error", None) or "Model loading failed."
    engine = getattr(runtime, "_engine", None)
    if engine is None:
        return None, "Model loading failed."
    return engine, None


def _station_view_engine(model_path):
    """Load one view weight through the shared view factory. The cached engine keeps its filter flag."""
    runtime, failure = _VIEW_RUNTIME_FACTORY.resolve(
        "yolo_style",
        model_path,
        purpose="view",
        task="detection",
        model_version="station",
    )
    if failure is not None or runtime is None:
        return None, getattr(failure, "error", None) or "Model loading failed."
    engine = getattr(runtime, "_engine", None)
    if engine is None:
        return None, "Model loading failed."
    return engine, None


def _checkpoint_is_yolov5(weights_path):
    try:
        import torch
        ckpt = torch.load(weights_path, map_location="cpu", weights_only=False)
        model = ckpt.get("model") if isinstance(ckpt, dict) else None
        return type(model).__module__.startswith("models.yolo")
    except Exception:
        return False


class YoloV5Adapter:
    """Run this repo's YOLOv5 checkpoints (e.g. ws/best0-3.pt) with the same .predict() shape as Ultralytics."""

    def __init__(self, weights_path):
        import torch
        from models.common import AutoShape, DetectMultiBackend
        from utils.torch_utils import select_device
        device = select_device("0" if torch.cuda.is_available() else "cpu")
        backend = DetectMultiBackend(weights_path, device=device)
        self.engine = AutoShape(backend, verbose=False)
        self.skip_bolt_filters = True
        names = backend.names
        if isinstance(names, dict):
            self.names = {int(k): v for k, v in names.items()}
        else:
            self.names = {i: n for i, n in enumerate(names)}

    def predict(self, source, imgsz=640, device="cpu", conf=0.25, iou=0.45, verbose=False, max_det=80):
        import torch
        self.engine.conf = float(conf)
        self.engine.iou = float(iou)
        self.engine.max_det = int(max_det)
        rgb = source[:, :, ::-1] if source.ndim == 3 else source
        out = self.engine(rgb, size=int(imgsz))
        if not out.pred or out.pred[0] is None or len(out.pred[0]) == 0:
            class _Empty:
                names = self.names
                boxes = None
            return [_Empty()]
        xywhn = out.xywhn[0].detach().float().cpu()
        pred = out.pred[0].detach().float().cpu()
        class _Boxes:
            def __init__(self, xywhn, cls, conf):
                self.xywhn = xywhn
                self.cls = cls
                self.conf = conf
            def __len__(self):
                return int(self.cls.shape[0])
        boxes = _Boxes(xywhn, pred[:, 5], pred[:, 4])
        class _Result:
            pass
        res = _Result()
        res.names = self.names
        res.boxes = boxes
        return [res]


def _ensure_fuse_verbose_compat():
    """Ultralytics AutoBackend calls fuse(verbose=...); this repo's YOLOv5 BaseModel.fuse() does not."""
    try:
        from models.yolo import BaseModel as Y5Base
        orig = Y5Base.fuse
        if getattr(orig, "_careyu_verbose_patched", False):
            return
        def fuse(self, verbose=True):
            return orig(self)
        fuse._careyu_verbose_patched = True
        Y5Base.fuse = fuse
    except Exception:
        pass


def load_detection_model(weights_path):
    """Ultralytics YOLO for v8/v11 weights; YOLOv5 adapter for best0-3.pt and other repo checkpoints."""
    path = os.path.abspath(weights_path)
    cached = _ANALYZE_MODEL_CACHE.get(path)
    if cached is not None:
        return cached
    _ensure_fuse_verbose_compat()
    if _checkpoint_is_yolov5(path):
        model = YoloV5Adapter(path)
    else:
        from ultralytics import YOLO
        try:
            model = YOLO(path)
        except TypeError as e:
            if "verbose" not in str(e):
                raise
            model = YoloV5Adapter(path)
    _ANALYZE_MODEL_CACHE[path] = model
    return model


def predict_yolo_multiscale(model, frame_bgr, conf, base_imgsz, device='cpu', iou=0.45, single_scale=False):
    """Run YOLO at one or two scales on 4K frames, merge with NMS."""
    h, w = frame_bgr.shape[:2]
    long_edge = max(h, w)
    sizes = {max(int(base_imgsz), 640)}
    if not single_scale:
        if long_edge >= 1920:
            sizes.add(1280)
        if long_edge >= 3000:
            sizes.add(1536)
    try:
        import torch
        if torch.cuda.is_available():
            device = '0'
    except Exception:
        pass
    all_dets = []
    for sz in sorted(sizes):
        results = model.predict(
            source=frame_bgr, imgsz=sz, device=device,
            conf=max(conf, 0.01), iou=iou, verbose=False, max_det=80)
        dets, _ = extract_yolo_detections(results[0])
        all_dets.extend(dets)
    return all_dets


def deduplicate_detections(detections, dist_threshold=0.04):
    """Merge overlapping/nearby YOLO boxes — keep highest-confidence detection per cluster."""
    if len(detections) <= 1:
        return detections

    sorted_dets = sorted(detections, key=lambda d: d.get("confidence", 0), reverse=True)
    kept = []
    for det in sorted_dets:
        cx, cy = det["bbox"][0], det["bbox"][1]
        is_duplicate = False
        for existing in kept:
            ex, ey = existing["bbox"][0], existing["bbox"][1]
            if ((cx - ex) ** 2 + (cy - ey) ** 2) ** 0.5 < dist_threshold:
                is_duplicate = True
                break
        if not is_duplicate:
            kept.append(det)
    return kept


def predict_adaptive_conf(model, source, conf, imgsz, device='cpu', iou=0.45):
    """Run YOLO predict; auto-lower confidence if zero detections (floor 0.02)."""
    conf_levels = []
    for c in [conf, max(conf / 2, 0.02), 0.02]:
        if c not in conf_levels:
            conf_levels.append(c)
    last_results = None
    used_conf = conf
    for c in conf_levels:
        last_results = model.predict(
            source=source, imgsz=imgsz, device=device, conf=c, iou=iou, verbose=False)
        if last_results[0].boxes is not None and len(last_results[0].boxes) > 0:
            used_conf = c
            break
    return last_results, used_conf


def _xyxy_from_bbox(bbox, img_w, img_h):
    """Convert YOLO xywhn (or pixel xywh/xyxy) to clipped integer xyxy on the image."""
    a, b, c, d = [float(v) for v in bbox[:4]]
    max_v = max(abs(a), abs(b), abs(c), abs(d))
    looks_pixel = max_v > 1.5
    looks_xyxy = c > a and d > b

    if looks_pixel and looks_xyxy:
        x1, y1, x2, y2 = a, b, c, d
    elif looks_pixel:
        x1, y1 = a - c / 2.0, b - d / 2.0
        x2, y2 = a + c / 2.0, b + d / 2.0
    else:
        # Normalized cx,cy,w,h — keep a minimum size so 4K bolts stay visible when the UI scales down
        min_w = 0.022
        min_h = 0.032
        cx, cy, w_n, h_n = a, b, max(c, min_w), max(d, min_h)
        x1 = (cx - w_n / 2.0) * img_w
        y1 = (cy - h_n / 2.0) * img_h
        x2 = (cx + w_n / 2.0) * img_w
        y2 = (cy + h_n / 2.0) * img_h

    x1 = int(round(max(0, min(x1, img_w - 1))))
    y1 = int(round(max(0, min(y1, img_h - 1))))
    x2 = int(round(max(0, min(x2, img_w - 1))))
    y2 = int(round(max(0, min(y2, img_h - 1))))
    if x2 <= x1:
        x2 = min(img_w - 1, x1 + max(8, int(img_w * 0.02)))
    if y2 <= y1:
        y2 = min(img_h - 1, y1 + max(8, int(img_h * 0.02)))
    return x1, y1, x2, y2


def draw_yolo_detection_box(image_bgr, det, img_w, img_h, label_index=0):
    """Draw one detection using the model's native normalized bbox."""
    bbox = det.get("bbox")
    if not bbox or len(bbox) < 4:
        return

    x1, y1, x2, y2 = _xyxy_from_bbox(bbox, img_w, img_h)

    is_missing = det.get("class") == "Missing"
    color = (0, 0, 255) if is_missing else (0, 220, 0)
    raw_name = (det.get("class_name") or "").strip().lower()
    status_word = raw_name if raw_name in ("present", "absent", "missing") else ("absent" if is_missing else "present")
    cp_id = det.get("checkpoint_id")
    conf = det.get("confidence", 0)
    if cp_id is not None:
        label = f"{status_word} #{cp_id}"
    elif conf >= 0.06:
        label = f"{status_word}"
    else:
        return

    edge = max(2, int(round(min(img_w, img_h) / 480)))
    cv2.rectangle(image_bgr, (x1, y1), (x2, y2), (255, 255, 255), max(1, edge))
    cv2.rectangle(image_bgr, (x1, y1), (x2, y2), color, edge)
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.7 if min(img_w, img_h) >= 1800 else 0.45
    thickness = max(1, edge // 2)
    (text_w, text_h), _ = cv2.getTextSize(label, font, font_scale, thickness)
    label_offset = (label_index % 4) * (text_h + 4)
    text_x = min(x2 + 4, img_w - text_w - 2)
    if text_x + text_w + 4 > img_w:
        text_x = max(0, x1 - text_w - 4)
    text_y = max(y1 - 4 - label_offset, text_h + 4)
    cv2.rectangle(image_bgr, (text_x, text_y - text_h - 2),
                  (min(text_x + text_w + 4, img_w), text_y + 2), color, -1)
    cv2.putText(image_bgr, label, (text_x + 2, text_y),
                font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)


def draw_detection_boxes(image_bgr, detections, camera_view, img_w, img_h):
    """Draw all YOLO detections at their native model coordinates."""
    for i, det in enumerate(detections):
        draw_yolo_detection_box(image_bgr, det, img_w, img_h, i)


def draw_checkpoint_box(image_bgr, cp, img_w, img_h, label_index=0):
    """Draw tight annotation-sized box on the nut/bolt only."""
    status = cp["current_status"]
    bbox = cp.get("bbox")
    if not bbox or status not in ("Present", "Missing"):
        return

    if len(bbox) >= 4:
        x1, y1, x2, y2 = _xyxy_from_bbox(bbox, img_w, img_h)
        cx_px = (x1 + x2) // 2
        cy_px = (y1 + y2) // 2
    else:
        cx, cy = float(bbox[0]), float(bbox[1])
        w_n, h_n = cp.get("bolt_wh", [0.036, 0.054])
        x1, y1, x2, y2 = _xyxy_from_bbox([cx, cy, w_n, h_n], img_w, img_h)
        cx_px, cy_px = int(cx * img_w), int(cy * img_h)

    if status == "Present":
        color = (0, 255, 0)
        prefix = "OK"
    else:
        color = (0, 0, 255)
        prefix = "NG"

    label = f"{prefix} #{cp['id']}"

    edge = max(2, int(round(min(img_w, img_h) / 480)))
    cv2.rectangle(image_bgr, (x1, y1), (x2, y2), (255, 255, 255), max(1, edge))
    cv2.rectangle(image_bgr, (x1, y1), (x2, y2), color, edge)
    cv2.circle(image_bgr, (cx_px, cy_px), max(2, edge), color, -1)

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.55 if min(img_w, img_h) >= 1800 else 0.45
    thickness = 1
    (text_w, text_h), _ = cv2.getTextSize(label, font, font_scale, thickness)
    label_offset = (label_index % 4) * (text_h + 4)
    text_x = min(x2 + 4, img_w - text_w - 2)
    if text_x + text_w + 4 > img_w:
        text_x = max(0, x1 - text_w - 4)
    text_y = max(y1 - 4 - label_offset, text_h + 4)
    cv2.rectangle(image_bgr, (text_x, text_y - text_h - 2),
                  (min(text_x + text_w + 4, img_w), text_y + 2), color, -1)
    cv2.putText(image_bgr, label, (text_x + 2, text_y),
                font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)


def build_inspection_summary(checkpoint_results):
    """Build present/missing part lists and overall OK/NG verdict."""
    present_parts = []
    missing_parts = []
    not_detected_parts = []
    for cp in checkpoint_results:
        if cp["status"] != "Common":
            continue
        entry = {"id": cp["id"], "acpd": cp["acpd"], "name": cp["name"]}
        if cp["current_status"] == "Present":
            present_parts.append(entry)
        elif cp["current_status"] == "Missing":
            missing_parts.append(entry)
        elif cp["current_status"] == "Not Detected":
            not_detected_parts.append(entry)
    verdict = "OK" if not missing_parts else "NG"
    return present_parts, missing_parts, not_detected_parts, verdict


def extract_yolo_detections(yolo_result):
    """Parse ultralytics Result into detection dict list."""
    detections = []
    r = yolo_result
    class_names = r.names
    boxes = r.boxes
    if boxes is None or len(boxes) == 0:
        return detections, class_names
    xywhn = boxes.xywhn.cpu().numpy()
    cls_ids = boxes.cls.cpu().numpy().astype(int)
    confs = boxes.conf.cpu().numpy()
    for i in range(len(cls_ids)):
        class_id = int(cls_ids[i])
        detections.append({
            'class': normalize_detection_class(class_names, class_id),
            'class_id': class_id,
            'class_name': class_names.get(class_id, ''),
            'confidence': float(confs[i]),
            'bbox': xywhn[i].tolist(),
        })
    return detections, class_names


def inspect_frame_yolo(frame_bgr, model, camera_view, conf=0.01, imgsz=640, single_scale=False):
    """Pure YOLO inspection — multiscale on 4K, NMS + quality filter, native boxes."""
    try:
        import torch
        device = '0' if torch.cuda.is_available() else 'cpu'
    except Exception:
        device = 'cpu'

    view_cfg = get_view_detection_config(camera_view)
    iou_nms = view_cfg.get("iou_nms", 0.35)

    predict_iou = 0.50 if camera_view == "RHS" else 0.45
    raw_dets = predict_yolo_multiscale(
        model, frame_bgr, conf, imgsz, device=device, iou=predict_iou, single_scale=single_scale)
    if getattr(model, "skip_bolt_filters", False):
        detections = deduplicate_detections_nms(raw_dets, iou_threshold=iou_nms)
    else:
        detections = filter_detections_in_zone(raw_dets, camera_view)
        detections = filter_bolt_sized_detections(detections, camera_view)
        detections = filter_quality_detections(detections, camera_view)
        detections = deduplicate_detections_nms(detections, iou_threshold=iou_nms)

    checkpoint_results = map_detections_to_checkpoints(
        detections, camera_view,
        threshold=view_cfg.get("match_threshold", MATCH_THRESHOLD),
        loose_threshold=view_cfg.get("match_loose", 0.20))

    for cp in checkpoint_results:
        if cp["status"] == "Common":
            if cp["current_status"] == "Present":
                cp["reason"] = f"YOLO bolt detected (conf {cp.get('confidence', 0):.0%})."
            elif cp["current_status"] == "Missing":
                cp["reason"] = "YOLO flagged missing at this RFQ checkpoint."
            else:
                cp["reason"] = "No YOLO detection matched this checkpoint."
        else:
            cp["reason"] = "Excluded checkpoint."

    annotated = frame_bgr.copy()
    h_img, w_img = annotated.shape[:2]

    if view_cfg.get("display_matched_only"):
        display_dets = [d for d in detections if d.get("checkpoint_id") is not None]
    else:
        display_dets = [
            d for d in detections
            if d.get("checkpoint_id") is not None or d.get("confidence", 0) >= 0.06
        ]
    # Drop wheel-hub false positives only when unmatched to an RFQ checkpoint
    display_dets = [
        d for d in display_dets
        if d.get("checkpoint_id") is not None or not detection_in_exclude_zone(d, camera_view)
    ]
    if display_dets:
        draw_detection_boxes(annotated, display_dets, camera_view, w_img, h_img)
    else:
        cv2.putText(annotated, "No bolt detections at current confidence",
                    (20, h_img - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA)

    matched = sum(1 for cp in checkpoint_results if cp["current_status"] == "Present")
    missing = sum(1 for cp in checkpoint_results if cp["current_status"] == "Missing")
    verdict = "NG" if missing else "OK"
    banner_color = (0, 200, 0) if verdict == "OK" else (0, 0, 220)
    rfq_total = COMMON_COUNTS.get(camera_view, 11)
    banner_text = f"YOLO: {len(display_dets)} bolt(s) | RFQ matched: {matched}/{rfq_total}"
    cv2.rectangle(annotated, (10, 10), (min(w_img - 10, 520), 55), (0, 0, 0), -1)
    cv2.rectangle(annotated, (10, 10), (min(w_img - 10, 520), 55), banner_color, 2)
    cv2.putText(annotated, banner_text, (20, 42),
                cv2.FONT_HERSHEY_SIMPLEX, 0.85, banner_color, 2, cv2.LINE_AA)

    present_parts, missing_parts, not_detected_parts, _ = build_inspection_summary(checkpoint_results)
    counts = {
        'Present': len(display_dets),
        'Missing': missing,
        'Not Detected': sum(1 for cp in checkpoint_results if cp["current_status"] == "Not Detected"),
        'Part NA': sum(1 for cp in checkpoint_results if cp["current_status"] == "Part NA"),
        'RFQ Matched': matched,
    }
    return annotated, checkpoint_results, display_dets, counts, verdict, present_parts, missing_parts


def _overlay_named_parts(image_bgr, identified):
    """Draw part names on the result image (right-hand panel)."""
    if image_bgr is None or not identified:
        return image_bgr
    out = image_bgr
    h, w = out.shape[:2]
    y = 70
    scale = 0.55 if min(w, h) >= 1600 else 0.42
    for item in identified[:18]:
        name = str(item.get("name") or "part")[:48]
        src = str(item.get("source") or "")
        status = str(item.get("status") or "")
        line = f"{name}  [{src}] {status}"
        color = (0, 200, 0) if status.lower() in ("present", "ok", "detected", "match") else (0, 180, 255)
        if status.lower() in ("missing", "fail", "not detected", "not match"):
            color = (0, 0, 220)
        cv2.putText(out, line, (16, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(out, line, (16, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)
        y += int(22 if scale < 0.5 else 28)
    return out


def _draw_florence_named_boxes(image_bgr, detections):
    if image_bgr is None:
        return
    h, w = image_bgr.shape[:2]
    for det in detections or []:
        box = det.get("bbox") or []
        if len(box) < 4:
            continue
        x1, y1, x2, y2 = [int(v) for v in box[:4]]
        if max(abs(x2), abs(y2)) <= 2:
            continue
        cv2.rectangle(image_bgr, (x1, y1), (x2, y2), (255, 180, 0), max(2, w // 500))
        label = (det.get("label") or det.get("class_name") or "Florence")[:40]
        cv2.putText(image_bgr, "F2 " + label, (x1, max(16, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 180, 0), 2, cv2.LINE_AA)


@app.route('/analyze', methods=['POST'])
def analyze_image():
    """Upload-analysis workstation: offline YOLO (best0-3.pt) or hybrid YOLO+DINOv2+Florence-2."""
    try:
        data = request.get_json() or {}
        filename = data.get('filename')
        camera_view = data.get('camera_view', 'LHS')
        analyze_mode = (data.get('analyze_mode') or 'offline').strip().lower()
        if analyze_mode not in ('offline', 'hybrid'):
            analyze_mode = 'offline'
        if not filename:
            return jsonify({'success': False, 'error': 'No image detected.'})
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        if not os.path.exists(filepath):
            return jsonify({'success': False, 'error': 'File not found'})

        from project_mgmt.context import inspection_target
        from project_mgmt.storage import ProjectError
        try:
            inspection_target(data.get("projectId"))
        except ProjectError as exc:
            return jsonify({'success': False, 'error': exc.message}), exc.status

        model_path = select_station_model(camera_view, data.get('model_path'), "analyze")
        if not os.path.isfile(model_path):
            return jsonify({'success': False, 'error': 'Unable to load model. Please contact administrator.'})

        original = cv2.imread(filepath)
        if original is None:
            return jsonify({'success': False, 'error': 'No image detected.'})
        original = _downscale_bgr(original, 1920)

        global CHASSIS_CHECKPOINTS
        CHASSIS_CHECKPOINTS = load_calibrated_checkpoints()
        view_cfg = get_view_detection_config(camera_view)
        try:
            confidence = float(data.get('confidence', view_cfg.get('conf_default', 0.01)))
        except (TypeError, ValueError):
            confidence = view_cfg.get('conf_default', 0.01)

        import time
        t0 = time.perf_counter()
        model, load_error = _analyze_detection_engine(model_path)
        if model is None:
            return jsonify({'success': False, 'error': load_error or 'Unable to load model. Please contact administrator.'})
        auto_imgsz = 1280
        (annotated, checkpoint_results, detections,
         counts, verdict, present_parts, missing_parts) = inspect_frame_yolo(
            original, model, camera_view, conf=confidence, imgsz=auto_imgsz, single_scale=True)
        processing_ms = int((time.perf_counter() - t0) * 1000)
        print(f"Analyze inference {processing_ms} ms imgsz={auto_imgsz} {original.shape[1]}x{original.shape[0]}")

        tools_used = ['Offline model', os.path.basename(model_path)]
        identified = []
        for cp in checkpoint_results:
            if cp.get('status') != 'Common':
                continue
            identified.append({
                'name': cp.get('name'),
                'id': cp.get('id'),
                'status': cp.get('current_status'),
                'source': 'Offline model',
                'score': round(float(cp.get('confidence') or 0), 3),
            })

        florence_meta = None
        if analyze_mode == 'hybrid':
            try:
                from new_part.inspection import inspect_registered_parts, merge_into_yolo_results
                dino_rows = inspect_registered_parts(original, camera_view, data.get('model_name'), data.get('vin'))
                checkpoint_results, counts, annotated, extra_p, extra_m = merge_into_yolo_results(
                    checkpoint_results, dino_rows, counts, annotated)
                if extra_p:
                    present_parts = list(present_parts) + extra_p
                if extra_m:
                    missing_parts = list(missing_parts) + extra_m
                    verdict = 'NG'
                for row in dino_rows:
                    identified.append({
                        'name': row.get('name') or row.get('part_id'),
                        'id': row.get('id'),
                        'status': row.get('current_status'),
                        'source': 'Hybrid model (DINOv2)',
                        'score': round(float(row.get('similarity') or 0), 3),
                    })
                if dino_rows:
                    tools_used.append('Hybrid model (DINOv2)')
            except Exception as e:
                print(f"Hybrid DINOv2 skipped: {e}")
            try:
                from florence2 import get_service
                svc = get_service()
                fl = svc.run_test(
                    filepath, part_id=data.get('part_id') or 'new_part_001',
                    camera_view=camera_view, show_boxes=True, compare_existing=False,
                    image_id=os.path.splitext(filename)[0],
                )
                fl_dets = fl.get('detections') or []
                _draw_florence_named_boxes(annotated, fl_dets)
                for det in fl_dets[:20]:
                    identified.append({
                        'name': det.get('label') or 'region',
                        'id': None,
                        'status': 'Detected',
                        'source': 'Hybrid model (Florence)',
                        'score': round(float(det.get('score') or det.get('confidence') or 0), 3),
                    })
                florence_meta = {
                    'caption': fl.get('caption'),
                    'model': fl.get('model_id') or 'Hybrid Florence',
                    'device': fl.get('device'),
                }
                tools_used.append('Hybrid model (Florence)')
            except Exception as e:
                print(f"Hybrid Florence-2 skipped: {e}")
                florence_meta = {'error': 'Florence-2 unavailable on this run.'}

        _overlay_named_parts(annotated, identified)
        ok, buf = cv2.imencode('.jpg', annotated, [cv2.IMWRITE_JPEG_QUALITY, 82])
        if not ok:
            return jsonify({'success': False, 'error': 'Failed to encode annotated image'})

        from project_mgmt.storage import ProjectError
        try:
            stored = persist_inspection_result(
                data, filename, model_path, camera_view, checkpoint_results, detections,
                counts, verdict, processing_ms, "analyze", filepath,
                image_resolution=f"{original.shape[1]}x{original.shape[0]}",
                yolo_size=auto_imgsz,
            )
        except ProjectError as exc:
            return jsonify({'success': False, 'error': exc.message, 'verdict': verdict}), exc.status

        return jsonify({
            'success': True,
            'analyze_mode': analyze_mode,
            'display_mode': 'Hybrid model' if analyze_mode == 'hybrid' else 'Offline model',
            **public_model_fields(model_path),
            'tools_used': tools_used,
            'detected_image': base64.b64encode(buf).decode('utf-8'),
            'identified_parts': identified,
            'checkpoint_results': checkpoint_results,
            'detections': detections,
            'counts': counts,
            'verdict': verdict,
            'present_parts': present_parts,
            'missing_parts': missing_parts,
            'florence': florence_meta,
            'camera_view': camera_view,
            'filename': filename,
            'storage': stored.get('storage'),
            'project_id': stored.get('project_id'),
            'project_name': stored.get('project_name'),
            'inspection_id': stored.get('inspection_id'),
            'db_record_id': stored.get('db_record_id'),
            'duplicate': bool(stored.get('duplicate')),
        })
    except Exception as e:
        print(f"Analyze failed: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({'success': False, 'error': 'Inspection failed. Please retry or contact administrator.'})


def _dfine_request_frame(data):
    """Read one uploaded still for the separate D-FINE routes."""
    filename = (data or {}).get('filename')
    camera_view = (data or {}).get('camera_view', 'LHS')
    if not filename:
        return None, None, None, None, (jsonify({'success': False, 'error': 'No image detected.'}), 200)
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    if not os.path.exists(filepath):
        return None, None, None, None, (jsonify({'success': False, 'error': 'File not found'}), 200)
    from project_mgmt.context import inspection_target
    from project_mgmt.storage import ProjectError
    try:
        target = inspection_target((data or {}).get("projectId"))
    except ProjectError as exc:
        return None, None, None, None, (jsonify({'success': False, 'error': exc.message}), exc.status)
    if target is None:
        # The station's own model would answer instead of the project's, and nobody would notice.
        return None, None, None, None, (jsonify({'success': False, 'error': 'Open a project first. D-FINE inspects with the model of the open project.'}), 200)
    frame = cv2.imread(filepath)
    if frame is None:
        return None, None, None, None, (jsonify({'success': False, 'error': 'No image detected.'}), 200)
    return filename, camera_view, frame, target, None


def _run_dfine_inspection(data, source):
    """Run the separate D-FINE path. YOLO loaders and station weights stay unused."""
    filename, camera_view, frame, target, error = _dfine_request_frame(data)
    if error is not None:
        return error
    from runtime import project_model
    from runtime.dfine_torch import DFineLoadError, WrongViewError, inspect_frame
    from training.base import TrainingError
    import time
    started = time.perf_counter()
    try:
        confidence = data.get('confidence')
        result = inspect_frame(frame, camera_view=camera_view, confidence=confidence, model=project_model.active(target))
    except TrainingError as exc:
        return jsonify({'success': False, 'error': f"The project's active model cannot inspect. {exc.message} Choose another one in the Model Registry."})
    except WrongViewError as exc:
        return jsonify({'success': False, 'error': str(exc), 'camera_view': camera_view, 'shown_view': exc.shown})
    except DFineLoadError as exc:
        return jsonify({'success': False, 'error': str(exc)})
    except Exception as exc:
        print(f"D-FINE {source} failed: {exc}")
        import traceback
        traceback.print_exc()
        return jsonify({'success': False, 'error': 'D-FINE inspection failed. Please retry or contact administrator.'})
    ok, buf = cv2.imencode('.jpg', result['annotated'], [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        return jsonify({'success': False, 'error': 'Failed to encode annotated image'})
    orig_ok, orig_buf = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
    processing_ms = int((time.perf_counter() - started) * 1000)
    print(f"D-FINE {source} {processing_ms} ms {frame.shape[1]}x{frame.shape[0]} boxes={len(result['detections'])}")
    payload = {
        'success': True,
        'engine': 'dfine',
        'analyze_mode': 'dfine',
        'display_mode': 'D-FINE',
        'mode': 'dfine',
        'model_name': result['model_name'],
        'model_path': result['model_path'],
        'model_source': result['model_source'],
        'model_id': result['model_id'],
        'expected_parts': result['expected_parts'],
        'tools_used': ['D-FINE', result['model_name']],
        'detected_image': base64.b64encode(buf).decode('utf-8'),
        'identified_parts': result['identified_parts'],
        'checkpoint_results': result['checkpoint_results'],
        'detections': result['detections'],
        'counts': result['counts'],
        'verdict': result['verdict'],
        'present_parts': result['present_parts'],
        'missing_parts': result['missing_parts'],
        'not_detected_parts': [],
        'camera_view': camera_view,
        'filename': filename,
        'total_detections': len(result['detections']),
        'processing_ms': processing_ms,
        'storage': 'none',
    }
    if orig_ok:
        payload['original_image'] = base64.b64encode(orig_buf).decode('utf-8')
    return jsonify(payload)


@app.route('/dfine/status')
def dfine_status():
    from project_mgmt.context import inspection_target
    from project_mgmt.storage import ProjectError
    from runtime import project_model
    from runtime.dfine_torch import status
    payload = status()
    try:
        target = inspection_target()
        payload['project_open'] = target is not None
        chosen = project_model.chosen(target)
    except ProjectError:
        chosen = None  # An inspection reports the reason.
    if chosen:
        payload['project_model'] = {'name': f"{chosen['model_name']}, version {chosen['model_version']}", 'problem': project_model.unsuitable(chosen)}
    payload['success'] = True
    return jsonify(payload)


@app.route('/analyze_dfine', methods=['POST'])
def analyze_dfine():
    """Separate D-FINE analyze path. Does not load YOLO station weights."""
    try:
        return _run_dfine_inspection(request.get_json() or {}, "analyze")
    except Exception as e:
        print(f"D-FINE analyze failed: {e}")
        return jsonify({'success': False, 'error': 'D-FINE inspection failed. Please retry or contact administrator.'})


@app.route('/detect_dfine', methods=['POST'])
def detect_dfine():
    """Separate D-FINE inspection path. Does not load YOLO station weights."""
    try:
        return _run_dfine_inspection(request.get_json() or {}, "detect")
    except Exception as e:
        print(f"D-FINE detect failed: {e}")
        return jsonify({'success': False, 'error': 'D-FINE inspection failed. Please retry or contact administrator.'})


@app.route('/detect', methods=['POST'])
def detect_objects():
    """Run YOLO + ROI inspection on the image (local, no external AI)."""
    try:
        data = request.get_json()
        filename = data.get('filename')
        img_size = int(data.get('resolution', '640'))
        model_path = data.get('model_path')
        camera_view = data.get('camera_view', 'LHS')
        mode = 'yolo'
        
        view_cfg = get_view_detection_config(camera_view)
        try:
            confidence = float(data.get('confidence', view_cfg.get('conf_default', 0.01)))
        except (TypeError, ValueError):
            confidence = view_cfg.get('conf_default', 0.01)

        model_path = select_station_model(camera_view, model_path, "view")
        logger.info("Selected %s weight %s", camera_view, os.path.basename(model_path or ""))

        if not filename:
            return jsonify({'success': False, 'error': 'No filename provided'})

        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        if not os.path.exists(filepath):
            return jsonify({'success': False, 'error': 'File not found'})

        from project_mgmt.context import inspection_target
        from project_mgmt.storage import ProjectError
        try:
            inspection_target(data.get("projectId"))
        except ProjectError as exc:
            return jsonify({'success': False, 'error': exc.message}), exc.status

        global CHASSIS_CHECKPOINTS
        CHASSIS_CHECKPOINTS = load_calibrated_checkpoints()

        print(f"Running YOLO+ROI detection: file={filename}, size={img_size}, model={model_path}, view={camera_view}, conf={confidence}")

        import time
        current_time = int(time.time())
        detect_started = time.perf_counter()

        annotated_bgr = cv2.imread(filepath)
        if annotated_bgr is None:
            return jsonify({'success': False, 'error': 'Failed to load uploaded image'})

        if not model_path or not os.path.isfile(model_path):
            return jsonify({'success': False, 'error': 'Inspection model not found. Please contact administrator.'})
        model, load_error = _view_detection_engine(model_path)
        if model is None:
            return jsonify({'success': False, 'error': load_error or 'Inspection model not found. Please contact administrator.'})
        auto_imgsz = get_inference_imgsz(model_path, img_size, annotated_bgr.shape)
        if view_cfg.get('imgsz_default'):
            auto_imgsz = max(auto_imgsz, int(view_cfg['imgsz_default']))
        print(f"Running YOLO inspect_frame: conf={confidence}, imgsz={auto_imgsz}")
        original_bgr = annotated_bgr.copy()
        (annotated_bgr, checkpoint_results, detections,
         final_counts, verdict, present_parts, missing_parts) = inspect_frame_yolo(
            annotated_bgr, model, camera_view, conf=confidence, imgsz=auto_imgsz)
        dino_parts = []
        try:
            from new_part.inspection import inspect_registered_parts, merge_into_yolo_results
            dino_parts = inspect_registered_parts(
                original_bgr, camera_view, data.get("model_name"), data.get("vin"))
            checkpoint_results, final_counts, annotated_bgr, extra_p, extra_m = merge_into_yolo_results(
                checkpoint_results, dino_parts, final_counts, annotated_bgr)
            if extra_p:
                present_parts = list(present_parts) + extra_p
            if extra_m:
                missing_parts = list(missing_parts) + extra_m
            if extra_m:
                verdict = "NG"
        except Exception as dino_err:
            print(f"Registered-part DINO check skipped: {dino_err}")
        not_detected_parts = [
            {"id": cp["id"], "acpd": cp["acpd"], "name": cp["name"]}
            for cp in checkpoint_results
            if cp["status"] == "Common" and cp["current_status"] == "Not Detected"
        ]
        print(f"Detections: {len(detections)}, Present checkpoints: {final_counts.get('Present', 0)}")

        # ── Encode the finalized annotated image ──
        encode_success, buffer = cv2.imencode('.jpg', annotated_bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
        if not encode_success:
            return jsonify({'success': False, 'error': 'Failed to encode annotated image'})
        result_img_base64 = base64.b64encode(buffer).decode('utf-8')

        print(f"Detection counts (yolo+roi): {final_counts}")

        try:
            stored = persist_inspection_result(
                data, filename, model_path, camera_view, checkpoint_results, detections,
                final_counts, verdict, int((time.perf_counter() - detect_started) * 1000), "detect", filepath,
                image_resolution=str(img_size),
                yolo_size=img_size,
            )
        except ProjectError as exc:
            return jsonify({'success': False, 'error': exc.message, 'verdict': verdict}), exc.status

        return jsonify({
            'success': True,
            'detected_image': result_img_base64,
            'counts': final_counts,
            'detections': detections,
            'checkpoint_results': checkpoint_results,
            'present_parts': present_parts,
            'missing_parts': missing_parts,
            'not_detected_parts': not_detected_parts,
            'verdict': verdict,
            'camera_view': camera_view,
            'total_detections': len(detections),
            'timestamp': current_time,
            'image_size': list(annotated_bgr.shape),
            'image_filename': filename,
            'db_record_id': stored.get('db_record_id'),
            'mode': mode,
            'dino_parts': dino_parts,
            'storage': stored.get('storage'),
            'project_id': stored.get('project_id'),
            'project_name': stored.get('project_name'),
            'inspection_id': stored.get('inspection_id'),
            'duplicate': bool(stored.get('duplicate')),
            **public_model_fields(model_path),
        })

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'success': False, 'error': str(e)})

@app.route('/get_camera_resolutions')
def get_camera_resolutions():
    """Get available camera resolutions"""
    try:
        # Default resolutions without camera testing to avoid issues
        resolutions = [640, 800, 1024, 1280, 1600, 1920, 2048, 2560, 3840]
        
        # Try to test camera if available
        try:
            cap = cv2.VideoCapture(0)
            if cap.isOpened():
                # Test a few key resolutions
                tested_resolutions = []
                for size in [640, 1280, 1920, 2048]:
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, size)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, size)
                    
                    actual_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                    
                    if actual_width >= size * 0.8:  # Allow some tolerance
                        tested_resolutions.append(size)
                
                if tested_resolutions:
                    resolutions = tested_resolutions
                    
            cap.release()
        except:
            # If camera testing fails, use default resolutions
            pass
            
        return jsonify({'success': True, 'resolutions': resolutions})
        
    except Exception as e:
        # Return default resolutions even on error
        return jsonify({'success': True, 'resolutions': [640, 1280, 1920, 2048]})

@app.route('/get_detection_history')
def get_detection_history():
    """Get all detection results from PostgreSQL database"""
    try:
        conn = get_db_connection()
        cursor = _reading_cursor(conn)
        
        cursor.execute('''
            SELECT id, image_name, detection_timestamp, total_detections, 
                   present_count, missing_count, image_resolution, yolo_image_size
            FROM detection_results 
            ORDER BY detection_timestamp DESC
            LIMIT 50
        ''')
        
        results = cursor.fetchall()
        return_db_connection(conn)
        
        # Convert to list of dictionaries (RealDictCursor handles this automatically)
        history = []
        for row in results:
            history.append({
                'id': row['id'],
                'image_name': row['image_name'],
                'timestamp': _recorded_at(row['detection_timestamp']).isoformat() if row['detection_timestamp'] else None,
                'total_detections': row['total_detections'],
                'present_count': row['present_count'],
                'missing_count': row['missing_count'],
                'image_resolution': row['image_resolution'],
                'yolo_image_size': row['yolo_image_size']
            })
        
        return jsonify({'success': True, 'history': history})
        
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/get_detection_details/<int:record_id>')
def get_detection_details(record_id):
    """Get detailed detection results for a specific record"""
    try:
        conn = get_db_connection()
        cursor = _reading_cursor(conn)
        
        cursor.execute('''
            SELECT * FROM detection_results WHERE id = %s
        '''.replace('%s', '?' if use_sqlite else '%s'), (record_id,))
        
        result = cursor.fetchone()
        return_db_connection(conn)
        
        if result:
            details = {
                'id': result['id'],
                'image_name': result['image_name'],
                'image_path': _relative_storage_ref(result['image_path']),
                'timestamp': _recorded_at(result['detection_timestamp']).isoformat() if result['detection_timestamp'] else None,
                'total_detections': result['total_detections'],
                'present_count': result['present_count'],
                'missing_count': result['missing_count'],
                'image_resolution': result['image_resolution'],
                'yolo_image_size': result['yolo_image_size'],
                'confidence_scores': (json.loads(result['confidence_scores']) if isinstance(result['confidence_scores'], str) else result['confidence_scores']) or [],
                'detection_details': (json.loads(result['detection_details']) if isinstance(result['detection_details'], str) else result['detection_details']) or []
            }
            return jsonify({'success': True, 'details': details})
        else:
            return jsonify({'success': False, 'error': 'Record not found'})
            
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/download_history_csv')
def download_history_csv():
    """Download detection history as CSV file"""
    try:
        conn = get_db_connection()
        cursor = _reading_cursor(conn)
        
        cursor.execute('''
            SELECT 
                id,
                image_name,
                detection_timestamp,
                total_detections,
                present_count,
                missing_count,
                image_resolution,
                yolo_image_size,
                confidence_scores
            FROM detection_results 
            ORDER BY detection_timestamp DESC
        ''')
        
        results = cursor.fetchall()
        return_db_connection(conn)
        
        # Create CSV content
        import io
        import csv
        
        output = io.StringIO()
        writer = csv.writer(output)
        
        # Write CSV header
        writer.writerow([
            'ID', 'Image Name', 'Detection Time', 'Total Detections', 
            'Present Count', 'Missing Count', 'Image Resolution', 
            'Date', 'Time'
        ])
        
        # Write data rows
        for row in results:
            # Format timestamp
            timestamp = _recorded_at(row['detection_timestamp'])
            date_str = timestamp.strftime('%Y-%m-%d') if timestamp else ''
            time_str = timestamp.strftime('%H:%M:%S') if timestamp else ''
            
            writer.writerow([
                row['id'],
                row['image_name'],
                timestamp.isoformat() if timestamp else '',
                row['total_detections'],
                row['present_count'],
                row['missing_count'],
                row['image_resolution'],
                date_str,
                time_str
            ])
        
        # Prepare response
        output.seek(0)
        
        from flask import Response
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"detection_history_{timestamp}.csv"
        
        return Response(
            output.getvalue(),
            mimetype='text/csv',
            headers={
                'Content-Disposition': f'attachment; filename={filename}',
                'Content-Type': 'text/csv; charset=utf-8'
            }
        )
        
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/get_detection_stats')
def get_detection_stats():
    """Get statistics from detection results"""
    try:
        conn = get_db_connection()
        cursor = _reading_cursor(conn)
        
        # Get overall stats
        cursor.execute('''
            SELECT 
                COUNT(*) as total_images,
                SUM(total_detections) as total_parts_detected,
                SUM(present_count) as total_present,
                SUM(missing_count) as total_missing,
                AVG(total_detections) as avg_detections_per_image,
                MAX(detection_timestamp) as last_detection
            FROM detection_results
        ''')
        
        stats = cursor.fetchone()
        
        # Get recent activity (last 7 days)
        day, recent = (("DATE(detection_timestamp, 'localtime')", "DATE(detection_timestamp, 'localtime') >= DATE('now', 'localtime', '-7 days')") if use_sqlite
                       else ("DATE(detection_timestamp)", "detection_timestamp >= CURRENT_DATE - INTERVAL '7 days'"))
        cursor.execute(f'''
            SELECT 
                {day} as date,
                COUNT(*) as images_processed,
                SUM(total_detections) as parts_detected
            FROM detection_results 
            WHERE {recent}
            GROUP BY {day}
            ORDER BY date DESC
        ''')
        
        recent_activity = cursor.fetchall()
        
        return_db_connection(conn)
        
        return jsonify({
            'success': True, 
            'stats': {
                'total_images': stats['total_images'] or 0,
                'total_parts_detected': stats['total_parts_detected'] or 0,
                'total_present': stats['total_present'] or 0,
                'total_missing': stats['total_missing'] or 0,
                'avg_detections_per_image': float(stats['avg_detections_per_image']) if stats['avg_detections_per_image'] else 0,
                'last_detection': _recorded_at(stats['last_detection']).isoformat() if stats['last_detection'] else None
            },
            'recent_activity': [
                {
                    'date': str(row['date']) if row['date'] else None,
                    'images_processed': row['images_processed'],
                    'parts_detected': row['parts_detected']
                } for row in recent_activity
            ]
        })
        
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/clear_detection_history', methods=['POST'])
@login_required
def clear_detection_history():
    """Clear all detection history from PostgreSQL database"""
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        
        cursor.execute('DELETE FROM detection_results')
        deleted_count = cursor.rowcount
        conn.commit()
        
        return_db_connection(conn)
        
        return jsonify({'success': True, 'message': f'Cleared {deleted_count} records from history'})
        
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/clear_results', methods=['POST'])
@login_required
def clear_results():
    """Clear old detection results to avoid confusion"""
    try:
        results_exp_folder = os.path.join(app.config['RESULTS_FOLDER'], 'exp')
        
        if os.path.exists(results_exp_folder):
            # Remove all files in results folder
            for filename in os.listdir(results_exp_folder):
                file_path = os.path.join(results_exp_folder, filename)
                if os.path.isfile(file_path):
                    os.remove(file_path)
                elif os.path.isdir(file_path):
                    import shutil
                    shutil.rmtree(file_path)
            
            return jsonify({'success': True, 'message': 'Results cleared successfully'})
        else:
            return jsonify({'success': True, 'message': 'No results folder to clear'})
            
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/check_results')
def check_results():
    """Debug route to check what files exist in results folder"""
    try:
        results_exp_folder = os.path.join(app.config['RESULTS_FOLDER'], 'exp')
        
        debug_info = {
            'results_folder_exists': os.path.exists(results_exp_folder),
            'files_in_results': [],
            'image_files': [],
            'label_files': []
        }
        
        if os.path.exists(results_exp_folder):
            all_files = os.listdir(results_exp_folder)
            debug_info['files_in_results'] = all_files
            
            # Check for image files
            for file in all_files:
                if file.lower().endswith(('.png', '.jpg', '.jpeg')):
                    file_path = os.path.join(results_exp_folder, file)
                    file_size = os.path.getsize(file_path)
                    debug_info['image_files'].append({
                        'name': file,
                        'size': file_size,
                        'path': file_path,
                        'readable': os.path.isfile(file_path)
                    })
            
            # Check labels folder
            labels_folder = os.path.join(results_exp_folder, 'labels')
            if os.path.exists(labels_folder):
                label_files = [f for f in os.listdir(labels_folder) if f.endswith('.txt')]
                debug_info['label_files'] = label_files
        
        return jsonify({'success': True, 'debug_info': public_tree(debug_info)})
        
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/debug_classes')
def debug_classes():
    """Debug route to check class names and recent detection results"""
    try:
        # Get class names from model
        class_names = get_class_names("/home/ibrahim-careyu/Desktop/Work/yolov5-Mainline/ws/best-RHS0.pt")
        
        # Check recent detection files
        results_exp_folder = os.path.join(app.config['RESULTS_FOLDER'], 'exp')
        debug_info = {
            'model_classes': class_names,
            'recent_detections': []
        }
        
        if os.path.exists(results_exp_folder):
            labels_folder = os.path.join(results_exp_folder, 'labels')
            if os.path.exists(labels_folder):
                label_files = [f for f in os.listdir(labels_folder) if f.endswith('.txt')]
                for label_file in label_files[-3:]:  # Last 3 files
                    label_path = os.path.join(labels_folder, label_file)
                    with open(label_path, 'r') as f:
                        content = f.read().strip()
                        debug_info['recent_detections'].append({
                            'file': label_file,
                            'content': content
                        })
        
        return jsonify({'success': True, 'debug_info': debug_info})
        
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/download_result')
def download_result():
    """Save the latest detection result image to downloads folder"""
    try:
        results_exp_folder = os.path.join(app.config['RESULTS_FOLDER'], 'exp')
        if not os.path.exists(results_exp_folder):
            return jsonify({'success': False, 'error': 'No results folder found'})
        
        # Find the latest result image
        result_images = [f for f in os.listdir(results_exp_folder) 
                        if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        
        if not result_images:
            return jsonify({'success': False, 'error': 'No result image found'})
        
        # Get the latest result image by modification time
        result_images.sort(key=lambda x: os.path.getmtime(os.path.join(results_exp_folder, x)), reverse=True)
        latest_result = result_images[0]
        source_path = os.path.join(results_exp_folder, latest_result)
        
        # Generate filename with timestamp
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        download_filename = f"detection_result_{timestamp}.jpg"
        destination_path = os.path.join(app.config['DOWNLOADS_FOLDER'], download_filename)
        
        # Copy the file to downloads folder
        shutil.copy2(source_path, destination_path)
        
        # Also copy the corresponding label file if it exists
        label_source = os.path.join(results_exp_folder, 'labels', latest_result.rsplit('.', 1)[0] + '.txt')
        if os.path.exists(label_source):
            label_destination = os.path.join(app.config['DOWNLOADS_FOLDER'], f"detection_labels_{timestamp}.txt")
            shutil.copy2(label_source, label_destination)
        
        return jsonify({
            'success': True, 
            'message': f'Results saved to downloads folder',
            'image_path': destination_path,
            'filename': download_filename
        })
        
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/report_mistake', methods=['POST'])
def report_mistake():
    """Save user corrections when model output is wrong — feeds retraining queue."""
    try:
        data = request.get_json() or {}
        filename = data.get('filename')
        camera_view = data.get('camera_view', 'LHS')
        corrections = data.get('corrections', [])
        notes = data.get('notes', '')
        model_output = data.get('model_output', {})

        if not filename:
            return jsonify({'success': False, 'error': 'No image filename'})
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        if not os.path.exists(filepath):
            return jsonify({'success': False, 'error': 'Image not found'})

        result = save_mistake_report(filepath, camera_view, corrections, model_output, notes)
        stats = get_feedback_stats()
        return jsonify({**result, 'feedback_stats': stats,
                        'message': 'Mistake saved. Use Retrain to add this to training data.'})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})


@app.route('/vlm_status')
def vlm_status():
    """Check whether local Llama 3.2 Vision (Ollama) is available for reasoning."""
    info = check_vlm_status()
    return jsonify({"success": True, **info})


@app.route('/reason', methods=['POST'])
def vlm_reason():
    """Optional local VLM reasoning over YOLO + ROI results (server-side Llama 3.2)."""
    try:
        data = request.get_json() or {}
        filename = data.get('filename')
        camera_view = data.get('camera_view', 'LHS')
        checkpoint_results = data.get('checkpoint_results', [])

        if not filename:
            return jsonify({'success': False, 'error': 'No filename provided'})
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        if not os.path.exists(filepath):
            return jsonify({'success': False, 'error': 'File not found'})
        if not checkpoint_results:
            global CHASSIS_CHECKPOINTS
            CHASSIS_CHECKPOINTS = load_calibrated_checkpoints()
            checkpoint_results = CHASSIS_CHECKPOINTS.get(camera_view, [])

        view_desc = VIEW_CAMERA_DESCRIPTION.get(camera_view, camera_view)
        result = run_vlm_reasoning(filepath, camera_view, checkpoint_results, view_desc)
        return jsonify({'success': True, 'reasoning': result})
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'success': False, 'error': str(e)})


@app.route('/project_info')
def project_info():
    """Return RFQ checkpoint list and current training dataset stats."""
    views = {}
    for view in ("LHS", "TOP", "RHS"):
        cps = CHASSIS_CHECKPOINTS.get(view, [])
        common = [c for c in cps if c["status"] == "Common"]
        stats = count_dataset(view)
        views[view] = {
            "checkpoints_total": len(cps),
            "checkpoints_required": len(common),
            "checkpoint_names": [{"id": c["id"], "name": c["name"]} for c in common],
            "dataset": stats,
        }
    vlm = check_vlm_status()
    return jsonify({
        "success": True,
        "project": "EV Scooter Mainline Part Presence Detection",
        "architecture": "YOLO + ROI (primary) | Local Llama 3.2 VLM (optional reasoning)",
        "vlm_status": vlm,
        "total_checkpoints": 29,
        "views": views,
        "instructions": {
            "LHS": "Upload full left-side view. Box all 11 common parts per RFQ.",
            "TOP": "Upload top-down view. Box all 3 common parts.",
            "RHS": "Upload right-side view. Box all 8 common parts.",
            "format": "Roboflow YOLOv8 zip with classes present + absent (class 0=absent, 1=present)",
        },
    })


@app.route('/upload_training_zip', methods=['POST'])
@login_required
def upload_training_zip():
    """Import annotated Roboflow YOLOv8 zip for LHS/TOP/RHS."""
    try:
        view = request.form.get('camera_view', 'LHS').upper()
        if view not in ('LHS', 'TOP', 'RHS'):
            return jsonify({'success': False, 'error': 'camera_view must be LHS, TOP, or RHS'})
        if 'file' not in request.files:
            return jsonify({'success': False, 'error': 'No zip file uploaded'})
        f = request.files['file']
        if not f.filename.lower().endswith('.zip'):
            return jsonify({'success': False, 'error': 'Upload a .zip file (Roboflow YOLOv8 export)'})
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        zip_path = os.path.join(app.config['INCOMING_FOLDER'], view.lower(), f"import_{ts}.zip")
        os.makedirs(os.path.dirname(zip_path), exist_ok=True)
        f.save(zip_path)
        result = import_roboflow_zip(zip_path, view)
        if result.get('success'):
            global CHASSIS_CHECKPOINTS
            CHASSIS_CHECKPOINTS = load_calibrated_checkpoints()
            result['message'] = (
                f"Imported {result['imported_images']} images for {view}. "
                f"Classes: {', '.join(result.get('class_names') or ['present'])}. "
                "Click Retrain Model to update detection."
            )
        return jsonify(result)
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})


@app.route('/upload_annotated_image', methods=['POST'])
@login_required
def upload_annotated_image():
    """Import one annotated image + optional YOLO label .txt."""
    try:
        from dataset_importer import import_image_label_pair
        view = request.form.get('camera_view', 'LHS').upper()
        if view not in ('LHS', 'TOP', 'RHS'):
            return jsonify({'success': False, 'error': 'camera_view must be LHS, TOP, or RHS'})
        if 'image' not in request.files:
            return jsonify({'success': False, 'error': 'No image file'})
        img_file = request.files['image']
        lbl_file = request.files.get('label')
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        tmp_img = os.path.join(app.config['INCOMING_FOLDER'], view.lower(), f"{ts}_img{os.path.splitext(img_file.filename)[1]}")
        tmp_lbl = os.path.join(app.config['INCOMING_FOLDER'], view.lower(), f"{ts}.txt") if lbl_file else None
        os.makedirs(os.path.dirname(tmp_img), exist_ok=True)
        img_file.save(tmp_img)
        if lbl_file and lbl_file.filename:
            lbl_file.save(tmp_lbl)
        result = import_image_label_pair(tmp_img, tmp_lbl, view)
        global CHASSIS_CHECKPOINTS
        CHASSIS_CHECKPOINTS = load_calibrated_checkpoints()
        result['dataset_stats'] = count_dataset(view)
        result['message'] = 'Annotated image added to training set. Click Retrain Model.'
        return jsonify(result)
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})


@app.route('/feedback_stats')
def feedback_stats_route():
    return jsonify({'success': True, **get_feedback_stats()})


@app.route('/export_feedback', methods=['POST'])
def export_feedback():
    """Copy pending mistake reports into dataset train folder."""
    try:
        data = request.get_json() or {}
        view = data.get('camera_view', 'LHS')
        result = export_feedback_to_dataset(view)
        return jsonify(result)
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})


def _gpu_for_training():
    """Lock shared with the Model Training page. The training process keeps it until it ends."""
    from training.process.gpu import take_gpu
    return take_gpu()


def _start_retrain(script, log, gpu_lock, yaml_path):
    """Run a retrain script. It holds the GPU lock until it ends."""
    _use_local_dataset_path(yaml_path)
    options = {'pass_fds': (gpu_lock.fileno(),)}
    if os_compat.WINDOWS:
        script = 'from training.process.gpu import keep_gpu\n_gpu = keep_gpu()\n' + script
        options = os_compat.detached()
    process = subprocess.Popen([sys.executable, '-c', script], stdout=log, stderr=subprocess.STDOUT, cwd=APP_ROOT, **options)
    if os_compat.WINDOWS:
        from training.process.gpu import hand_over
        hand_over(gpu_lock, process)
    return process


def _use_local_dataset_path(yaml_path):
    """data.yaml names an absolute folder, which is wrong after the application moves to another computer."""
    import yaml
    with open(yaml_path, encoding='utf-8') as handle:
        document = yaml.safe_load(handle) or {}
    if document.get('path') and not os.path.isdir(document['path']):
        document['path'] = os.path.dirname(os.path.abspath(yaml_path))
        with open(yaml_path, 'w', encoding='utf-8') as handle:
            yaml.safe_dump(document, handle, default_flow_style=False, sort_keys=False)


GPU_TAKEN = 'Another training is using the GPU. Try again when it has ended.'


@app.route('/trigger_retrain', methods=['POST'])
@login_required
def trigger_retrain():
    """Export feedback then start view-specific model retraining in background."""
    gpu_lock = None
    try:
        data = request.get_json() or {}
        view = str(data.get('camera_view') or 'LHS').lower()
        epochs = int(data.get('epochs', 30))
        # The view becomes part of the script below, so only the known ones may pass.
        if view not in ('lhs', 'top', 'rhs'):
            return jsonify({'success': False, 'error': 'Camera view is invalid.'})

        gpu_lock = _gpu_for_training()
        if gpu_lock is None:
            return jsonify({'success': False, 'error': GPU_TAKEN})
        export_result = export_feedback_to_dataset(view)
        if not export_result.get('success'):
            return jsonify(export_result)

        yaml_path = os.path.join('datasets', view, 'data.yaml')
        if not os.path.exists(yaml_path):
            return jsonify({'success': False, 'error': f'datasets/{view}/data.yaml not found'})

        log_path = os.path.join('feedback', f'retrain_{view}_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log')
        os.makedirs('feedback', exist_ok=True)
        cmd = (
            f"python3 train_view_models.py --epochs {epochs} 2>&1 | tee {log_path}"
        )
        # Run only the training for one view via inline python
        train_script = f"""
import os, shutil
from ultralytics import YOLO
view = '{view}'
yaml_path = os.path.join('datasets', view, 'data.yaml')
model = YOLO('yolov8n.pt')
run_dir = os.path.join('runs/detect', f'train_{{view}}')
if os.path.exists(run_dir):
    shutil.rmtree(run_dir)
model.train(data=yaml_path, epochs={epochs}, imgsz=640, batch=8, device=('0' if __import__('torch').cuda.is_available() else 'cpu'),
            project='runs/detect', name=f'train_{{view}}', workers=2, verbose=True)
best = os.path.join(run_dir, 'weights', 'best.pt')
dest = os.path.join('ws', f'{{view}}_best.pt')
if os.path.exists(best):
    os.makedirs('ws', exist_ok=True)
    shutil.copy2(best, dest)
    print('Saved', dest)
"""
        with open(log_path, 'w') as log:
            proc = _start_retrain(train_script, log, gpu_lock, yaml_path)
        return jsonify({
            'success': True,
            'message': f'Retraining {view.upper()} started ({epochs} epochs). Check {log_path}',
            'pid': proc.pid,
            'exported_feedback': export_result.get('exported', 0),
            'log_file': log_path,
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})
    finally:
        if gpu_lock is not None:
            gpu_lock.release()


def _new_part_train_script(view, epochs):
    return f"""
import os, shutil, torch
from ultralytics import YOLO
view = '{view}'
device = '0' if torch.cuda.is_available() else 'cpu'
print('TRAIN_DEVICE', device)
yaml_path = os.path.join('datasets', view, 'data.yaml')
run_dir = os.path.join('runs/detect', f'newpart_{{view}}')
if os.path.exists(run_dir):
    shutil.rmtree(run_dir)
base = os.path.join('ws', f'{{view}}_best.pt')
model = YOLO(base if os.path.exists(base) else 'yolov8n.pt')
model.train(data=yaml_path, epochs={epochs}, imgsz=640, batch=8, device=device,
            project='runs/detect', name=f'newpart_{{view}}', workers=2, verbose=True)
print('NEW_PART_TRAIN_DONE', os.path.join(run_dir, 'weights', 'best.pt'))
"""


@app.route('/new_part/status')
@login_required
def new_part_status():
    from new_part_workflow import status as new_part_status_fn
    view = request.args.get('camera_view', 'LHS')
    part_id = request.args.get('part_id', 'new_part_001')
    try:
        return jsonify(public_tree({"success": True, **new_part_status_fn(view, part_id)}))
    except ValueError as exc:
        return jsonify({'success': False, 'error': str(exc)}), 400


@app.route('/new_part/upload', methods=['POST'])
@login_required
def new_part_upload():
    """Stage new-part images, or import a labeled YOLO zip into the view dataset."""
    try:
        from new_part_workflow import save_staged_image, count_staged, staging_dir
        view = (request.form.get('camera_view') or 'LHS').upper()
        part_id = request.form.get('part_id') or 'new_part_001'
        if view not in ('LHS', 'TOP', 'RHS'):
            return jsonify({'success': False, 'error': 'camera_view must be LHS, TOP, or RHS'})
        files = request.files.getlist('files') or []
        if 'file' in request.files:
            files.append(request.files['file'])
        files = [f for f in files if f and f.filename]
        if not files:
            return jsonify({'success': False, 'error': 'No file uploaded'})

        imported_zip = 0
        staged = []
        last_preview = None
        incoming = os.path.join(app.config.get('INCOMING_FOLDER', 'incoming_annotations'), view.lower())
        os.makedirs(incoming, exist_ok=True)

        for f in files:
            name = secure_filename(f.filename)
            ext = name.rsplit('.', 1)[-1].lower() if '.' in name else ''
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            if ext == 'zip':
                zip_path = os.path.join(incoming, f"newpart_{ts}_{name}")
                f.save(zip_path)
                result = import_roboflow_zip(zip_path, view)
                if not result.get('success'):
                    return jsonify(result)
                imported_zip += result.get('imported_images', 0)
            elif allowed_file(name):
                tmp = os.path.join(incoming, f"newpart_{ts}_{name}")
                f.save(tmp)
                dest = save_staged_image(tmp, view, part_id, name)
                staged.append(os.path.basename(dest))
                img = cv2.imread(tmp)
                if img is None:
                    continue
                ok, buf = cv2.imencode('.jpg', img)
                if ok:
                    last_preview = {
                        'image': base64.b64encode(buf).decode('utf-8'),
                        'resolution': int(img.shape[1]),
                        'filename': os.path.basename(tmp),
                    }
                    upload_dest = os.path.join(app.config['UPLOAD_FOLDER'], os.path.basename(tmp))
                    shutil.copy2(tmp, upload_dest)
            else:
                return jsonify({'success': False, 'error': f'Unsupported file: {name}'})

        msg_parts = []
        if staged:
            msg_parts.append(f"{len(staged)} image(s) added for {part_id}")
        if imported_zip:
            msg_parts.append(f"{imported_zip} labeled image(s) imported into {view} training set")
        return jsonify({
            'success': True,
            'message': '. '.join(msg_parts) or 'Files saved',
            'staged_images': count_staged(view, part_id),
            'imported_labeled': imported_zip,
            'preview': last_preview,
            'staging_dir': staging_dir(view, part_id),
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})


@app.route('/new_part/train', methods=['POST'])
@login_required
def new_part_train():
    """Train the view model. Does not replace production weights until Update Model."""
    gpu_lock = None
    try:
        from new_part_workflow import save_state, verification_summary, load_manifest, export_verified_to_dataset
        data = request.get_json() or {}
        view = (data.get('camera_view') or 'LHS').lower()
        part_id = data.get('part_id') or 'new_part_001'
        epochs = int(data.get('epochs', 10))
        if view not in ('lhs', 'top', 'rhs'):
            return jsonify({'success': False, 'error': 'Camera view is invalid.'})
        summary = verification_summary(load_manifest(view, part_id))
        if not summary.get('all_verified'):
            return jsonify({'success': False, 'error': 'Annotation verification is incomplete.'})
        if int(summary.get('approved') or 0) < 25:
            return jsonify({
                'success': False,
                'error': 'Minimum 25 images of the same part must be annotated and labeled before training.',
            })
        gpu_lock = _gpu_for_training()
        if gpu_lock is None:
            return jsonify({'success': False, 'error': GPU_TAKEN})
        exported = export_verified_to_dataset(view, part_id)
        if not exported.get('success'):
            return jsonify(exported)
        yaml_path = os.path.join('datasets', view, 'data.yaml')
        if not os.path.exists(yaml_path):
            return jsonify({'success': False, 'error': f'datasets/{view}/data.yaml not found'})
        log_path = os.path.join(
            'feedback', f'newpart_{view}_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log')
        os.makedirs('feedback', exist_ok=True)
        with open(log_path, 'w') as log:
            proc = _start_retrain(_new_part_train_script(view, epochs), log, gpu_lock, yaml_path)
        save_state({
            'pid': proc.pid,
            'view': view,
            'log_file': log_path,
            'message': f'Training {view.upper()} started ({epochs} epochs). Weights are not live until Update Model.',
        })
        return jsonify({
            'success': True,
            'message': (
                f'Training started for {view.upper()} ({epochs} epochs, pid {proc.pid}). '
                'When it finishes, click Update Model to put weights into production.'
            ),
            'pid': proc.pid,
            'log_file': log_path,
            'deploys_automatically': False,
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})
    finally:
        if gpu_lock is not None:
            gpu_lock.release()


@app.route('/new_part/update_model', methods=['POST'])
@login_required
def new_part_update_model():
    """Copy last new-part training weights over the production view model."""
    try:
        from new_part_workflow import update_production_model, trained_weights_ready
        data = request.get_json() or {}
        view = data.get('camera_view', 'LHS')
        ready, _ = trained_weights_ready(view)
        if not ready:
            return jsonify({'success': False, 'error': 'Training is not complete. best.pt was not found.'})
        result = update_production_model(view)
        return jsonify(result)
    except Exception as e:
        print(f"Update model failed: {e}")
        return jsonify({'success': False, 'error': 'Unable to load model. Please contact administrator.'})


_WINDOWS_CAMERAS = {'at': None, 'names': []}


def _list_windows_cameras():
    """Names from the device list, without opening a camera. Asked at most every 30 seconds, because it is slow."""
    import time
    if _WINDOWS_CAMERAS['at'] is None or time.monotonic() - _WINDOWS_CAMERAS['at'] > 30:
        try:
            found = subprocess.run(
                ['powershell', '-NoProfile', '-Command',
                 "Get-PnpDevice -PresentOnly -Class Camera,Image -Status OK -ErrorAction SilentlyContinue | ForEach-Object FriendlyName"],
                capture_output=True, text=True, errors='replace', timeout=15, creationflags=subprocess.CREATE_NO_WINDOW).stdout
            _WINDOWS_CAMERAS['names'] = [line.strip() for line in found.splitlines() if line.strip()]
        except (OSError, subprocess.SubprocessError):
            _WINDOWS_CAMERAS['names'] = []
        _WINDOWS_CAMERAS['at'] = time.monotonic()
    return list(_WINDOWS_CAMERAS['names'])


def _list_video_devices():
    """Name V4L devices without opening them. Opening /dev/video0 here steals it from the browser."""
    if os_compat.WINDOWS:
        return _list_windows_cameras()
    root = "/sys/class/video4linux"
    found = []
    if not os.path.isdir(root):
        return found
    for dev in sorted(os.listdir(root)):
        name = dev
        try:
            with open(os.path.join(root, dev, "name"), "r", encoding="utf-8", errors="ignore") as fh:
                label = fh.read().strip()
            if label:
                name = f"{dev}: {label}"
        except OSError:
            pass
        found.append(name)
    return found


def _open_result_writer(path, fps, size):
    """WebM plays in Chrome. This OpenCV build cannot encode H.264."""
    webm = os.path.splitext(path)[0] + ".webm"
    writer = cv2.VideoWriter(webm, cv2.VideoWriter_fourcc(*"VP80"), fps, size)
    if writer is not None and writer.isOpened():
        print("Result video codec: VP80 webm")
        return writer, os.path.basename(webm)
    if writer is not None:
        writer.release()
    mp4 = os.path.splitext(path)[0] + ".mp4"
    writer = cv2.VideoWriter(mp4, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    if writer is not None and writer.isOpened():
        print("Result video codec: mp4v")
        return writer, os.path.basename(mp4)
    if writer is not None:
        writer.release()
    return None, os.path.basename(path)


@app.route('/operator/system_status')
def operator_system_status():
    try:
        from new_part_workflow import gpu_status, load_registry, production_weights_path
        gpu = gpu_status()
        devices = _list_video_devices()
        cam = bool(devices)
        models_ok = any(os.path.isfile(production_weights_path(v)) for v in ('LHS', 'TOP', 'RHS'))
        florence = {"enabled": False, "loaded": False}
        dino = {"loaded": False}
        try:
            from florence2 import get_service, is_enabled
            florence = {"enabled": bool(is_enabled()), **get_service().status()}
        except Exception:
            pass
        try:
            from dino.feature_extractor import extractor_status
            dino = extractor_status()
        except Exception:
            pass
        return jsonify({
            'success': True,
            'camera': 'Connected' if cam else 'Disconnected',
            'cameras': devices,
            'camera_count': len(devices),
            'yolo': 'Loaded' if models_ok else 'Not Loaded',
            'gpu': gpu['name'] if gpu['cuda'] else 'CPU',
            'cuda': gpu['cuda'],
            'system': 'Ready' if models_ok else 'Model missing',
            'florence2': public_tree(florence),
            'dinov2': dino,
            'registry': public_tree(load_registry()),
        })
    except Exception as e:
        print(e)
        return jsonify({'success': False, 'error': 'System status unavailable.'})


@app.route('/new_part/session')
@login_required
def new_part_session():
    try:
        from new_part_workflow import list_part_images, verification_summary, view_class_names
        view = request.args.get('camera_view', 'LHS')
        part_id = request.args.get('part_id', 'new_part_001')
        man = list_part_images(view, part_id)
        return jsonify({
            'success': True,
            'classes': man.get('classes') or view_class_names(view),
            **verification_summary(man),
        })
    except Exception as e:
        print(e)
        return jsonify({'success': False, 'error': 'Unable to load new-part images.'})


@app.route('/new_part/media/<view>/<part_id>/<filename>')
@login_required
def new_part_media(view, part_id, filename):
    try:
        from new_part_workflow import staging_dir
        safe = secure_filename(filename)
        folder = os.path.join(staging_dir(view, part_id), 'images')
        path = os.path.join(folder, safe)
        if not os.path.isfile(path):
            return jsonify({'success': False, 'error': 'No image detected.'}), 404
        return send_file(path)
    except Exception as e:
        print(e)
        return jsonify({'success': False, 'error': 'No image detected.'}), 404


@app.route('/new_part/class', methods=['POST'])
@login_required
def new_part_class():
    try:
        from new_part_workflow import add_class_name
        data = request.get_json() or {}
        name = (data.get('name') or data.get('class_name') or '').strip()
        if not name:
            return jsonify({'success': False, 'error': 'Enter a part label name.'})
        names = add_class_name(data.get('camera_view', 'LHS'), data.get('part_id', 'new_part_001'), name)
        return jsonify({'success': True, 'classes': names, 'message': f'Label "{names[-1]}" is ready to draw.'})
    except Exception as e:
        print(e)
        return jsonify({'success': False, 'error': 'Unable to add part label.'})


@app.route('/new_part/approve_all', methods=['POST'])
@login_required
def new_part_approve_all():
    try:
        from new_part_workflow import approve_all_annotated
        data = request.get_json() or {}
        summary = approve_all_annotated(data.get('camera_view', 'LHS'), data.get('part_id', 'new_part_001'))
        if not summary.get('success', True) and summary.get('error'):
            return jsonify({'success': False, 'error': summary['error'], **summary})
        return jsonify({'success': True, 'message': 'Labels saved. Training can start.', **summary})
    except Exception as e:
        print(e)
        return jsonify({'success': False, 'error': 'Unable to confirm labels.'})


@app.route('/new_part/boxes', methods=['GET', 'POST'])
@login_required
def new_part_boxes():
    try:
        from new_part_workflow import read_label_file, save_label_file, load_manifest, view_class_names
        if request.method == 'GET':
            view = request.args.get('camera_view', 'LHS')
            part_id = request.args.get('part_id', 'new_part_001')
            image = request.args.get('image')
            if not image:
                return jsonify({'success': False, 'error': 'No image detected.'})
            man = load_manifest(view, part_id)
            return jsonify({
                'success': True,
                'boxes': read_label_file(view, part_id, image),
                'classes': man.get('classes') or view_class_names(view),
            })
        data = request.get_json() or {}
        view = data.get('camera_view', 'LHS')
        part_id = data.get('part_id', 'new_part_001')
        image = data.get('image')
        boxes = data.get('boxes') or []
        if not image:
            return jsonify({'success': False, 'error': 'No image detected.'})
        save_label_file(view, part_id, image, boxes)
        return jsonify({'success': True, 'message': 'Annotation saved.'})
    except Exception as e:
        print(e)
        return jsonify({'success': False, 'error': 'Unable to save annotation.'})


@app.route('/new_part/verify', methods=['POST'])
@login_required
def new_part_verify():
    try:
        from new_part_workflow import set_verify
        data = request.get_json() or {}
        summary = set_verify(
            data.get('camera_view', 'LHS'),
            data.get('part_id', 'new_part_001'),
            data.get('image'),
            data.get('status'),
        )
        return jsonify({'success': True, **summary})
    except Exception as e:
        print(e)
        return jsonify({'success': False, 'error': str(e) if 'approv' in str(e).lower() or 'verif' in str(e).lower() else 'Unable to verify annotation.'})


@app.route('/models/registry')
def models_registry():
    from new_part_workflow import load_registry
    return jsonify({'success': True, 'views': load_registry()})


@app.route('/models/rollback', methods=['POST'])
@login_required
def models_rollback():
    try:
        from new_part_workflow import rollback_model
        data = request.get_json() or {}
        return jsonify(rollback_model(data.get('camera_view', 'LHS')))
    except Exception as e:
        print(e)
        return jsonify({'success': False, 'error': 'Rollback failed. Previous model was kept.'})


def _florence_enabled():
    """Feature flag for experimental Florence-2 test mode only."""
    env = os.environ.get("ENABLE_FLORENCE_TEST")
    if env is not None:
        return env.strip().lower() in ("1", "true", "yes", "on")
    try:
        from florence2 import is_enabled
        return is_enabled()
    except Exception as e:
        print(f"[Florence-2] Flag check failed (production inspection continues): {e}")
        return False


def _optional_yolo_compare(filepath, camera_view, model_path, img_size, confidence):
    """Run existing YOLO+ROI on the same image for comparison. Never raises."""
    try:
        import time as _time
        from ultralytics import YOLO
        frame = cv2.imread(filepath)
        if frame is None:
            return None
        model_path = select_station_model(camera_view, model_path, "view")
        if not model_path or not os.path.isfile(model_path):
            return {"error": "Existing model not found"}
        t0 = _time.perf_counter()
        model = YOLO(model_path)
        view_cfg = get_view_detection_config(camera_view)
        auto_imgsz = get_inference_imgsz(model_path, img_size, frame.shape)
        if view_cfg.get("imgsz_default"):
            auto_imgsz = max(auto_imgsz, int(view_cfg["imgsz_default"]))
        if confidence is None:
            confidence = view_cfg.get("conf_default", 0.01)
        try:
            import torch
            yolo_device = "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            yolo_device = "cpu"
        annotated, cps, dets, counts, verdict, _, _ = inspect_frame_yolo(
            frame, model, camera_view, conf=float(confidence), imgsz=auto_imgsz)
        ms = round((_time.perf_counter() - t0) * 1000.0, 1)
        return {
            "detections": dets,
            "checkpoint_results": cps,
            "counts": counts,
            "verdict": verdict,
            "inference_time_ms": ms,
            "device": yolo_device,
            **public_model_fields(model_path),
        }
    except Exception as e:
        print(f"[Florence-2] Existing-model compare skipped: {e}")
        return {"error": str(e)}


@app.route("/florence2/status")
def florence2_status():
    """Experimental Florence-2 status. Production inspection is independent."""
    enabled = _florence_enabled()
    payload = {
        "success": True,
        "enabled": enabled,
        "mode": "FLORENCE-2 EXPERIMENTAL / NEW-PART TEST MODE",
        "production_mode": "PRODUCTION INSPECTION",
        "loaded": False,
        "message": "Florence-2 test mode disabled" if not enabled else "Florence-2 test mode enabled",
    }
    if not enabled:
        return jsonify(payload)
    try:
        from florence2 import get_service
        payload.update(get_service().status())
        payload["success"] = True
        payload["enabled"] = True
    except Exception as e:
        payload["error"] = str(e)
        payload["message"] = f"Florence-2 unavailable: {e}"
        print(f"[Florence-2] Status error (inspection continues): {e}")
    return jsonify(public_tree(payload))


@app.route("/florence2/load", methods=["POST"])
def florence2_load():
    if not _florence_enabled():
        return jsonify({"success": False, "enabled": False, "error": "Florence-2 test mode disabled"})
    try:
        from florence2 import get_service
        st = get_service().load()
        return jsonify({"success": True, **st})
    except Exception as e:
        print(f"[Florence-2] Load failed (inspection continues): {e}")
        return jsonify({"success": False, "error": str(e), "enabled": True})


@app.route("/florence2/unload", methods=["POST"])
def florence2_unload():
    if not _florence_enabled():
        return jsonify({"success": False, "enabled": False, "error": "Florence-2 test mode disabled"})
    try:
        from florence2 import get_service
        return jsonify({"success": True, **get_service().unload()})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)})


@app.route("/florence2/run", methods=["POST"])
def florence2_run():
    """New-part Florence-2 test. Does not replace /detect production inspection."""
    if not _florence_enabled():
        return jsonify({"success": False, "enabled": False, "error": "Florence-2 test mode disabled"})
    try:
        from florence2 import get_service
        data = request.get_json() or {}
        filename = data.get("filename")
        if not filename:
            return jsonify({"success": False, "error": "No filename provided"})
        filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
        if not os.path.exists(filepath):
            return jsonify({"success": False, "error": "File not found"})
        camera_view = data.get("camera_view", "LHS")
        part_id = data.get("part_id", "new_part_001")
        show_boxes = bool(data.get("show_boxes", True))
        compare_existing = bool(data.get("compare_existing", True))
        yolo_payload = None
        if compare_existing:
            yolo_payload = _optional_yolo_compare(
                filepath,
                camera_view,
                data.get("model_path"),
                int(data.get("resolution", 640) or 640),
                data.get("confidence"),
            )
        svc = get_service()
        result = svc.run_test(
            filepath,
            part_id=part_id,
            camera_view=camera_view,
            show_boxes=show_boxes,
            compare_existing=compare_existing and isinstance(yolo_payload, dict) and "detections" in yolo_payload,
            yolo_payload=yolo_payload if isinstance(yolo_payload, dict) else None,
            image_id=os.path.splitext(filename)[0],
        )
        payload = {k: v for k, v in result.items() if k != "annotated_image"}
        img_bytes = result.get("annotated_image")
        if img_bytes:
            payload["detected_image"] = base64.b64encode(img_bytes).decode("utf-8")
        payload["success"] = True
        payload["existing_model"] = yolo_payload
        return jsonify(public_tree(payload))
    except Exception as e:
        print(f"[Florence-2] Run failed (inspection continues): {e}")
        import traceback
        traceback.print_exc()
        return jsonify({"success": False, "error": str(e)})


@app.route("/florence2/batch", methods=["POST"])
def florence2_batch():
    if not _florence_enabled():
        return jsonify({"success": False, "enabled": False, "error": "Florence-2 test mode disabled"})
    try:
        from florence2 import get_service
        data = request.get_json() or {}
        filenames = data.get("filenames") or []
        folder = data.get("folder")
        paths = []
        if folder:
            folder_path = folder if os.path.isabs(folder) else os.path.join(os.path.dirname(__file__), folder)
            if os.path.isdir(folder_path):
                for name in sorted(os.listdir(folder_path)):
                    if name.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp")):
                        paths.append(os.path.join(folder_path, name))
        for name in filenames:
            p = os.path.join(app.config["UPLOAD_FOLDER"], name)
            if os.path.isfile(p):
                paths.append(p)
        if not paths:
            return jsonify({"success": False, "error": "No test images provided"})
        svc = get_service()
        svc.load()
        out = svc.run_batch(
            paths,
            part_id=data.get("part_id", "new_part_001"),
            camera_view=data.get("camera_view", "LHS"),
            show_boxes=bool(data.get("show_boxes", True)),
            compare_existing=False,
        )
        out["success"] = True
        return jsonify(out)
    except Exception as e:
        print(f"[Florence-2] Batch failed (inspection continues): {e}")
        return jsonify({"success": False, "error": str(e)})


def _preload_analyze_model():
    try:
        print(f"Preloading analyze weights: {ANALYZE_WEIGHTS}", flush=True)
        load_detection_model(ANALYZE_WEIGHTS)
        print("Analyze weights ready", flush=True)
    except Exception as e:
        print(f"Analyze preload skipped: {e}")


if __name__ == '__main__':
    if os.environ.get('WERKZEUG_RUN_MAIN') == 'true':
        import threading
        threading.Thread(target=_preload_analyze_model, daemon=True).start()
    app.run(debug=config_debug, host=config_host, port=config_port, threaded=True)