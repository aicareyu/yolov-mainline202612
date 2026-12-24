"""Flask routes for DINO new-part registration. YOLO routes are unchanged."""

import os
import secrets
import shutil
import uuid
from datetime import datetime

import cv2
from flask import jsonify, request, send_file, session
from werkzeug.utils import secure_filename

from dino.feature_extractor import get_extractor
from new_part.auth import (
    authenticate,
    can_edit,
    change_password,
    current_user,
    editor_required,
    login_required,
    password_version,
)
from new_part.embedding_manager import (
    append_references,
    delete_part,
    existing_ids,
    list_parts,
    load_metadata,
    next_checkpoint,
    next_part_id,
    part_dir,
    recalculate_embeddings,
    register_part,
    set_status,
    update_fields,
)
from new_part.logging_audit import audit
from new_part.validation import (
    MIN_LABELED_IMAGES,
    parse_annotation,
    sanitize_part_id,
    validate_box,
    validate_metadata,
    validate_references,
)

WORKSPACE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STAGING = os.path.join(WORKSPACE, "incoming_annotations", "dino_staging")


def _stage_dir(sid):
    path = os.path.join(STAGING, sid)
    os.makedirs(os.path.join(path, "images"), exist_ok=True)
    return path


def _refs_from_session(sid, boxes, default_label=""):
    img_dir = os.path.join(_stage_dir(sid), "images")
    default_label = (default_label or "").strip()
    refs = []
    for name, entry in (boxes or {}).items():
        box, label = parse_annotation(entry)
        label = (label or default_label).strip()
        path = os.path.join(img_dir, secure_filename(str(name)))
        if os.path.isfile(path) and validate_box(box):
            refs.append({"image_path": path, "bbox": [float(v) for v in box[:4]], "label": label})
    return refs


def register_dino_part_routes(app):
    secret_path = os.path.join(WORKSPACE, "config", "flask_secret.txt")
    env_secret = (os.environ.get("FLASK_SECRET_KEY") or "").strip()
    if env_secret:
        app.secret_key = env_secret
    elif os.path.isfile(secret_path):
        with open(secret_path, encoding="utf-8") as handle:
            app.secret_key = handle.read().strip() or secrets.token_hex(32)
    else:
        app.secret_key = secrets.token_hex(32)
        os.makedirs(os.path.dirname(secret_path), exist_ok=True)
        with open(secret_path, "w", encoding="utf-8") as handle:
            handle.write(app.secret_key)

    @app.route("/auth/login", methods=["POST"])
    def auth_login():
        data = request.get_json() or {}
        user = authenticate(data.get("username"), data.get("password"))
        if not user:
            return jsonify({"success": False, "error": "Invalid username or password."})
        session["username"] = user["username"]
        session["role"] = user["role"]
        session["password_version"] = password_version(user["username"])
        session.pop("active_project_id", None)
        session.pop("active_project_name", None)
        audit(user, "login")
        return jsonify({"success": True, **user})

    @app.route("/auth/password", methods=["POST"])
    @login_required
    def auth_password():
        data = request.get_json(silent=True)
        data = data if isinstance(data, dict) else {}
        user = current_user()
        status, problem = change_password(user["username"], data.get("current"), data.get("new"))
        if problem:
            return jsonify({"success": False, "error": problem}), status
        session["password_version"] = password_version(user["username"])
        audit(user, "changed the own password")
        return jsonify({"success": True})

    @app.route("/auth/logout", methods=["POST"])
    def auth_logout():
        audit(current_user(), "logout")
        session.clear()
        return jsonify({"success": True})

    @app.route("/auth/me")
    def auth_me():
        user = current_user()
        if not user:
            return jsonify({"success": True, "authenticated": False, "role": "guest"})
        return jsonify({"success": True, "authenticated": True, **user, "can_edit": can_edit(user)})

    @app.route("/dino/status")
    def dino_status():
        from dino.feature_extractor import extractor_status
        st = extractor_status()
        return jsonify({"success": True, **st, "production_untouched": True})

    @app.route("/dino/load", methods=["POST"])
    @login_required
    def dino_load():
        from dino.feature_extractor import get_extractor, extractor_status
        try:
            get_extractor()
            return jsonify({"success": True, **extractor_status()})
        except Exception as e:
            print(e)
            return jsonify({"success": False, "error": "Unable to load DINOv2."})

    @app.route("/dino/part/defaults")
    @login_required
    def dino_defaults():
        return jsonify({
            "success": True,
            "part_id": next_part_id(),
            "checkpoint": next_checkpoint(),
        })

    @app.route("/dino/part/list")
    @login_required
    def dino_list():
        rows = list_parts()
        slim = [{
            "part_id": r.get("part_id"),
            "part_name": r.get("part_name"),
            "model_name": r.get("model_name"),
            "checkpoint": r.get("checkpoint"),
            "images": r.get("images"),
            "threshold": r.get("threshold"),
            "status": r.get("status"),
            "camera_view": r.get("camera_view"),
            "updated": r.get("updated"),
            "similarity_stats": r.get("similarity_stats"),
        } for r in rows]
        return jsonify({"success": True, "parts": slim})

    @app.route("/dino/part/<part_id>")
    @login_required
    def dino_get(part_id):
        meta = load_metadata(sanitize_part_id(part_id))
        if not meta:
            return jsonify({"success": False, "error": "Part not found."})
        return jsonify({"success": True, "part": meta})

    @app.route("/dino/part/media/<part_id>/<kind>/<filename>")
    @login_required
    def dino_media(part_id, kind, filename):
        if kind not in ("reference_images", "crops"):
            return jsonify({"success": False, "error": "Invalid media."}), 400
        path = os.path.join(part_dir(sanitize_part_id(part_id)), kind, secure_filename(filename))
        if not os.path.isfile(path):
            return jsonify({"success": False, "error": "No image detected."}), 404
        return send_file(path)

    @app.route("/dino/session/create", methods=["POST"])
    @editor_required
    def dino_session_create():
        sid = datetime.now().strftime("%Y%m%d_%H%M%S_") + uuid.uuid4().hex[:8]
        _stage_dir(sid)
        return jsonify({"success": True, "session_id": sid})

    @app.route("/dino/session/upload", methods=["POST"])
    @editor_required
    def dino_session_upload():
        sid = request.form.get("session_id")
        if not sid:
            return jsonify({"success": False, "error": "Missing session."})
        dest = os.path.join(_stage_dir(sid), "images")
        saved = []
        files = request.files.getlist("files") or []
        if "file" in request.files:
            files.append(request.files["file"])
        for f in files:
            if not f or not f.filename:
                continue
            name = datetime.now().strftime("%H%M%S_%f_") + secure_filename(f.filename)
            path = os.path.join(dest, name)
            f.save(path)
            img = cv2.imread(path)
            if img is None:
                os.remove(path)
                continue
            saved.append({
                "file": name,
                "width": int(img.shape[1]),
                "height": int(img.shape[0]),
            })
        return jsonify({"success": True, "images": saved, "count": len(saved)})

    @app.route("/dino/session/images")
    @editor_required
    def dino_session_images():
        sid = request.args.get("session_id")
        folder = os.path.join(_stage_dir(sid), "images")
        names = sorted(n for n in os.listdir(folder) if n.lower().endswith(
            (".jpg", ".jpeg", ".png", ".bmp", ".webp")))
        return jsonify({"success": True, "images": names})

    @app.route("/dino/session/media/<sid>/<filename>")
    @editor_required
    def dino_session_media(sid, filename):
        path = os.path.join(_stage_dir(sid), "images", secure_filename(filename))
        if not os.path.isfile(path):
            return jsonify({"success": False, "error": "No image detected."}), 404
        return send_file(path)

    @app.route("/dino/part/register", methods=["POST"])
    @editor_required
    def dino_register():
        data = request.get_json() or {}
        part_id = sanitize_part_id(data.get("part_id"))
        part_label = (data.get("part_label") or data.get("label") or data.get("part_name") or "").strip()
        meta = {
            "part_id": part_id,
            "part_name": (data.get("part_name") or part_label).strip(),
            "part_label": part_label,
            "model_name": (data.get("model_name") or "EV_MODEL_A").strip(),
            "checkpoint": int(data.get("checkpoint") or next_checkpoint()),
            "description": data.get("description") or "",
            "orientation": data.get("orientation") or "",
            "threshold": float(data.get("threshold") or 0.80),
            "status": (data.get("status") or "active").lower(),
            "camera_view": (data.get("camera_view") or "LHS").upper(),
            "aggregation": data.get("aggregation") or "max",
        }
        errs = validate_metadata(meta, existing_ids=existing_ids(), require_unique=True)
        if not part_label:
            errs.append("Part label is required.")
        refs = _refs_from_session(data.get("session_id"), data.get("boxes") or {}, part_label)
        errs += validate_references(refs, min_images=MIN_LABELED_IMAGES, require_label=True)
        if errs:
            return jsonify({"success": False, "error": errs[0], "errors": errs, "labeled": len(refs), "required": MIN_LABELED_IMAGES})
        try:
            extractor = get_extractor()
            record = register_part(meta, refs, extractor)
        except Exception as e:
            print(e)
            return jsonify({"success": False, "error": "Unable to generate embeddings. Existing inspection is unchanged."})
        audit(current_user(), "Added " + part_id, images=record.get("images"),
              embeddings=record.get("embeddings"), status="SUCCESS")
        return jsonify({
            "success": True,
            "message": (
                f"{part_id} registered with label '{part_label}'. "
                "Click Update existing model to include this part in inspection. "
                "Offline model checkpoints 1–29 were not replaced."
            ),
            "part": {
                "part_id": record["part_id"],
                "part_name": record["part_name"],
                "images": record["images"],
                "embeddings": record["embeddings"],
                "similarity_stats": record.get("similarity_stats"),
                "threshold": record.get("threshold"),
                "status": record.get("status") or "READY",
                "checkpoint": record.get("checkpoint"),
                "part_label": record.get("part_label") or part_label,
            },
        })

    @app.route("/dino/part/preview", methods=["POST"])
    @editor_required
    def dino_preview():
        data = request.get_json() or {}
        refs = _refs_from_session(data.get("session_id"), data.get("boxes") or {}, data.get("part_label") or "")
        if len(refs) < 2:
            return jsonify({"success": False, "error": "Need at least two boxed and labeled images for a summary."})
        try:
            extractor = get_extractor()
            vecs = []
            for ref in refs:
                img = cv2.imread(ref["image_path"])
                vec, _ = extractor.embed_image_box(img, ref["bbox"])
                vecs.append(vec)
            from new_part.similarity import pairwise_stats
            stats = pairwise_stats(vecs)
        except Exception as e:
            print(e)
            return jsonify({"success": False, "error": "Unable to extract features."})
        return jsonify({"success": True, "images": len(refs), "embeddings": len(vecs), "stats": stats})

    @app.route("/dino/part/<part_id>/status", methods=["POST"])
    @editor_required
    def dino_part_set_status(part_id):
        data = request.get_json() or {}
        status = (data.get("status") or "").lower()
        if status not in ("active", "inactive"):
            return jsonify({"success": False, "error": "Status must be Active or Inactive."})
        meta = set_status(sanitize_part_id(part_id), status)
        audit(current_user(), f"{status} {part_id}")
        return jsonify({"success": True, "part": meta})

    @app.route("/dino/part/<part_id>/apply_to_model", methods=["POST"])
    @editor_required
    def dino_apply_to_model(part_id):
        pid = sanitize_part_id(part_id)
        meta = set_status(pid, "active")
        if not meta:
            return jsonify({"success": False, "error": "Register the part first."})
        audit(current_user(), "Apply to existing model " + pid)
        return jsonify({
            "success": True,
            "message": (
                f"{pid} ({meta.get('part_label') or meta.get('part_name')}) is now included in inspection "
                f"as extra checkpoint {meta.get('checkpoint')}. "
                "Existing offline model checkpoints 1–29 were not replaced."
            ),
            "part": meta,
        })

    @app.route("/dino/part/<part_id>/update", methods=["POST"])
    @editor_required
    def dino_update(part_id):
        meta = update_fields(sanitize_part_id(part_id), request.get_json() or {})
        audit(current_user(), "update " + part_id)
        return jsonify({"success": True, "part": meta})

    @app.route("/dino/part/<part_id>/delete", methods=["POST"])
    @editor_required
    def dino_delete(part_id):
        dest = delete_part(sanitize_part_id(part_id))
        audit(current_user(), "Deleted " + part_id, archive=dest)
        return jsonify({"success": True, "message": "Part archived. YOLO inspection is unchanged."})

    @app.route("/dino/part/<part_id>/recalculate", methods=["POST"])
    @editor_required
    def dino_recalc(part_id):
        meta = recalculate_embeddings(sanitize_part_id(part_id), get_extractor())
        audit(current_user(), "Recalculate " + part_id, embeddings=meta.get("embeddings"))
        return jsonify({"success": True, "part": meta})

    @app.route("/dino/part/<part_id>/add_images", methods=["POST"])
    @editor_required
    def dino_add_images(part_id):
        data = request.get_json() or {}
        refs = _refs_from_session(data.get("session_id"), data.get("boxes") or {}, data.get("part_label") or "")
        if not refs:
            return jsonify({"success": False, "error": "Draw a box and set a label on each new image."})
        meta = append_references(sanitize_part_id(part_id), refs, get_extractor())
        audit(current_user(), "Add images " + part_id, images=len(refs))
        return jsonify({"success": True, "part": meta})

    @app.route("/dino/debug", methods=["POST"])
    @login_required
    def dino_debug():
        data = request.get_json() or {}
        filename = data.get("filename")
        part_id = sanitize_part_id(data.get("part_id"))
        if not filename or not part_id:
            return jsonify({"success": False, "error": "Image and Part ID are required."})
        path = os.path.join(app.config.get("UPLOAD_FOLDER", "uploads"), filename)
        img = cv2.imread(path)
        if img is None:
            return jsonify({"success": False, "error": "No image detected."})
        from new_part.inspection import debug_match
        return jsonify(debug_match(img, part_id))
