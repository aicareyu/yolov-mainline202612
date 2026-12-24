"""Simple role login for Operator / Maintenance / Admin. File-backed users."""

import hashlib
import json
import os
import secrets
from functools import wraps

from flask import jsonify, session

WORKSPACE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
USERS_FILE = os.path.join(WORKSPACE, "config", "users.json")
ROLES_CAN_EDIT = {"admin", "maintenance"}


def _hash(password, salt):
    return hashlib.sha256((salt + password).encode("utf-8")).hexdigest()


def default_users():
    """Build accounts only from environment passwords. Never writes a known password."""
    out = {}
    for username, role, env_name in (
        ("admin", "admin", "AIE_ADMIN_PASSWORD"),
        ("maintenance", "maintenance", "AIE_MAINTENANCE_PASSWORD"),
        ("operator", "operator", "AIE_OPERATOR_PASSWORD"),
    ):
        password = (os.environ.get(env_name) or "").strip()
        if not password:
            continue
        salt = secrets.token_hex(8)
        out[username] = {
            "username": username,
            "role": role,
            "salt": salt,
            "password_hash": _hash(password, salt),
        }
    return out


def load_users():
    if os.path.isfile(USERS_FILE):
        try:
            with open(USERS_FILE, encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict) and data:
                return data
        except Exception:
            pass
    users = default_users()
    if not users:
        return {}
    os.makedirs(os.path.dirname(USERS_FILE), exist_ok=True)
    tmp = USERS_FILE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(users, f, indent=2)
    os.replace(tmp, USERS_FILE)
    return users


def authenticate(username, password):
    users = load_users()
    rec = users.get((username or "").strip())
    if not rec:
        return None
    if _hash(password or "", rec.get("salt", "")) != rec.get("password_hash"):
        return None
    return {"username": rec["username"], "role": rec["role"]}


def current_user():
    name = session.get("username")
    role = session.get("role")
    if not name or not role:
        return None
    return {"username": name, "role": role}


def can_edit(user=None):
    user = user or current_user()
    return bool(user and user.get("role") in ROLES_CAN_EDIT)


def login_required(fn):
    @wraps(fn)
    def inner(*args, **kwargs):
        if not current_user():
            return jsonify({"success": False, "error": "Please sign in.", "auth": False}), 401
        return fn(*args, **kwargs)
    return inner


def editor_required(fn):
    @wraps(fn)
    def inner(*args, **kwargs):
        user = current_user()
        if not user:
            return jsonify({"success": False, "error": "Please sign in.", "auth": False}), 401
        if user.get("role") not in ROLES_CAN_EDIT:
            return jsonify({"success": False, "error": "Only maintenance or admin can change parts."}), 403
        return fn(*args, **kwargs)
    return inner
