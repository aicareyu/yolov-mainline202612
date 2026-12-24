"""Simple role login for Operator / Maintenance / Admin. File-backed users."""

import hashlib
import json
import os
import secrets
import threading
from functools import wraps

from flask import jsonify, session
from werkzeug.security import check_password_hash, generate_password_hash

WORKSPACE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
USERS_FILE = os.environ.get("AIE_USERS_FILE") or os.path.join(WORKSPACE, "config", "users.json")
SHORTEST_PASSWORD, LONGEST_PASSWORD = 8, 200
_changing = threading.Lock()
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
    _save_users(users)
    return users


def _save_users(users):
    os.makedirs(os.path.dirname(USERS_FILE), exist_ok=True)
    tmp = f"{USERS_FILE}.{secrets.token_hex(4)}.tmp"
    with open(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w", encoding="utf-8") as f:
        json.dump(users, f, indent=2)
    os.replace(tmp, USERS_FILE)


def _matches(rec, password):
    """Accounts from before the password page keep their older hash until the password is changed."""
    if "salt" in rec:
        return secrets.compare_digest(_hash(password, rec["salt"]), rec.get("password_hash") or "")
    return check_password_hash(rec.get("password_hash") or "", password)


def change_password(username, current, new):
    """Returns (HTTP status, what is wrong), or (200, None) after the change."""
    if not isinstance(current, str) or not authenticate(username, current):
        return 403, "The current password is not right."
    if not isinstance(new, str) or not SHORTEST_PASSWORD <= len(new) <= LONGEST_PASSWORD or not new.strip():
        return 400, f"The new password needs {SHORTEST_PASSWORD} to {LONGEST_PASSWORD} characters."
    if new == current:
        return 400, "The new password is the same as the current one."
    with _changing:
        users = load_users()
        rec = users[username]
        rec.pop("salt", None)
        rec.update(password_hash=generate_password_hash(new), password_version=password_version(username, users) + 1)
        _save_users(users)
    return 200, None


def password_version(username, users=None):
    """Counts the changes. A sign-in from before a change ends."""
    return ((load_users() if users is None else users).get(username) or {}).get("password_version", 0)


def authenticate(username, password):
    users = load_users()
    rec = users.get((username or "").strip())
    if not rec:
        return None
    if not _matches(rec, password or ""):
        return None
    return {"username": rec["username"], "role": rec["role"]}


def current_user():
    name = session.get("username")
    role = session.get("role")
    if not name or not role or session.get("password_version", 0) != password_version(name):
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
