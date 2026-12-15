"""Audit trail for new-part actions."""

import json
import os
from datetime import datetime

WORKSPACE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOG_PATH = os.path.join(WORKSPACE, "logs", "new_part_audit.jsonl")


def audit(user, action, **fields):
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    rec = {
        "time": datetime.now().isoformat(timespec="seconds"),
        "user": (user or {}).get("username") if isinstance(user, dict) else user,
        "action": action,
        **fields,
    }
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
    return rec
