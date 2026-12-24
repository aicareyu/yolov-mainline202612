"""Station settings loaded from the environment.

Secrets stay in the process environment. This module does not log their values.
"""

import logging
import os
from pathlib import Path

APP_ROOT = Path(__file__).resolve().parent


def load_env_file(path=None):
    """Load KEY=VALUE lines. Existing environment variables win."""
    env_path = Path(path) if path else APP_ROOT / ".env"
    if not env_path.is_file():
        return
    try:
        lines = env_path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if not key or key in os.environ:
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        os.environ[key] = value


def _text(name, default=""):
    value = os.environ.get(name)
    if value is None or value.strip() == "":
        return default
    return value.strip()


def _flag(name, default=True):
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def safe_error(exc):
    """Exception text with station secrets removed."""
    text = f"{type(exc).__name__}: {exc}"
    for name in ("POSTGRES_PASSWORD", "OPENAI_API_KEY", "FLASK_SECRET_KEY"):
        secret = os.environ.get(name) or ""
        if secret:
            text = text.replace(secret, "***")
    return text


load_env_file()

db_host = _text("POSTGRES_HOST", "localhost")
db_port = _text("POSTGRES_PORT", "5432")
db_name = _text("POSTGRES_DB", "yolo_detection")
db_user = _text("POSTGRES_USER", "postgres")
db_password = os.environ.get("POSTGRES_PASSWORD", "")

projects_root = str(Path(_text("AIE_PROJECTS_ROOT", str(APP_ROOT / "projects"))).expanduser())
model_dir = str(Path(_text("AIE_MODEL_DIR", str(APP_ROOT / "ws"))).expanduser())
upload_dir = str(Path(_text("AIE_UPLOAD_DIR", str(APP_ROOT / "uploads"))).expanduser())
video_dir = str(Path(upload_dir) / "videos")
results_dir = str(Path(_text("AIE_RESULTS_DIR", str(APP_ROOT / "results"))).expanduser())
results_video_dir = str(Path(results_dir) / "videos")
downloads_dir = str(APP_ROOT / "downloads")
incoming_dir = str(APP_ROOT / "incoming_annotations")
sqlite_path = str(APP_ROOT / "yolo_detection.db")
log_dir = str(Path(_text("AIE_LOG_DIR", str(APP_ROOT / "logs"))).expanduser())

host = _text("AIE_HOST", "0.0.0.0")
port = int(_text("AIE_PORT", "5000"))
debug = _flag("AIE_DEBUG", True)


def model_file(name):
    """Absolute path of a weight that already lives in the model directory."""
    return str(Path(model_dir) / name)


def resolve_model_path(requested, default):
    """Keep an existing file path. Treat auto/empty as the station default."""
    if requested is None:
        return default
    text = str(requested).strip()
    if text == "" or text == "auto":
        return default
    candidate = Path(text)
    if candidate.is_file():
        return str(candidate)
    named = Path(model_dir) / candidate.name
    if named.is_file():
        return str(named)
    rooted = APP_ROOT / text
    if rooted.is_file():
        return str(rooted)
    return str(candidate)


def configure_logging():
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("aie")
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    file_handler = logging.FileHandler(Path(log_dir) / "app.log", encoding="utf-8")
    file_handler.setFormatter(formatter)
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    logger.propagate = False
    return logger


logger = configure_logging()
logger.info(
    "Config loaded. postgres=%s:%s/%s user=%s sqlite=%s models=%s projects=%s",
    db_host,
    db_port,
    db_name,
    db_user,
    sqlite_path,
    model_dir,
    projects_root,
)
