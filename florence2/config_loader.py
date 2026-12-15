"""Florence-2 feature flag and configuration (does not affect production inspection)."""

import json
import os

WORKSPACE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG_PATH = os.path.join(WORKSPACE, "config", "florence2.json")

_DEFAULT = {
    "enable_florence_test": False,
    "model_id": "florence-community/Florence-2-base",
    "max_new_tokens": 1024,
    "max_image_dim": 1024,
    "use_mock": False,
    "results_dir": "results/florence2",
    "tasks": ["od", "caption", "dense_region_caption", "checkpoints"],
    "new_parts": {},
}


def load_florence_config():
    cfg = dict(_DEFAULT)
    if os.path.isfile(CONFIG_PATH):
        try:
            with open(CONFIG_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                cfg.update(data)
        except Exception as e:
            print(f"[Florence-2] Failed to read config: {e}")
    env_flag = os.environ.get("ENABLE_FLORENCE_TEST")
    if env_flag is not None:
        cfg["enable_florence_test"] = env_flag.strip().lower() in ("1", "true", "yes", "on")
    env_mock = os.environ.get("FLORENCE2_MOCK")
    if env_mock is not None:
        cfg["use_mock"] = env_mock.strip().lower() in ("1", "true", "yes", "on")
    env_model = os.environ.get("FLORENCE2_MODEL_ID")
    if env_model:
        cfg["model_id"] = env_model.strip()
    return cfg


def is_enabled():
    return bool(load_florence_config().get("enable_florence_test"))
