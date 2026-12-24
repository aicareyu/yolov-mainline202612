"""Import limits. Each value can be changed with an environment variable."""

import os
from dataclasses import dataclass

MB = 1024 * 1024


@dataclass(frozen=True)
class Limits:
    upload_bytes: int = 20 * 1024 * MB
    extracted_bytes: int = 50 * 1024 * MB
    files: int = 200_000
    ratio: int = 100
    json_bytes: int = 512 * MB
    free_bytes: int = 1024 * MB


def load_limits():
    return Limits(
        upload_bytes=_number("AIE_IMPORT_MAX_UPLOAD_MB", 20 * 1024) * MB,
        extracted_bytes=_number("AIE_IMPORT_MAX_EXTRACTED_MB", 50 * 1024) * MB,
        files=_number("AIE_IMPORT_MAX_FILES", 200_000),
        json_bytes=_number("AIE_IMPORT_MAX_JSON_MB", 512) * MB,
    )


def _number(name, default):
    try:
        value = int(os.environ.get(name) or default)
    except ValueError:
        return default
    return value if value > 0 else default
