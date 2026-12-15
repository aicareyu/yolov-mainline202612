#!/usr/bin/env python3
"""Run 3-month data retention cleanup. Schedule daily via cron."""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from data_retention import get_retention_days, run_retention_standalone

if __name__ == "__main__":
    # Prefer app DB helpers when Flask app is available
    try:
        import app as main_app
        from data_retention import cleanup_expired_records

        result = cleanup_expired_records(
            main_app.get_db_connection,
            main_app.return_db_connection,
            main_app.use_sqlite,
            main_app.app.config.get("UPLOAD_FOLDER"),
        )
    except Exception:
        result = run_retention_standalone()

    print(
        f"[data retention] keep {get_retention_days()} days — "
        f"removed {result['deleted_records']} records, "
        f"{result['deleted_files']} files (before {result['cutoff']})"
    )
    if result["errors"]:
        for err in result["errors"]:
            print(f"  error: {err}", file=sys.stderr)
        sys.exit(1)
