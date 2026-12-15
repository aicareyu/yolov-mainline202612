#!/usr/bin/env python3
"""CLI batch test for experimental Florence-2 new-part mode (does not run production inspection)."""

import argparse
import glob
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from florence2 import get_service, is_enabled


def main():
    p = argparse.ArgumentParser(description="Florence-2 experimental new-part test")
    p.add_argument("--images", required=True, help="Image file, folder, or glob")
    p.add_argument("--part-id", default="new_part_001")
    p.add_argument("--view", default="LHS")
    p.add_argument("--mock", action="store_true")
    args = p.parse_args()
    if args.mock:
        os.environ["FLORENCE2_MOCK"] = "1"
    os.environ.setdefault("ENABLE_FLORENCE_TEST", "true")
    if not is_enabled():
        print("Florence-2 test mode disabled (ENABLE_FLORENCE_TEST=false)")
        return 1
    paths = []
    if os.path.isdir(args.images):
        for ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp"):
            paths.extend(glob.glob(os.path.join(args.images, ext)))
    elif "*" in args.images:
        paths = glob.glob(args.images)
    else:
        paths = [args.images]
    paths = sorted(paths)
    if not paths:
        print("No images found")
        return 1
    svc = get_service()
    print(svc.load())
    out = svc.run_batch(paths, part_id=args.part_id, camera_view=args.view)
    print(out["summary"].get("text", out["summary"]))
    return 0 if out["summary"].get("failed_runs", 1) == 0 else 2


if __name__ == "__main__":
    sys.exit(main())
