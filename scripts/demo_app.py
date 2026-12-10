"""Interactive showcase dashboard launcher for PIG22 pig behavior detection & MOT tracking.

Features:
- Modern web dashboard UI (served locally with zero extra heavy dependencies)
- Default offline batch multi-tracker mode: run YOLO11s detection once, compare multiple MOT trackers,
  switch result videos cleanly on the same timeline, and view GT-free runtime/continuity telemetry
- Optional live single-tracker inference mode (never autostarted)
- Built-in test video presets (15~19) + local video/image upload
- Built-in formal PIG22 benchmark results dashboard (HOTA, IDF1, MOTA, IDSW, FP, FN)

Usage:
    python scripts/demo_app.py
    python scripts/demo_app.py --port 8765 --no-browser
"""

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from pigmot.demo.server import serve_demo  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="PIG22 Interactive MOT Benchmark & Showcase Web App")
    parser.add_argument("--weights", type=Path, default=REPO_ROOT / "weights" / "best.pt")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true", help="Do not open web browser automatically")
    args = parser.parse_args()

    serve_demo(
        weights_path=args.weights,
        host=args.host,
        port=args.port,
        open_browser=not args.no_browser,
    )


if __name__ == "__main__":
    main()
