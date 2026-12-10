"""Lightweight threaded HTTP server exposing the PIG22 showcase dashboard API."""

from __future__ import annotations

import json
import mimetypes
import socket
import time
import urllib.parse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict

from .engine import PigDemoEngine

STATIC_DIR = Path(__file__).resolve().parent / "static"


def find_available_port(host: str, preferred_port: int, tries: int = 25) -> int:
    for p in range(preferred_port, preferred_port + tries):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind((host, p))
                return p
            except OSError:
                continue
    return 0


def make_handler(engine: PigDemoEngine):
    class DemoHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            # Silence routine polling logs to keep console readable
            return

        def _send_bytes(
            self,
            data: bytes,
            content_type: str,
            status: int = HTTPStatus.OK,
            extra_headers: Dict[str, str] | None = None,
        ) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            self.end_headers()
            self.wfile.write(data)

        def _send_json(self, payload: Any, status: int = HTTPStatus.OK) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self._send_bytes(body, "application/json; charset=utf-8", status=status)

        def _read_json_body(self) -> Dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def do_GET(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path

            try:
                if path == "/" or path == "/index.html":
                    data = (STATIC_DIR / "index.html").read_bytes()
                    self._send_bytes(data, "text/html; charset=utf-8")
                    return

                if path.startswith("/static/"):
                    rel = path[len("/static/"):]
                    target = (STATIC_DIR / rel).resolve()
                    if STATIC_DIR.resolve() not in target.parents or not target.is_file():
                        self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)
                        return
                    mime, _ = mimetypes.guess_type(str(target))
                    self._send_bytes(target.read_bytes(), f"{mime or 'application/octet-stream'}; charset=utf-8")
                    return

                if path == "/api/info":
                    self._send_json(engine.get_system_info())
                    return

                if path == "/api/benchmark":
                    self._send_json(engine.get_benchmark_data())
                    return

                if path.startswith("/api/preview/"):
                    source_id = urllib.parse.unquote(path[len("/api/preview/"):])
                    jpg = engine.get_source_preview_jpeg(source_id)
                    self._send_bytes(jpg, "image/jpeg")
                    return

                if path.startswith("/api/batch/"):
                    parts = [urllib.parse.unquote(x) for x in path[len("/api/batch/"):].split("/")]
                    if len(parts) == 2 and parts[1] == "status":
                        self._send_json(engine.get_job_status(parts[0]))
                        return
                    if len(parts) == 4 and parts[1] == "frame":
                        jpg = engine.get_batch_frame_jpeg(parts[0], parts[2], int(parts[3]))
                        self._send_bytes(
                            jpg,
                            "image/jpeg",
                            extra_headers={"Cache-Control": "public, max-age=3600"},
                        )
                        return
                    if len(parts) == 4 and parts[1] == "meta":
                        self._send_json(engine.get_batch_frame_meta(parts[0], parts[2], int(parts[3])))
                        return
                    if len(parts) == 3 and parts[1] == "export_csv":
                        csv_text = engine.export_batch_csv(parts[0], parts[2])
                        data = ("\ufeff" + csv_text).encode("utf-8")
                        self._send_bytes(
                            data,
                            "text/csv; charset=utf-8",
                            extra_headers={
                                "Content-Disposition": f'attachment; filename="pig_stats_{parts[2]}_{parts[0]}.csv"'
                            },
                        )
                        return

                if path == "/api/live/stats":
                    with engine.live_lock:
                        self._send_json(engine.live_stats)
                    return

                if path == "/api/live/frame":
                    with engine.live_lock:
                        jpg = engine.live_latest_jpeg
                    if jpg is None:
                        self.send_response(HTTPStatus.NO_CONTENT)
                        self.send_header("Content-Length", "0")
                        self.end_headers()
                    else:
                        self._send_bytes(jpg, "image/jpeg")
                    return

                if path == "/api/live/mjpeg":
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    last_sent: bytes | None = None
                    try:
                        while True:
                            with engine.live_lock:
                                jpg = engine.live_latest_jpeg
                                running = engine.live_stats.get("running", False)
                            if jpg is not None and jpg is not last_sent:
                                last_sent = jpg
                                self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n")
                                self.wfile.write(f"Content-Length: {len(jpg)}\r\n\r\n".encode("ascii"))
                                self.wfile.write(jpg)
                                self.wfile.write(b"\r\n")
                                self.wfile.flush()
                            if not running and last_sent is not None:
                                break
                            time.sleep(0.04)
                    except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                        pass
                    return

                if path == "/api/live/export_csv":
                    trk, csv_text = engine.export_live_csv()
                    data = ("\ufeff" + csv_text).encode("utf-8")
                    self._send_bytes(
                        data,
                        "text/csv; charset=utf-8",
                        extra_headers={"Content-Disposition": f'attachment; filename="live_stats_{trk}.csv"'},
                    )
                    return

                self._send_json({"error": "Endpoint not found"}, status=HTTPStatus.NOT_FOUND)
            except KeyError as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.NOT_FOUND)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)

        def do_POST(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path

            try:
                if path == "/api/upload":
                    length = int(self.headers.get("Content-Length", "0"))
                    if length <= 0:
                        raise ValueError("空文件无法上传")
                    raw_name = self.headers.get("X-Filename", "upload.mp4")
                    filename = urllib.parse.unquote(raw_name)
                    payload = self.rfile.read(length)
                    meta = engine.save_uploaded_file(filename, payload)
                    self._send_json(meta)
                    return

                if path == "/api/batch/start":
                    body = self._read_json_body()
                    job = engine.start_batch_job(
                        source_id=str(body.get("source_id", "")),
                        trackers=list(body.get("trackers", [])),
                        conf_thres=float(body.get("conf_thres", 0.25)),
                        agnostic_nms=bool(body.get("agnostic_nms", True)),
                        max_frames=int(body.get("max_frames", 0)),
                        show_trails=bool(body.get("show_trails", True)),
                        show_conf=bool(body.get("show_conf", True)),
                    )
                    self._send_json({"run_id": job.run_id, "status": job.status})
                    return

                if path == "/api/batch/cancel":
                    engine.cancel_batch_job()
                    self._send_json({"ok": True})
                    return

                if path.startswith("/api/batch/") and path.endswith("/screenshot"):
                    run_id = urllib.parse.unquote(path[len("/api/batch/"): -len("/screenshot")])
                    body = self._read_json_body()
                    out_path = engine.save_batch_screenshot(
                        run_id=run_id,
                        tracker=str(body["tracker"]),
                        frame_1based=int(body["frame_idx"]),
                    )
                    self._send_json({"saved": str(out_path), "filename": out_path.name})
                    return

                if path == "/api/live/start":
                    body = self._read_json_body()
                    engine.start_live(
                        source_mode=str(body.get("source_mode", "video")),
                        source_id=body.get("source_id"),
                        tracker_name=str(body.get("tracker", "tracktrack")),
                        conf_thres=float(body.get("conf_thres", 0.25)),
                        agnostic_nms=bool(body.get("agnostic_nms", True)),
                        show_trails=bool(body.get("show_trails", True)),
                        show_conf=bool(body.get("show_conf", True)),
                        loop_video=bool(body.get("loop", True)),
                        camera_index=int(body.get("camera_index", 0)),
                    )
                    self._send_json({"ok": True})
                    return

                if path == "/api/live/pause":
                    paused = engine.toggle_live_pause()
                    self._send_json({"paused": paused})
                    return

                if path == "/api/live/stop":
                    engine.stop_live()
                    self._send_json({"ok": True})
                    return

                if path == "/api/live/screenshot":
                    out_path = engine.save_live_screenshot()
                    self._send_json({"saved": str(out_path), "filename": out_path.name})
                    return

                self._send_json({"error": "Endpoint not found"}, status=HTTPStatus.NOT_FOUND)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)

    return DemoHandler


def serve_demo(
    weights_path: Path,
    host: str = "127.0.0.1",
    port: int = 8765,
    open_browser: bool = True,
) -> None:
    import webbrowser

    chosen_port = find_available_port(host, port)
    if chosen_port == 0:
        raise RuntimeError(f"无法绑定端口 {port}~{port + 24}")

    engine = PigDemoEngine(weights_path=weights_path)
    httpd = ThreadingHTTPServer((host, chosen_port), make_handler(engine))
    url = f"http://{host}:{chosen_port}/"
    print(f"[DEMO] 群养生猪行为识别与多目标跟踪展示系统已启动: {url}", flush=True)
    if open_browser:
        webbrowser.open(url)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        engine.stop_live()
        httpd.server_close()
