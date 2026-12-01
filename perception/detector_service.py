#!/usr/bin/env python3
"""
perception/detector_service.py — one YOLO model in one process, shared by several UAV agents (V2 multi-UAV runs).

Why: the project laptop has ~2 GB RAM; each agent that loads YOLOv8s in-process needs ~460 MB. With several UAVs flying the same
model, one service holds the weights once and the agents send it their frames. The service never sees poses, cells or fire truth:
pixels in, pixel boxes out. Box -> cell projection stays in the agent (perception/detector.py), exactly as in-process.

Wire format (localhost only): POST /predict, body = raw uint8 frame bytes (H x W x 3, BGR, C order), header X-Shape: "H,W,3".
Raw bytes, not JPEG: the agent already holds the decoded frame, and re-encoding would make the boxes differ from in-process inference.
Response JSON {"boxes": [[x1, y1, x2, y2, conf], ...], "ms": inference ms}. GET /info -> {"sha256", "weights", "conf", "imgsz", ...}.
Requests are served one at a time (one model, one lock).

    python3 perception/detector_service.py --weights W.pt --sha256 <hex> --conf 0.01 --port 8770
"""
import argparse
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from perception.detector import make_ultralytics_predictor, verify_weights  # noqa: E402

MAX_BODY = 64 * 1024 * 1024


def make_server(predict, info, host="127.0.0.1", port=8770):
    lock = threading.Lock()
    stats = {"n": 0, "ms": []}

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, obj):
            b = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            if self.path == "/info":
                return self._send(200, dict(info, served=stats["n"]))
            return self._send(404, {"error": "not found"})

        def do_POST(self):
            if self.path != "/predict":
                return self._send(404, {"error": "not found"})
            try:
                h, w, c = (int(x) for x in self.headers.get("X-Shape", "").split(","))
                n = int(self.headers.get("Content-Length", "0"))
                if c != 3 or h <= 0 or w <= 0 or n != h * w * c or n > MAX_BODY:
                    return self._send(400, {"error": "bad shape/length"})
                frame = np.frombuffer(self.rfile.read(n), np.uint8).reshape(h, w, c)
            except (ValueError, TypeError):
                return self._send(400, {"error": "bad request"})
            with lock:
                t0 = time.perf_counter()
                boxes = predict(frame)
                ms = (time.perf_counter() - t0) * 1000.0
                stats["n"] += 1
                stats["ms"].append(ms)
            return self._send(200, {"boxes": [[float(v) for v in xyxy] + [float(conf)] for xyxy, conf in boxes], "ms": round(ms, 1)})

    srv = ThreadingHTTPServer((host, port), H)
    srv.daemon_threads = True
    return srv, stats


class RemotePredictor:
    """Agent side: same call signature as make_ultralytics_predictor's predict(frame) -> [(xyxy, conf), ...]."""

    def __init__(self, url: str, timeout_s: float = 60.0):
        self.url, self.timeout_s = url.rstrip("/"), float(timeout_s)

    def info(self) -> dict:
        import urllib.request
        with urllib.request.urlopen(self.url + "/info", timeout=self.timeout_s) as r:
            return json.load(r)

    def __call__(self, frame):
        import urllib.request
        f = np.ascontiguousarray(frame, dtype=np.uint8)
        req = urllib.request.Request(self.url + "/predict", data=f.tobytes(),
                                     headers={"X-Shape": ",".join(str(x) for x in f.shape), "Content-Type": "application/octet-stream"})
        with urllib.request.urlopen(req, timeout=self.timeout_s) as r:
            out = json.load(r)
        return [(b[:4], b[4]) for b in out["boxes"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--sha256", default=None)
    ap.add_argument("--conf", type=float, required=True)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--nms-iou", type=float, default=0.7)
    ap.add_argument("--max-det", type=int, default=300)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--port", type=int, default=8770)
    a = ap.parse_args()
    sha = verify_weights(a.weights, a.sha256)
    predict = make_ultralytics_predictor(a.weights, a.conf, a.imgsz, a.nms_iou, a.max_det, a.threads)
    info = {"sha256": sha, "weights": os.path.abspath(a.weights), "conf": a.conf, "imgsz": a.imgsz, "nms_iou": a.nms_iou,
            "max_det": a.max_det, "threads": a.threads}
    srv, stats = make_server(predict, info, port=a.port)
    import signal
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    print(f"[detector_service] serving {os.path.basename(a.weights)} sha256={sha[:12]} conf>={a.conf} threads={a.threads} "
          f"on 127.0.0.1:{a.port}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        ms = sorted(stats["ms"])
        if ms:
            print(f"[detector_service] {stats['n']} frames, ms median={ms[len(ms) // 2]:.0f} max={ms[-1]:.0f}", flush=True)


if __name__ == "__main__":
    main()
