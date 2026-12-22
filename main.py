import re
import time
from datetime import datetime, timedelta
from pathlib import Path
from queue import Empty, Queue
from threading import Event, Lock, Thread

import cv2
import numpy as np
import torch
from flask import Flask, Response, send_from_directory
from torchvision import transforms
from waitress import serve

from modules.logging import CrowdLogger
from modules.model import fit_to_stride_8, load_csrnet_checkpoint

CKPT_PATH = "PartAmodel_best.pth.tar"
CAMERA_SOURCES = [
    {"id": "C077", "url": "hall-basket-20261221-124524/C077.mp4"},
    {"id": "C079", "url": "hall-basket-20261221-124524/C079.mp4"},
]

FLASK_HOST = "0.0.0.0"
FLASK_PORT = 8000
FLASK_THREADS = 4

FRAME_STRIDE = 10
MAX_SIDE = 960
STREAM_FPS_DELAY = 0.08 
JPEG_QUALITY = 80
SNAPSHOT_DIR = Path("logs/snapshots")

ENTER_THRESHOLD = 150.0
EXIT_THRESHOLD = 110.0
ENTER_FRAMES = 3
EXIT_FRAMES = 5
EMA_ALPHA = 0.35

SERVER_TZ_NAME = "Asia/Jakarta"

try:
    from zoneinfo import ZoneInfo

    SERVER_TZ = ZoneInfo(SERVER_TZ_NAME)
except ImportError:
    SERVER_TZ = datetime.now().astimezone().tzinfo

stop_event = Event()
ai_lock = Lock()

input_queues: list[Queue] = []
output_queues: list[Queue] = []
latest_frames: list[np.ndarray | None] = []
latest_locks: list[Lock] = []
camera_ids: list[str] = []

app = Flask(__name__)


def parse_start_time_from_source(source: str) -> datetime | None:
    if "://" in source:
        return None
    match = re.search(r"(\d{8})-(\d{6})", source)
    if not match:
        return None
    dt = datetime.strptime(f"{match.group(1)}{match.group(2)}", "%Y%m%d%H%M%S")
    return dt.replace(tzinfo=SERVER_TZ)


def open_capture(source: str) -> cv2.VideoCapture:
    if "://" in source:
        return cv2.VideoCapture(source, cv2.CAP_FFMPEG)
    return cv2.VideoCapture(source)


def push_latest(q: Queue, item) -> None:
    if q.full():
        try:
            q.get_nowait()
            q.task_done()
        except Empty:
            pass
    q.put(item)


def reader_worker(cam_idx: int, cam_id: str, source: str, in_q: Queue) -> None:
    start_time = parse_start_time_from_source(source)
    cap = open_capture(source)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frame_idx = 0
    backoff = 0.5

    while not stop_event.is_set():
        ok, frame = cap.read()
        if not ok:
            cap.release()
            print(f"[WARN] Reconnecting {cam_id} in {backoff:.1f}s...")
            time.sleep(backoff)
            backoff = min(backoff * 1.5, 5.0)
            cap = open_capture(source)
            fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
            continue

        backoff = 0.5
        if frame_idx % FRAME_STRIDE == 0:
            ts = (
                (start_time + timedelta(seconds=frame_idx / fps)).isoformat()
                if start_time is not None
                else datetime.now(SERVER_TZ).isoformat()
            )
            push_latest(in_q, (frame_idx, ts, frame))
        frame_idx += 1

    cap.release()


def shared_ai_worker() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    model = load_csrnet_checkpoint(CKPT_PATH, device)
    model.eval()

    logger = CrowdLogger(
        alerts_json_path="logs/active_alerts.json",
        events_jsonl_path="logs/alert_events.jsonl",
        enter_threshold=ENTER_THRESHOLD,
        exit_threshold=EXIT_THRESHOLD,
        enter_frames=ENTER_FRAMES,
        exit_frames=EXIT_FRAMES,
        ema_alpha=EMA_ALPHA,
    )

    preprocess = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
    n_cams = len(camera_ids)
    idx = 0

    with torch.no_grad():
        while not stop_event.is_set():
            did_work = False
            for cam_i in range(n_cams):
                current = (idx + cam_i) % n_cams
                in_q = input_queues[current]
                out_q = output_queues[current]
                cam_id = camera_ids[current]

                try:
                    _, ts, frame = in_q.get_nowait()
                except Empty:
                    continue

                did_work = True
                h, w = frame.shape[:2]

                with ai_lock:
                    inp_frame = fit_to_stride_8(frame, MAX_SIDE)
                    rgb = cv2.cvtColor(inp_frame, cv2.COLOR_BGR2RGB)
                    inp = preprocess(rgb).unsqueeze(0).to(device)
                    density = model(inp).squeeze().detach().cpu().numpy()

                density = np.maximum(density, 0.0)
                est_count = float(density.sum())

                heat_small = cv2.resize(density, (160, 90), interpolation=cv2.INTER_CUBIC)
                heat_small = cv2.GaussianBlur(heat_small, (0, 0), sigmaX=2.0, sigmaY=2.0)
                heat = cv2.resize(heat_small, (w, h), interpolation=cv2.INTER_LINEAR)

                heat_log = np.log1p(np.maximum(heat, 0.0))
                vmax = float(np.percentile(heat_log, 85.0)) if heat_log.size else 0.0
                norm = (
                    np.clip(heat_log / vmax, 0.0, 1.0)
                    if vmax > 1e-6
                    else np.zeros_like(heat_log)
                )
                norm_gamma = norm ** 0.5

                heat_color = cv2.applyColorMap(
                    (norm_gamma * 255).astype(np.uint8), cv2.COLORMAP_JET
                )
                noise_floor = 0.08 * vmax
                alpha = np.where(
                    heat_log > noise_floor,
                    np.clip(0.20 + 0.55 * norm_gamma, 0.0, 0.75),
                    0.0,
                )[..., None]

                vis = (
                    frame.astype(np.float32) * (1.0 - alpha)
                    + heat_color.astype(np.float32) * alpha
                ).astype(np.uint8)

                info = logger.log_inference(
                    camera_id=cam_id,
                    raw_count=est_count,
                    timestamp=ts,
                )

                is_crowd = info["status"] == "CROWD"
                color = (0, 0, 255) if is_crowd else (255, 255, 255)
                cv2.putText(
                    vis,
                    f"{cam_id} | Status:{info['status']} | Est. People: {info['ema_count']:.0f}",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.0,
                    color,
                    2,
                )

                snap_path_str = None
                if info["event"] == "ALERT_OPEN":
                    safe_ts = re.sub(r"[^0-9A-Za-z_-]", "", ts)[:19]
                    snap_path = SNAPSHOT_DIR / f"{cam_id}_{safe_ts}.jpg"
                    if cv2.imwrite(str(snap_path), vis):
                        snap_path_str = snap_path.as_posix()
                        logger.set_snapshot_path(cam_id, snap_path_str, updated_at=ts)
                        print(
                            f"[ALERT_OPEN] {cam_id} @ {ts} | "
                            f"EMA={info['ema_count']:.1f} | snap={snap_path_str}"
                        )
                    else:
                        print(
                            f"[ALERT_OPEN] {cam_id} @ {ts} | "
                            f"EMA={info['ema_count']:.1f} | FAILED write snap={snap_path}"
                        )

                with latest_locks[current]:
                    latest_frames[current] = vis
                push_latest(out_q, vis)
                in_q.task_done()

            idx = (idx + 1) % max(1, n_cams)
            if not did_work:
                time.sleep(0.02)


def serve_streaming(cam_idx: int):
    q = output_queues[cam_idx]
    while not stop_event.is_set():
        try:
            frame = q.get(timeout=1.0)
            q.task_done()
        except Empty:
            with latest_locks[cam_idx]:
                frame = latest_frames[cam_idx]
            if frame is None:
                continue

        resized = cv2.resize(frame, (640, 360))
        ok, jpg = cv2.imencode(
            ".jpg",
            resized,
            [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY],
        )
        if not ok:
            continue

        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n"
            + jpg.tobytes()
            + b"\r\n\r\n"
        )
        time.sleep(STREAM_FPS_DELAY)


@app.route("/")
def index():
    return send_from_directory(".", "dashboard.html")


@app.route("/dashboard.html")
def serve_dashboard():
    return send_from_directory(".", "dashboard.html")


@app.route("/feed/<int:i>")
def video_feed(i: int):
    if i < 0 or i >= len(output_queues):
        return "Invalid camera index", 404
    resp = Response(
        serve_streaming(i),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )
    resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    resp.headers["X-Accel-Buffering"] = "no"
    return resp


@app.route("/logs/<path:filename>")
def serve_logs(filename: str):
    return send_from_directory("logs", filename)


def main() -> None:
    for cam in CAMERA_SOURCES:
        camera_ids.append(cam["id"])
        input_queues.append(Queue(maxsize=2))
        output_queues.append(Queue(maxsize=2))
        latest_frames.append(None)
        latest_locks.append(Lock())

    for i, cam in enumerate(CAMERA_SOURCES):
        Thread(
            target=reader_worker,
            args=(i, cam["id"], cam["url"], input_queues[i]),
            daemon=True,
        ).start()

    Thread(target=shared_ai_worker, daemon=True).start()

    try:
        serve(app, host=FLASK_HOST, port=FLASK_PORT, threads=FLASK_THREADS)
    finally:
        stop_event.set()


if __name__ == "__main__":
    main()
