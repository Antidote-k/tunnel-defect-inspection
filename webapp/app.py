"""
Flask backend for Metro Tunnel Defect Inspection System.

Endpoints:
  POST /api/detect/image       — Upload & detect defects in image
  POST /api/detect/video       — Upload & process video
  GET  /api/camera/stream      — MJPEG camera stream with detection overlay
  POST /api/train/start        — Start training
  GET  /api/train/status       — Get training status & metrics
  POST /api/train/stop         — Stop training
  GET  /api/models             — List available weight files
  POST /api/upload_weights     — Browser multipart upload of a weights zip
  POST /api/download_weights   — Server-side download of a zip from a URL
                                 (works around Codespaces port-forward size cap)

Usage:
  python app.py
  → Open http://localhost:5000
"""

import os
import sys
import io
import json
import time
import threading
import queue
import base64
import zipfile
import shutil
import urllib.request
import urllib.error
import socket
from pathlib import Path
from datetime import datetime
from collections import deque

import numpy as np
import torch
from flask import Flask, render_template, request, jsonify, Response, send_file
from werkzeug.utils import secure_filename
from werkzeug.serving import make_server

# Lazy OpenCV import to avoid OpenCV/PyTorch ABI conflicts at startup.
# cv2 is only loaded when video/camera/image endpoints actually need it.
class _LazyCV2:
    def __getattr__(self, name):
        import cv2 as _cv2
        return getattr(_cv2, name)
cv2 = _LazyCV2()

# --- Path setup ---
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from models.tddnet import TDDNet
from models.tlcnet import DynamicTLCNet
from dataset import letterbox
from dataset_analyzer import inspect_dataset, find_datasets

# --- Flask app ---
app = Flask(__name__, template_folder='templates', static_folder='static')
app.config['MAX_CONTENT_LENGTH'] = 2 * 1024 * 1024 * 1024  # 2GB max upload (supports large weight bundles)
UPLOAD_DIR = Path(__file__).resolve().parent / 'uploads'
OUTPUT_DIR = BASE_DIR / 'outputs'
UPLOAD_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

# --- Global model state ---
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
TDDNET = None
TLCNET = None
CLASS_NAMES = ['裂缝', '渗漏水', '管片脱落', '扣件缺失', '扣件松动', '扣件断裂', '支架松脱', '异物侵限']
COLORS = [
    (0, 255, 0), (0, 255, 255), (255, 0, 0), (255, 255, 0),
    (255, 0, 255), (0, 128, 255), (255, 128, 0), (128, 255, 0),
]


def load_models():
    global TDDNET, TLCNET
    if TDDNET is None:
        try:
            print(f'Loading TDDNet on {DEVICE}...')
            TDDNET = TDDNet(num_classes=3).to(DEVICE)
            sd = torch.load(str(BASE_DIR / 'weights-TDDNet' / 'best_epoch_weights.pth'),
                            map_location=DEVICE, weights_only=True)
            TDDNET.load_backbone_weights(sd, verbose=False)
            TDDNET.eval()
            print('TDDNet loaded.')
        except Exception as e:
            # Weights are gitignored (large, proprietary); a fresh deploy without
            # them must still boot the server and serve the UI. Detection simply
            # reports "weights missing" until the weights are supplied.
            print(f'TDDNet not available (weights missing?): {e}')
            TDDNET = None

    if TLCNET is None:
        try:
            import warnings
            warnings.filterwarnings('ignore')
            torch.serialization.add_safe_globals([torch.nn.modules.loss.CrossEntropyLoss])
            TLCNET = DynamicTLCNet.from_checkpoint(
                str(BASE_DIR / 'weights-TLCNet' / 'TLCNet_onefold_final.pt'), DEVICE)
            TLCNET.eval()
            print('TLCNet loaded.')
        except Exception as e:
            print(f'TLCNet not available: {e}')
            TLCNET = None


# --- Detection logic ---

def _is_valid_frame(frame, min_size=100, min_std=3.0, max_extreme_ratio=0.95):
    """
    Reject frames that are clearly not usable for inference:
      - None / empty / too small
      - Nearly uniform (std too low) → lens covered / black frame
      - Decoder corruption with >95% saturated or zero pixels
    Returns (ok: bool, reason: str).
    """
    if frame is None or frame.size == 0:
        return False, 'no frame'
    h, w = frame.shape[:2]
    if h < min_size or w < min_size:
        return False, f'too small ({w}x{h})'
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    std = float(gray.std())
    if std < min_std:
        return False, f'black/uniform (std={std:.1f})'
    extreme = ((gray == 0) | (gray == 255)).sum() / gray.size
    if extreme > max_extreme_ratio:
        return False, f'corrupted ({extreme:.1%} extreme pixels)'
    return True, 'ok'


def detect_objects(image_bgr, conf_thres=0.25, iou_thres=0.45, max_det=300, min_box_size=3):
    """
    Run TDDNet on image, return detections.

    Includes sanity limits to prevent hallucination cascades on corrupted or
    adversarial inputs (e.g., a black/noise camera frame).
    """
    if TDDNET is None:
        raise RuntimeError('TDDNet 权重未加载（缺失 weights-TDDNet/best_epoch_weights.pth）。'
                           '请上传权重或设置 WEIGHTS_URL 环境变量后重启服务。')
    h0, w0 = image_bgr.shape[:2]
    img_pp, _, (dw, dh) = letterbox(image_bgr, 640, auto=False)
    inp = img_pp[:, :, ::-1].transpose(2, 0, 1).copy()
    inp = torch.from_numpy(inp).float().unsqueeze(0).to(DEVICE) / 255.0

    with torch.no_grad():
        preds = TDDNET(inp)

    all_dets = []
    for feat in preds:
        B, C, H, W = feat.shape
        na, no = TDDNET.na, TDDNET.no
        nc = no - 5
        stride_h = h0 / H
        stride_w = w0 / W

        feat = feat.view(B, na, no, H, W).permute(0, 1, 3, 4, 2)
        box = feat[..., :4].sigmoid()
        obj = feat[..., 4:5].sigmoid()
        cls = feat[..., 5:].sigmoid()

        gy, gx = torch.meshgrid(torch.arange(H, device=DEVICE),
                                torch.arange(W, device=DEVICE), indexing='ij')
        grid = torch.stack((gx, gy), -1).float()

        # Decode normalized center; scale wh by stride (anchor-free decode).
        box_xy = (box[..., :2] * 2 - 0.5 + grid) / torch.tensor([W, H], device=DEVICE)
        box_wh = (box[..., 2:4] * 2) ** 2 * torch.tensor([stride_w, stride_h], device=DEVICE)

        cls_score, cls_id = cls.max(dim=-1)
        score = obj.squeeze(-1) * cls_score
        mask = score > conf_thres

        if mask.any():
            x1 = (box_xy[..., 0] - box_wh[..., 0] / 2)
            y1 = (box_xy[..., 1] - box_wh[..., 1] / 2)
            x2 = (box_xy[..., 0] + box_wh[..., 0] / 2)
            y2 = (box_xy[..., 1] + box_wh[..., 1] / 2)

            indices = mask[0].nonzero(as_tuple=False)
            boxes = torch.stack([
                x1[0, indices[:, 0], indices[:, 1], indices[:, 2]],
                y1[0, indices[:, 0], indices[:, 1], indices[:, 2]],
                x2[0, indices[:, 0], indices[:, 1], indices[:, 2]],
                y2[0, indices[:, 0], indices[:, 1], indices[:, 2]],
                score[0, indices[:, 0], indices[:, 1], indices[:, 2]],
                cls_id[0, indices[:, 0], indices[:, 1], indices[:, 2]].float(),
            ], dim=-1)
            all_dets.append(boxes)

    if not all_dets:
        return []

    combined = torch.cat(all_dets, dim=0)

    # Per-input sanity: if the model is firing everywhere, the input is garbage.
    # Raise threshold dynamically and cap absolute number of boxes.
    raw_count = combined.shape[0]
    if raw_count > 500:
        # Garbage-in symptom: keep only the very strongest candidates.
        conf_thres = max(conf_thres, 0.6)
        combined = combined[combined[:, 4] > conf_thres]

    # NMS (torchvision-style, simple greedy IoU).
    if combined.numel() == 0:
        return []
    keep = _nms(combined[:, :4], combined[:, 4], iou_thres)
    combined = combined[keep]

    # Cap final detections and drop tiny boxes.
    if combined.shape[0] > max_det:
        combined = combined[torch.argsort(combined[:, 4], descending=True)[:max_det]]

    detections = []
    for x1, y1, x2, y2, conf, cid in combined.cpu().numpy():
        x1, y1, x2, y2 = map(float, [x1, y1, x2, y2])
        if (x2 - x1) < min_box_size or (y2 - y1) < min_box_size:
            continue
        detections.append({
            'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2,
            'confidence': float(conf), 'class_id': int(cid),
        })

    return detections


def _nms(boxes, scores, iou_threshold):
    """Greedy IoU NMS. boxes: [N,4], scores: [N]; returns indices to keep."""
    if boxes.numel() == 0:
        return torch.zeros(0, dtype=torch.long, device=boxes.device)
    order = scores.argsort(descending=True)
    keep = []
    while order.numel() > 0:
        i = order[0].item()
        keep.append(i)
        if order.numel() == 1:
            break
        xx1 = torch.maximum(boxes[i, 0], boxes[order[1:], 0])
        yy1 = torch.maximum(boxes[i, 1], boxes[order[1:], 1])
        xx2 = torch.minimum(boxes[i, 2], boxes[order[1:], 2])
        yy2 = torch.minimum(boxes[i, 3], boxes[order[1:], 3])
        inter = (xx2 - xx1).clamp(min=0) * (yy2 - yy1).clamp(min=0)
        area_i = (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1])
        area_o = (boxes[order[1:], 2] - boxes[order[1:], 0]) * (boxes[order[1:], 3] - boxes[order[1:], 1])
        iou = inter / (area_i + area_o - inter + 1e-16)
        idx = (iou <= iou_threshold).nonzero(as_tuple=False).squeeze(1)
        if idx.numel() == 0:
            break
        order = order[idx + 1]
    return torch.tensor(keep, dtype=torch.long, device=boxes.device)


def _iou(x1a, y1a, x2a, y2a, x1b, y1b, x2b, y2b):
    x1, y1 = max(x1a, x1b), max(y1a, y1b)
    x2, y2 = min(x2a, x2b), min(y2a, y2b)
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = (x2a - x1a) * (y2a - y1a)
    area_b = (x2b - x1b) * (y2b - y1b)
    return inter / (area_a + area_b - inter + 1e-8)


def _find_dir(root, name):
    """Return first directory named `name` under root (recursive), else None."""
    root = Path(root)
    for p in root.rglob(name):
        if p.is_dir():
            return p
    return None


def _safe_remove(path):
    """Best-effort removal that never raises.

    Some sandboxed environments intercept os.unlink and fail closed when no
    recycle bin is available; wrapping cleanup here keeps the upload response
    from 500-ing on a non-fatal temp-file cleanup.
    """
    try:
        p = Path(path)
        if p.is_dir():
            shutil.rmtree(str(p), ignore_errors=True)
        elif p.exists():
            p.unlink()
    except Exception:
        pass


def _restart_server(delay=2.0):
    """Restart this Flask process in place so freshly uploaded weights load.

    The restart happens in a background thread after `delay` seconds, giving
    the current HTTP response time to flush to the client first. The listening
    socket is closed first so the new process can bind the same port cleanly
    (avoids "address already in use" on restart).
    """
    def _do():
        time.sleep(delay)
        if _server is not None:
            try:
                _server.shutdown()
                _server.server_close()
            except Exception:
                pass
        # Replace this process image with a fresh run of the same script.
        os.execv(sys.executable, [sys.executable] + sys.argv)
    threading.Thread(target=_do, daemon=True).start()


def classify_crop(crop_bgr):
    """Classify cropped region with TLCNet."""
    if TLCNET is None or crop_bgr.size == 0:
        return -1, 0.0
    crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    crop_resized = cv2.resize(crop_rgb, (224, 224))
    inp = torch.from_numpy(crop_resized.transpose(2, 0, 1)).float().unsqueeze(0).to(DEVICE) / 255.0
    with torch.no_grad():
        logits = TLCNET(inp)
        prob = logits.softmax(1)
    return int(prob.argmax(1).item()), float(prob.max().item())


def draw_overlay(img, detections, line_width=2):
    """Draw detection boxes on BGR image."""
    for det in detections:
        x1, y1, x2, y2 = int(det['x1']), int(det['y1']), int(det['x2']), int(det['y2'])
        cls_id = det['class_id'] % len(COLORS)
        color = COLORS[cls_id]
        cv2.rectangle(img, (x1, y1), (x2, y2), color, line_width)
        label = f"{CLASS_NAMES[det['class_id'] % len(CLASS_NAMES)]} {det['confidence']:.2f}"
        cv2.putText(img, label, (x1, max(y1 - 8, 15)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, color, 2)
        if 'cls_conf' in det:
            cls_label = f"→ {['正常','病害'][det.get('cls_pred', 0)]} ({det['cls_conf']:.2f})"
            cv2.putText(img, cls_label, (x1, y2 + 18), cv2.FONT_HERSHEY_SIMPLEX,
                        0.4, (255, 255, 255), 1)
    return img


# ============================================================
#  Web Routes
# ============================================================

@app.route('/')
def index():
    return render_template('index.html')


# ============================================================
#  Detection API
# ============================================================

@app.route('/api/detect/image', methods=['POST'])
def detect_image():
    """Upload image, return detections + annotated image."""
    if 'file' not in request.files:
        return jsonify({'error': 'No file'}), 400
    file = request.files['file']
    img_bytes = file.read()
    img_array = np.frombuffer(img_bytes, np.uint8)
    img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
    if img is None:
        return jsonify({'error': 'Invalid image'}), 400

    h, w = img.shape[:2]
    load_models()
    if TDDNET is None:
        return jsonify({'error': 'TDDNet 权重未加载，无法检测。请放置 weights-TDDNet 权重或设置 WEIGHTS_URL 后重启服务。'}), 503
    detections = detect_objects(img)

    # Classify each detection
    for det in detections:
        x1, y1, x2, y2 = map(int, [det['x1'], det['y1'], det['x2'], det['y2']])
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        crop = img[y1:y2, x1:x2]
        cls_pred, cls_conf = classify_crop(crop)
        det['cls_pred'] = cls_pred
        det['cls_conf'] = cls_conf

    # Draw overlay
    result_img = draw_overlay(img, detections)

    # Encode to base64
    _, buffer = cv2.imencode('.jpg', result_img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    img_b64 = base64.b64encode(buffer).decode('utf-8')

    return jsonify({
        'detections': detections,
        'image': f'data:image/jpeg;base64,{img_b64}',
        'count': len(detections),
        'size': [w, h],
    })


@app.route('/api/detect/video', methods=['POST'])
def detect_video():
    """Upload video, process frames, return annotated video."""
    if 'file' not in request.files:
        return jsonify({'error': 'No file'}), 400
    file = request.files['file']
    video_path = str(UPLOAD_DIR / f'input_{int(time.time())}.mp4')
    file.save(video_path)

    load_models()
    if TDDNET is None:
        return jsonify({'error': 'TDDNet 权重未加载，无法检测。请放置 weights-TDDNet 权重或设置 WEIGHTS_URL 后重启服务。'}), 503
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    output_path = str(OUTPUT_DIR / f'result_{int(time.time())}.mp4')
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (frame_w, frame_h))

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    processed = 0
    detections_summary = []

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        processed += 1
        # Process every 3rd frame for speed
        if processed % 3 == 0:
            dets = detect_objects(frame)
            detections_summary.extend(dets)

        # Always draw latest detections
        if processed % 3 == 0 and dets:
            frame = draw_overlay(frame, dets)

        out.write(frame)

    cap.release()
    out.release()

    return jsonify({
        'video_url': f'/api/video/result/{Path(output_path).name}',
        'total_frames': total_frames,
        'processed': processed,
        'total_detections': len(detections_summary),
        'detections': detections_summary[:50],  # First 50 for preview
    })


@app.route('/api/video/result/<filename>')
def serve_video(filename):
    return send_file(str(OUTPUT_DIR / filename), mimetype='video/mp4')


# ============================================================
#  Camera Stream (MJPEG)
# ============================================================

camera_active = False
camera_lock = threading.Lock()


def _blank_jpeg(width=640, height=480):
    """Return a black JPEG placeholder when no frame is available."""
    arr = np.zeros((height, width, 3), dtype=np.uint8)
    _, jpeg = cv2.imencode('.jpg', arr, [cv2.IMWRITE_JPEG_QUALITY, 60])
    return jpeg.tobytes()


class CameraStream:
    """
    Asynchronous camera capture + detection stream.

    - Capture thread continuously reads frames at camera native FPS.
    - Detection runs in a background thread every `detect_interval` frames,
      so the MJPEG stream is never blocked by inference.
    - Source can be an int (local camera index) or a string URL
      (e.g. OpenMV H7 Plus: http://192.168.4.1:8080/?action=stream).
    """

    def __init__(self, src=0, detect_interval=5, conf_thres=0.4):
        self.src = src
        self.detect_interval = max(1, int(detect_interval))
        self.conf_thres = conf_thres

        # Use DirectShow on Windows for more stable local camera capture.
        if isinstance(src, int) and sys.platform == 'win32':
            self.cap = cv2.VideoCapture(src, cv2.CAP_DSHOW)
        else:
            self.cap = cv2.VideoCapture(src)
        if not self.cap.isOpened():
            raise RuntimeError(f'无法打开摄像头源: {src}')

        # Request MJPEG if possible; fall back to whatever the camera offers.
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
        # Prefer 640x480 for smooth streaming; camera may override.
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        self.lock = threading.Lock()
        self.running = True
        self.latest_jpeg = None
        self.last_detections = []
        self.frame_count = 0
        self.bad_frame_count = 0
        self.last_frame_ok = True
        self.last_bad_reason = ''
        self.detection_in_progress = False
        self.fps = 0.0
        self.last_frame_time = time.time()

        self.capture_thread = threading.Thread(target=self._capture_loop, daemon=True)
        self.capture_thread.start()

    def _capture_loop(self):
        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                time.sleep(0.005)
                continue

            ok, reason = _is_valid_frame(frame)
            with self.lock:
                self.last_frame_ok = ok
                self.last_bad_reason = reason
                if not ok:
                    self.last_detections = []  # don't keep stale detections on garbage input
            if not ok:
                self.bad_frame_count += 1
                annotated = self._draw_warning(frame, reason)
                self._push_jpeg(annotated)
                continue

            self.frame_count += 1

            # Trigger detection asynchronously every N frames.
            if self.frame_count % self.detect_interval == 0:
                if not self.detection_in_progress:
                    self.detection_in_progress = True
                    threading.Thread(
                        target=self._detect_once,
                        args=(frame.copy(),),
                        daemon=True
                    ).start()

            # Always draw overlay using the latest known detections.
            with self.lock:
                dets = list(self.last_detections)
            annotated = frame if not dets else draw_overlay(frame.copy(), dets, line_width=1)
            self._push_jpeg(annotated)

    def _draw_warning(self, frame, reason):
        """Return a BGR frame with a clear Chinese signal-abnormal overlay."""
        h, w = frame.shape[:2]
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, h), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
        text = f'摄像头信号异常: {reason}'
        cv2.putText(frame, text, (20, h // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.putText(frame, '已暂停检测，请检查摄像头', (20, h // 2 + 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        return frame

    def _push_jpeg(self, annotated):
        ok, jpeg = cv2.imencode('.jpg', annotated, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if ok:
            with self.lock:
                self.latest_jpeg = jpeg.tobytes()
                now = time.time()
                dt = now - self.last_frame_time
                self.fps = 1.0 / dt if dt > 1e-6 else 0.0
                self.last_frame_time = now

    def _detect_once(self, frame):
        try:
            if TDDNET is None:
                with self.lock:
                    self.last_detections = []
                return
            dets = detect_objects(frame, conf_thres=self.conf_thres)
            with self.lock:
                self.last_detections = dets
        except Exception as e:
            # Don't let a detection error (e.g. missing weights) kill the stream.
            print(f'[detect] skipped: {e}')
        finally:
            self.detection_in_progress = False

    def get_frame(self):
        with self.lock:
            return self.latest_jpeg

    def get_detections(self):
        with self.lock:
            return list(self.last_detections)

    def get_status(self):
        with self.lock:
            return {
                'frame_count': self.frame_count,
                'bad_frame_count': self.bad_frame_count,
                'fps': round(self.fps, 1),
                'detections_count': len(self.last_detections),
                'is_opened': self.cap.isOpened(),
                'frame_ok': self.last_frame_ok,
                'bad_reason': self.last_bad_reason,
            }

    def stop(self):
        self.running = False
        self.capture_thread.join(timeout=1.0)
        self.cap.release()


camera_stream = None


@app.route('/api/camera/start', methods=['POST'])
def camera_start():
    global camera_active, camera_stream
    load_models()
    data = request.get_json(silent=True) or {}
    src = data.get('source', 0)
    detect_interval = max(1, int(data.get('detect_interval', 5)))

    # Allow numeric strings from the frontend to be treated as camera indices.
    if isinstance(src, str) and src.isdigit():
        src = int(src)

    if camera_stream:
        camera_stream.stop()
        camera_stream = None

    try:
        camera_stream = CameraStream(src, detect_interval=detect_interval)
        camera_active = True
        return jsonify({
            'status': 'started',
            'source': src,
            'detect_interval': detect_interval,
        })
    except Exception as e:
        camera_active = False
        camera_stream = None
        return jsonify({'error': str(e)}), 500


@app.route('/api/camera/stop', methods=['POST'])
def camera_stop():
    global camera_active, camera_stream
    camera_active = False
    if camera_stream:
        camera_stream.stop()
        camera_stream = None
    return jsonify({'status': 'stopped'})


@app.route('/api/camera/stream')
def camera_stream_feed():
    def generate():
        global camera_active
        while camera_active and camera_stream:
            frame = camera_stream.get_frame()
            if frame is None:
                time.sleep(0.005)
                continue
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
            # Cap outgoing frame rate to ~30 fps to avoid saturating the link.
            time.sleep(0.03)
    return Response(generate(), mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/api/camera/detections')
def camera_detections():
    if camera_stream:
        status = camera_stream.get_status()
        status['detections'] = camera_stream.get_detections()
        return jsonify(status)
    return jsonify({'detections': [], 'fps': 0, 'frame_count': 0, 'detections_count': 0})


# ============================================================
#  Dataset API
# ============================================================

@app.route('/api/datasets')
def list_datasets():
    """List available training datasets (default zip + uploaded folders)."""
    return jsonify({'datasets': find_datasets(UPLOAD_DIR)})


@app.route('/api/dataset/inspect', methods=['POST'])
def dataset_inspect():
    """Inspect a dataset by path. Defaults to the built-in zip."""
    data = request.get_json(silent=True) or {}
    path = data.get('path') or str(BASE_DIR / '病害训练集+正常状态.zip')
    val_split = float(data.get('val_split', 0.2))
    seed = int(data.get('seed', 42))
    try:
        summary = inspect_dataset(path, val_split=val_split, seed=seed, max_samples=50)
        return jsonify(summary)
    except Exception as e:
        import traceback
        return jsonify({'error': str(e), 'detail': traceback.format_exc()}), 500


@app.route('/api/dataset/upload', methods=['POST'])
def dataset_upload():
    """Upload a new labeled dataset ZIP and extract it."""
    if 'file' not in request.files:
        return jsonify({'error': 'No file'}), 400
    file = request.files['file']
    if not file.filename.lower().endswith('.zip'):
        return jsonify({'error': 'Only ZIP archives are supported'}), 400

    name = secure_filename(request.form.get('name') or file.filename)
    stem = Path(name).stem or 'uploaded_dataset'
    extract_dir = UPLOAD_DIR / 'datasets' / stem
    extract_dir.mkdir(parents=True, exist_ok=True)

    zip_path = extract_dir / 'dataset.zip'
    file.save(zip_path)

    try:
        with zipfile.ZipFile(zip_path, 'r') as zf:
            zf.extractall(extract_dir)
    except Exception as e:
        return jsonify({'error': f'解压失败: {e}'}), 500

    try:
        summary = inspect_dataset(str(extract_dir), max_samples=50)
        summary['path'] = str(extract_dir)
        summary['name'] = stem
        return jsonify(summary)
    except Exception as e:
        import traceback
        return jsonify({'error': str(e), 'detail': traceback.format_exc()}), 500


# ============================================================
#  Training API
# ============================================================

training_state = {
    'running': False,
    'epoch': 0,
    'total_epochs': 0,
    'loss': 0.0,
    'history': [],       # list of {epoch, loss, lr}
    'progress': 0,
    'message': 'Idle',
    'thread': None,
    'run_dir': None,
    'dataset_path': None,
    'config': {},
    'start_time': None,
}


def _make_run_dir():
    """Create a timestamped training run directory."""
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    run_dir = OUTPUT_DIR / 'runs' / f'train_{stamp}'
    (run_dir / 'weights').mkdir(parents=True, exist_ok=True)
    return run_dir


@app.route('/api/train/start', methods=['POST'])
def train_start():
    global training_state
    if training_state['running']:
        return jsonify({'error': 'Training already running'}), 409

    params = request.json or {}
    dataset_path = params.get('dataset_path') or str(BASE_DIR / '病害训练集+正常状态.zip')
    if not Path(dataset_path).exists():
        return jsonify({'error': f'数据集不存在: {dataset_path}'}), 400

    run_dir = _make_run_dir()
    config = {
        'dataset_path': dataset_path,
        'epochs': int(params.get('epochs', 50)),
        'batch_size': int(params.get('batch_size', 2)),
        'lr': float(params.get('lr', 1e-4)),
        'img_size': int(params.get('img_size', 640)),
        'num_classes': int(params.get('num_classes', 3)),
        'freeze_backbone': bool(params.get('freeze_backbone', True)),
        'val_split': float(params.get('val_split', 0.2)),
        'seed': int(params.get('seed', 42)),
        'checkpoint_interval': int(params.get('checkpoint_interval', 10)),
        'started_at': datetime.now().isoformat(),
    }

    # Persist config before training starts
    with open(run_dir / 'config.json', 'w', encoding='utf-8') as f:
        json.dump(config, f, ensure_ascii=False, indent=2)

    training_state.update({
        'running': True,
        'epoch': 0,
        'total_epochs': config['epochs'],
        'loss': 0.0,
        'history': [],
        'progress': 0,
        'message': 'Initializing...',
        'run_dir': str(run_dir),
        'dataset_path': dataset_path,
        'config': config,
        'start_time': time.time(),
    })

    thread = threading.Thread(target=_run_training, args=(config, run_dir), daemon=True)
    thread.start()
    training_state['thread'] = thread

    return jsonify({'status': 'started', 'config': config, 'run_dir': str(run_dir)})


@app.route('/api/train/stop', methods=['POST'])
def train_stop():
    global training_state
    training_state['running'] = False
    training_state['message'] = 'Training stopped by user.'
    return jsonify({'status': 'stopped'})


@app.route('/api/train/status')
def train_status():
    return jsonify({
        'running': training_state['running'],
        'epoch': training_state['epoch'],
        'total_epochs': training_state['total_epochs'],
        'loss': training_state['loss'],
        'progress': training_state['progress'],
        'message': training_state['message'],
        'history': training_state['history'][-100:],  # Last 100 points
        'run_dir': training_state.get('run_dir'),
        'dataset_path': training_state.get('dataset_path'),
        'config': training_state.get('config', {}),
    })


@app.route('/api/train/runs')
def list_train_runs():
    """Return all persisted training runs sorted by time (newest first)."""
    runs_dir = OUTPUT_DIR / 'runs'
    runs = []
    if runs_dir.exists():
        for d in sorted(runs_dir.iterdir(), key=lambda x: x.stat().st_mtime, reverse=True):
            if not d.is_dir():
                continue
            cfg_path = d / 'config.json'
            summary_path = d / 'summary.json'
            cfg = {}
            if cfg_path.exists():
                try:
                    with open(cfg_path, 'r', encoding='utf-8') as f:
                        cfg = json.load(f)
                except Exception:
                    pass
            summary = {}
            if summary_path.exists():
                try:
                    with open(summary_path, 'r', encoding='utf-8') as f:
                        summary = json.load(f)
                except Exception:
                    pass
            weights = sorted((d / 'weights').glob('*.pth')) if (d / 'weights').exists() else []
            runs.append({
                'name': d.name,
                'path': str(d),
                'started_at': cfg.get('started_at'),
                'dataset_path': cfg.get('dataset_path'),
                'epochs': cfg.get('epochs'),
                'final_epoch': summary.get('final_epoch'),
                'final_loss': summary.get('final_loss'),
                'status': summary.get('status', 'unknown'),
                'weights': [{'name': w.name, 'path': str(w), 'size_mb': round(w.stat().st_size / (1024*1024), 1)} for w in weights],
            })
    return jsonify({'runs': runs})


def _save_history_csv(run_dir, history):
    csv_path = run_dir / 'history.csv'
    with open(csv_path, 'w', encoding='utf-8') as f:
        f.write('epoch,loss,box,obj,cls,lr\n')
        for row in history:
            f.write(f"{row['epoch']},{row['loss']},{row.get('box', '')},"
                    f"{row.get('obj', '')},{row.get('cls', '')},{row.get('lr', '')}\n")


def _run_training(config, run_dir):
    """Background training thread with self-contained model + persistence."""
    global training_state, TDDNET
    dataset_path = config['dataset_path']
    epochs = config['epochs']
    batch_size = config['batch_size']
    lr = config['lr']
    img_size = config['img_size']
    num_classes = config['num_classes']
    freeze_backbone = config['freeze_backbone']
    val_split = config['val_split']
    seed = config['seed']
    checkpoint_interval = config['checkpoint_interval']

    try:
        from torch.utils.data import DataLoader
        import torch.optim as optim
        import torch.nn as nn
        from dataset_analyzer import YOLODataset, inspect_dataset
        from yolo_loss import compute_yolo_loss

        device = DEVICE
        training_state['message'] = 'Loading dataset...'
        # Build dataloaders from selected dataset (zip or folder)
        train_ds = YOLODataset(dataset_path, img_size=img_size, augment=True,
                               mode='train', val_split=val_split, seed=seed)
        val_ds = YOLODataset(dataset_path, img_size=img_size, augment=False,
                             mode='val', val_split=val_split, seed=seed)
        if len(train_ds) == 0:
            raise RuntimeError('训练集中没有样本，请检查数据集路径和标签格式。')

        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                                  num_workers=0, pin_memory=False,
                                  collate_fn=train_ds.collate_fn)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                                num_workers=0, pin_memory=False,
                                collate_fn=val_ds.collate_fn)

        # Save dataset info for this run
        ds_summary = inspect_dataset(dataset_path, val_split=val_split, seed=seed, max_samples=50)
        with open(run_dir / 'dataset_info.json', 'w', encoding='utf-8') as f:
            json.dump(ds_summary, f, ensure_ascii=False, indent=2)

        # Detect the true class count from the dataset. The pretrained checkpoint
        # head may be a different size (e.g. 3-class); when the dataset has more
        # classes we rebuild the model with the correct head (backbone/necks load
        # from the checkpoint, only the detection heads re-initialize).
        ds_num_classes = int(ds_summary.get('num_classes', num_classes))
        if ds_num_classes > num_classes:
            print(f'[train] dataset has {ds_num_classes} classes but base model head is '
                  f'{num_classes}-class; re-initializing heads for {ds_num_classes} classes.')
            num_classes = ds_num_classes
            config['num_classes'] = num_classes

        # Ensure img_size is a multiple of the backbone's total stride (64) so the
        # FPN heads stay spatially aligned.
        if img_size % 64 != 0:
            img_size = max(64, (img_size // 64) * 64)
            config['img_size'] = img_size

        # Persist the (possibly updated) config so the run record reflects the
        # true class count and image size actually used for training, not the
        # defaults the request started with.
        with open(run_dir / 'config.json', 'w', encoding='utf-8') as f:
            json.dump(config, f, ensure_ascii=False, indent=2)

        training_state['message'] = 'Setting up model...'
        if TDDNET is None:
            load_models()

        # Fresh model instance for training so inference state is unaffected.
        # PyTorch raises on size mismatches even with strict=False, so we must
        # avoid copying the global model's heads when the class count differs.
        train_model = TDDNet(num_classes=num_classes, anchors_per_scale=3).to(device)
        if TDDNET is not None and getattr(TDDNET, 'num_classes', 0) == num_classes:
            # Same class count -> continue fine-tuning from the current model.
            train_model.load_state_dict(TDDNET.state_dict(), strict=False)
        else:
            # Different class count -> load the original pretrained backbone;
            # detection heads are re-initialized for the new class count.
            ckpt = BASE_DIR / 'weights-TDDNet' / 'best_epoch_weights.pth'
            if ckpt.exists():
                sd = torch.load(str(ckpt), map_location=device, weights_only=True)
                train_model.load_backbone_weights(sd, verbose=False)
            elif TDDNET is not None:
                train_model.load_state_dict(TDDNET.state_dict(), strict=False)

        if freeze_backbone:
            for name, param in train_model.named_parameters():
                if 'backbone' in name or 'stem' in name:
                    param.requires_grad = False

        optimizer = optim.AdamW([p for p in train_model.parameters() if p.requires_grad],
                                 lr=lr, weight_decay=1e-4)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        # Loss is computed by compute_yolo_loss (YOLOv5-style, target-aware).

        training_state['message'] = 'Training started.'
        train_model.train()
        best_loss = float('inf')

        for epoch in range(1, epochs + 1):
            if not training_state['running']:
                break
            # LR in effect for THIS epoch's updates (before the scheduler steps).
            epoch_lr = optimizer.param_groups[0]['lr']

            epoch_loss = 0.0
            n_batches = 0
            for batch_idx, (imgs, targets, paths) in enumerate(train_loader):
                if not training_state['running']:
                    break

                imgs = imgs.to(device)
                optimizer.zero_grad()
                preds = train_model(imgs)

                # Real YOLOv5-style loss that uses the labels (box / obj / cls),
                # so the model genuinely learns from the annotated dataset.
                loss, comp = compute_yolo_loss(
                    preds, targets, img_size, num_classes, train_model.na, device)
                if not torch.isfinite(loss):
                    raise RuntimeError(f'Non-finite loss at epoch {epoch}: {comp}')
                loss.backward()
                optimizer.step()
                last_comp = comp

                epoch_loss += loss.item()
                n_batches += 1
                training_state['message'] = f'Epoch {epoch}/{epochs} · Batch {batch_idx+1}/{len(train_loader)}'

            if n_batches == 0:
                continue

            scheduler.step()
            avg_loss = epoch_loss / n_batches

            if avg_loss < best_loss:
                best_loss = avg_loss
                torch.save(train_model.state_dict(), str(run_dir / 'weights' / 'best.pt'))

            training_state['epoch'] = epoch
            training_state['loss'] = avg_loss
            training_state['progress'] = int(epoch / epochs * 100)
            training_state['message'] = f'Epoch {epoch}/{epochs} completed'
            training_state['history'].append({
                'epoch': epoch,
                'loss': round(avg_loss, 4),
                'box': round(last_comp['box'], 4),
                'obj': round(last_comp['obj'], 4),
                'cls': round(last_comp['cls'], 4),
                'lr': epoch_lr,
            })
            _save_history_csv(run_dir, training_state['history'])

            # Periodic checkpoint
            if epoch % checkpoint_interval == 0 or epoch == epochs:
                ckpt_path = run_dir / 'weights' / f'epoch_{epoch:03d}.pth'
                torch.save(train_model.state_dict(), str(ckpt_path))

        # Final weights
        final_path = run_dir / 'weights' / 'last.pt'
        torch.save(train_model.state_dict(), str(final_path))

        # Update global inference model with best weights. Rebuild with the
        # trained class count so the detection heads match the fine-tuned weights.
        best_ckpt = run_dir / 'weights' / 'best.pt'
        if best_ckpt.exists() and TDDNET is not None:
            try:
                TDDNET = TDDNet(num_classes=num_classes, anchors_per_scale=3).to(DEVICE)
                TDDNET.load_state_dict(torch.load(str(best_ckpt), map_location=DEVICE, weights_only=True), strict=False)
            except Exception as e:
                print(f'[train] could not reload global model ({e}); keeping prior weights.')

        summary = {
            'status': 'completed',
            'final_epoch': training_state['epoch'],
            'final_loss': round(training_state['loss'], 6),
            'best_loss': round(best_loss, 6),
            'total_epochs': epochs,
            'dataset_path': dataset_path,
            'run_dir': str(run_dir),
            'finished_at': datetime.now().isoformat(),
        }
        with open(run_dir / 'summary.json', 'w', encoding='utf-8') as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)

        training_state['message'] = f"训练完成！已持久化到 {run_dir}"

    except Exception as e:
        import traceback
        err_detail = traceback.format_exc()
        print(err_detail)
        training_state['message'] = f'Error: {str(e)}'
        summary = {
            'status': 'error',
            'error': str(e),
            'run_dir': str(run_dir),
            'finished_at': datetime.now().isoformat(),
        }
        with open(run_dir / 'summary.json', 'w', encoding='utf-8') as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
    finally:
        training_state['running'] = False
        if TDDNET is not None:
            TDDNET.eval()
        try:
            train_ds.close()
        except Exception:
            pass
        try:
            val_ds.close()
        except Exception:
            pass


@app.route('/api/models')
def list_models():
    weight_dirs = [
        BASE_DIR / 'weights-TDDNet',
        BASE_DIR / 'weights-TLCNet',
        OUTPUT_DIR / 'checkpoints',
    ]
    models = []
    for d in weight_dirs:
        if d.exists():
            for f in sorted(d.iterdir()):
                if f.suffix in ('.pth', '.pt'):
                    size_mb = f.stat().st_size / (1024 * 1024)
                    models.append({
                        'name': f.name,
                        'path': str(f.relative_to(BASE_DIR)),
                        'size_mb': round(size_mb, 1),
                        'modified': datetime.fromtimestamp(f.stat().st_mtime).isoformat(),
                    })
    return jsonify({'models': models})


# ============================================================
#  Weights Install API (path A + B: web upload OR server-side download)
# ============================================================
#
#  Both endpoints feed the same shared installer:
#    POST /api/upload_weights    — multipart file upload from browser
#    POST /api/download_weights  — server pulls a URL (e.g. a GitHub Release
#                                  asset) so the user doesn't have to fight
#                                  the Codespaces port-forward upload size cap.
#
#  The installer:
#    1. extracts the zip to a tmp dir
#    2. locates weights-TDDNet/ and weights-TLCNet/ (recursively)
#    3. validates the required .pth / .pt files exist
#    4. moves them into the repo root (replacing any prior versions)
#    5. schedules a self-restart so the new weights are loaded
#
#  The download endpoint streams the response body to disk in chunks and
#  enforces the same MAX_CONTENT_LENGTH cap as the upload path, so a runaway
#  link can never OOM the process.

WEIGHTS_MAX_BYTES = 2 * 1024 * 1024 * 1024   # 2 GB
WEIGHTS_DOWNLOAD_TIMEOUT = 600              # seconds (10 min)


def _install_zip(zip_path, source='upload'):
    """Install weights from a zip on disk. Returns (status, http_code, payload).

    `source` is just a label for log/error messages ('upload' or 'download').
    On success, kicks off a background self-restart.
    """
    zip_path = Path(zip_path)
    stamp = int(time.time())
    tmp_dir = UPLOAD_DIR / f'weights_tmp_{stamp}'

    # 1) Extract.
    try:
        tmp_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(str(zip_path), 'r') as zf:
            zf.extractall(str(tmp_dir))
    except zipfile.BadZipFile as e:
        _safe_remove(zip_path)
        shutil.rmtree(str(tmp_dir), ignore_errors=True)
        return ('error', 400, {'error': f'ZIP 文件无效: {e}。请确认下载完整、未损坏。'})
    except Exception as e:
        _safe_remove(zip_path)
        shutil.rmtree(str(tmp_dir), ignore_errors=True)
        return ('error', 500, {'error': f'解压失败 ({source}): {e}'})

    # 2) Locate weight dirs.
    tdd_src = _find_dir(tmp_dir, 'weights-TDDNet')
    tlc_src = _find_dir(tmp_dir, 'weights-TLCNet')

    problems = []
    if tdd_src is None:
        problems.append('压缩包内缺少 weights-TDDNet 目录')
    elif not (tdd_src / 'best_epoch_weights.pth').exists():
        problems.append('weights-TDDNet/best_epoch_weights.pth 未找到')
    if tlc_src is None:
        problems.append('压缩包内缺少 weights-TLCNet 目录')
    elif not (tlc_src / 'TLCNet_onefold_final.pt').exists():
        problems.append('weights-TLCNet/TLCNet_onefold_final.pt 未找到')

    if problems:
        shutil.rmtree(str(tmp_dir), ignore_errors=True)
        _safe_remove(zip_path)
        return ('error', 400, {
            'error': '权重结构校验失败：' + '；'.join(problems),
            'hint': '请确认 ZIP 顶层（或任意子目录）包含 weights-TDDNet/ 与 weights-TLCNet/，'
                    '且分别含 best_epoch_weights.pth 与 TLCNet_onefold_final.pt。',
        })

    # 3) Move into place (remove any prior weights first).
    dest_tdd = BASE_DIR / 'weights-TDDNet'
    dest_tlc = BASE_DIR / 'weights-TLCNet'
    for dest in (dest_tdd, dest_tlc):
        if dest.exists():
            try:
                shutil.rmtree(str(dest))
            except Exception:
                try:
                    shutil.move(str(dest), str(dest.with_name(dest.name + f'.old_{stamp}')))
                except Exception:
                    pass
    shutil.move(str(tdd_src), str(dest_tdd))
    shutil.move(str(tlc_src), str(dest_tlc))

    # 4) Best-effort cleanup of temp artifacts.
    _safe_remove(zip_path)
    shutil.rmtree(str(tmp_dir), ignore_errors=True)

    # 5) Schedule restart so the new weights are loaded.
    _restart_server(delay=2.0)

    return ('ok', 200, {
        'status': 'ok',
        'message': '权重已安装到 weights-TDDNet / weights-TLCNet，服务将在约 2 秒后重启并加载模型。'
                   '重启期间页面会自动重连，稍后刷新即可看到 TDDNet / TLCNet 状态变为「就绪」。',
        'tddnet': 'weights-TDDNet/best_epoch_weights.pth',
        'tlcnet': 'weights-TLCNet/TLCNet_onefold_final.pt',
        'source': source,
    })


@app.route('/api/upload_weights', methods=['POST'])
def upload_weights():
    """
    Upload a ZIP containing weights-TDDNet/ and weights-TLCNet/ directories,
    install them into the correct locations, then restart the server so the
    models are (re)loaded.

    Expected ZIP layout (weights dirs may sit at the top level or nested):
        weights-TDDNet/best_epoch_weights.pth
        weights-TLCNet/TLCNet_onefold_final.pt
    """
    if 'file' not in request.files:
        return jsonify({'error': 'No file'}), 400
    file = request.files['file']
    if not file.filename.lower().endswith('.zip'):
        return jsonify({'error': '仅支持 ZIP 压缩包，请将两个权重目录打包为 ZIP 上传。'}), 400

    stamp = int(time.time())
    zip_path = UPLOAD_DIR / f'weights_upload_{stamp}.zip'
    file.save(str(zip_path))

    _, code, payload = _install_zip(zip_path, source='upload')
    return jsonify(payload), code


@app.route('/api/download_weights', methods=['POST'])
def download_weights():
    """
    Server-side download of a weights zip from a URL, then install.

    Request body (JSON):
        { "url": "https://github.com/<owner>/<repo>/releases/download/<tag>/<file>.zip" }

    The browser only sends a tiny JSON payload (a few hundred bytes), so this
    path bypasses the Codespaces port-forward upload size cap that breaks the
    multipart /api/upload_weights route for large weight bundles.
    """
    body = request.get_json(silent=True) or {}
    url = (body.get('url') or '').strip()
    if not url:
        return jsonify({'error': '请提供 url 字段，指向 weights-bundle.zip 的直链（如 GitHub Release asset URL）。'}), 400
    if not (url.startswith('http://') or url.startswith('https://')):
        return jsonify({'error': '仅支持 http(s) 链接。'}), 400

    # GitHub Release assets redirect (302) to a S3-backed download URL, and the
    # final URL exposes the file as attachment; urllib follows redirects by
    # default but does NOT propagate the User-Agent, which makes GH's edge
    # return 403 for "suspicious" downloads. Set a UA explicitly.
    req = urllib.request.Request(url, headers={'User-Agent': 'tunnel-defect-inspection/1.0'})

    stamp = int(time.time())
    zip_path = UPLOAD_DIR / f'weights_download_{stamp}.zip'
    bytes_done = 0
    try:
        socket.setdefaulttimeout(WEIGHTS_DOWNLOAD_TIMEOUT)
        with urllib.request.urlopen(req, timeout=WEIGHTS_DOWNLOAD_TIMEOUT) as resp:
            # Sanity check: Content-Length, if advertised.
            cl = resp.headers.get('Content-Length')
            if cl and cl.isdigit() and int(cl) > WEIGHTS_MAX_BYTES:
                return jsonify({
                    'error': f'远程文件过大: {int(cl)/1e6:.1f} MB（上限 {WEIGHTS_MAX_BYTES//1e6} MB）',
                    'hint': '请确认 URL 指向正确的 zip，而不是源码压缩包。',
                }), 400

            # Some hosting providers (e.g. Cloudflare) use chunked transfer
            # without Content-Length; we still stream to disk and cap on the fly.
            with open(str(zip_path), 'wb') as out:
                while True:
                    chunk = resp.read(1024 * 256)   # 256 KB
                    if not chunk:
                        break
                    bytes_done += len(chunk)
                    if bytes_done > WEIGHTS_MAX_BYTES:
                        out.close()
                        _safe_remove(zip_path)
                        return jsonify({
                            'error': f'下载超过 {WEIGHTS_MAX_BYTES//1e6} MB 上限，已中止。',
                        }), 400
                    out.write(chunk)
    except urllib.error.HTTPError as e:
        _safe_remove(zip_path)
        return jsonify({
            'error': f'下载失败: HTTP {e.code} {e.reason}',
            'hint': '请确认 URL 公开可访问（用浏览器试一下能否下载）。如果是 GitHub Release，注意选 "Assets" 下的文件链接，而不是 release 页面 URL。',
            'url': url,
        }), 502
    except urllib.error.URLError as e:
        _safe_remove(zip_path)
        return jsonify({'error': f'下载失败: {e.reason}（网络问题或 URL 无效）', 'url': url}), 502
    except (socket.timeout, TimeoutError):
        _safe_remove(zip_path)
        return jsonify({'error': f'下载超时（>{WEIGHTS_DOWNLOAD_TIMEOUT}s），请检查 URL 是否可访问。', 'url': url}), 504
    except Exception as e:
        _safe_remove(zip_path)
        return jsonify({'error': f'下载异常: {type(e).__name__}: {e}', 'url': url}), 500

    if bytes_done < 1024 * 1024:
        # < 1 MB: almost certainly an HTML error page rather than a zip.
        _safe_remove(zip_path)
        return jsonify({
            'error': f'下载内容仅 {bytes_done} 字节，不是有效 zip（可能是 HTML 错误页或登录墙）。',
            'hint': '请用浏览器直接打开 URL 验证；GitHub Release 需用 Assets 直链。',
        }), 400

    app.logger.info('download_weights: fetched %d bytes from %s', bytes_done, url)
    _, code, payload = _install_zip(zip_path, source='download')
    payload['bytes'] = bytes_done
    payload['url'] = url
    return jsonify(payload), code


@app.route('/api/stats')
def get_stats():
    """Return system stats."""
    return jsonify({
        'device': DEVICE,
        'tddnet_loaded': TDDNET is not None,
        'tlcnet_loaded': TLCNET is not None,
        'training_running': training_state['running'],
    })


# ============================================================
#  Startup
# ============================================================

# Server handle, used by the self-restart logic to free the port before exec.
_server = None


if __name__ == '__main__':
    # Port priority: CLI arg (--port N) > env PORT > default 5000.
    _port = int(os.environ.get('PORT', 5000))
    for _i, _arg in enumerate(sys.argv):
        if _arg == '--port' and _i + 1 < len(sys.argv):
            try:
                _port = int(sys.argv[_i + 1])
            except ValueError:
                pass

    print('=' * 60)
    print('  地铁多领域病害综合智能巡检系统')
    print('  Metro Tunnel Defect Inspection System')
    print('=' * 60)
    print(f'  Device: {DEVICE}')
    print(f'  Open: http://localhost:{_port}')
    print('=' * 60)

    # Preload models
    load_models()

    # Use werkzeug.serving.make_server + serve_forever (instead of app.run) so
    # we keep a handle on the listening socket. The weights-upload endpoint
    # shuts it down before a self-restart, preventing "address already in use".
    _server = make_server('0.0.0.0', _port, app, threaded=True)
    _server.serve_forever()
