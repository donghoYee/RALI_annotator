#!/usr/bin/env python3
"""
Laparoscopic Dataset Annotator  v3
====================================
변경 사항 (v3):
  - 슬라이더 3개 → 통합 타임라인 1개 (크롭+태스크+재생헤드 통합)
  - 오른쪽 하단 그래프: depth bar → 그리퍼 개폐각 실시간 라인 그래프
  - 바늘 포인트 MP4 저장: 흰 테두리 제거, 256×256 기준 직경 5px 스케일링
"""
from __future__ import annotations
import sys, os
import numpy as np
import cv2, h5py

import matplotlib
matplotlib.use("QtAgg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from scipy.spatial.transform import Rotation as SciR

from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QHBoxLayout, QVBoxLayout,
    QLabel, QPushButton, QSlider, QListWidget, QListWidgetItem,
    QGroupBox, QSplitter, QFileDialog, QMessageBox, QScrollArea,
    QStatusBar, QSizePolicy, QProgressDialog, QFrame, QGridLayout,
)
from PyQt6.QtCore import Qt, QTimer, pyqtSignal, QRect, QPoint
from PyQt6.QtGui import (
    QImage, QPixmap, QPainter, QPen, QBrush, QColor, QFont,
    QMouseEvent, QKeyEvent, QPalette, QPolygon,
)

# ─── 상수 ────────────────────────────────────────────────────────────────────

TASKS = ["needle_position", "insertion", "extraction", "pull"]
TASK_COLORS = {
    "needle_position": QColor(100, 149, 237),
    "insertion":       QColor(60,  179, 113),
    "extraction":      QColor(255, 165,   0),
    "pull":            QColor(220,  80,  80),
}
TASK_COLORS_MPL = {
    "needle_position": "#6495ED",
    "insertion":       "#3CB371",
    "extraction":      "#FFA500",
    "pull":            "#DC5050",
}

# ─── AnnotationState ─────────────────────────────────────────────────────────

class AnnotationState:
    def __init__(self, n: int):
        self.n = n
        self.crop_start: int = 0
        self.crop_end:   int = n - 1
        q = max(1, n // 4)
        self.boundaries: list[int] = [q, q * 2, q * 3]
        self.insertion_point:  tuple[float, float] | None = None
        self.extraction_point: tuple[float, float] | None = None

    def clamp(self):
        self.crop_start = max(0, min(self.crop_start, self.n - 1))
        self.crop_end   = max(self.crop_start, min(self.crop_end, self.n - 1))
        b = self.boundaries
        b[0] = max(self.crop_start + 1, min(b[0], self.crop_end))
        b[1] = max(b[0] + 1,           min(b[1], self.crop_end))
        b[2] = max(b[1] + 1,           min(b[2], self.crop_end))

    def task_for_step(self, step: int) -> str:
        b = self.boundaries
        if step < b[0]: return "needle_position"
        if step < b[1]: return "insertion"
        if step < b[2]: return "extraction"
        return "pull"


# ─── 경로 유틸 ───────────────────────────────────────────────────────────────

def compute_annotated_dir(data_dir: str) -> str:
    data_dir    = os.path.normpath(data_dir)          # trailing slash 제거 (macOS/Windows 공통)
    subset      = os.path.basename(data_dir)          # "phantom_trocar_0"
    grandparent = os.path.dirname(os.path.dirname(data_dir))  # ".../RALI"
    return os.path.join(grandparent, "annotated_datasets", subset)


def find_episodes(data_dir: str) -> list[dict]:
    try:
        files = set(os.listdir(data_dir))
    except FileNotFoundError:
        return []
    return [
        {"base": h[:-3], "h5": h,
         "mp4": (h[:-3] + ".mp4") if (h[:-3] + ".mp4") in files else None}
        for h in sorted(f for f in files if f.endswith(".h5"))
    ]


# ─── 어노테이션 H5 복원 ──────────────────────────────────────────────────────

def load_annotation_from_h5(path: str, n_original: int) -> AnnotationState | None:
    try:
        with h5py.File(path, "r") as f:
            cs    = int(f.attrs.get("annotation_original_crop_start", 0))
            ce    = int(f.attrs.get("annotation_original_crop_end",   n_original - 1))
            tasks = [t.decode() if isinstance(t, bytes) else str(t) for t in f["task"][:]]
            ir    = f.attrs.get("annotation_insertion_point")
            er    = f.attrs.get("annotation_extraction_point")
    except Exception:
        return None

    ann = AnnotationState(n_original)
    ann.crop_start = cs; ann.crop_end = ce
    # task 배열 → boundaries 역산
    bnds: list[int] = []
    prev = tasks[0]
    for i, t in enumerate(tasks[1:], 1):
        if t != prev and len(bnds) < 3:
            bnds.append(cs + i); prev = t
    while len(bnds) < 3:
        gap = (bnds[-1] if bnds else cs + 1 + ce) // 2
        bnds.append(min(gap, ce - 1))
    ann.boundaries       = bnds[:3]
    ann.insertion_point  = tuple(float(v) for v in ir) if ir is not None else None
    ann.extraction_point = tuple(float(v) for v in er) if er is not None else None
    ann.clamp()
    return ann


# ─── 프레임 유틸 ─────────────────────────────────────────────────────────────

def _center_crop_square(frame: np.ndarray) -> np.ndarray:
    h, w = frame.shape[:2]
    s = min(h, w)
    return frame[(h - s) // 2:(h + s) // 2, (w - s) // 2:(w + s) // 2]


def _draw_needle_points(
    frame: np.ndarray,
    ins:   tuple | None,
    ext:   tuple | None,
) -> np.ndarray:
    """
    흰 테두리 없이 순수 초록 원만 그린다.
    256×256 기준 직경 5px (반지름 2.5) → 프레임 크기에 비례 스케일.
    """
    out = frame.copy()
    h, w = out.shape[:2]
    radius = max(2, round(2.5 * w / 256))   # 720px → r≈7, 256px → r=2~3
    GREEN  = (0, 220, 0)                     # BGR, 흰 테두리 없음
    for pt in (ins, ext):
        if pt is None:
            continue
        px, py = int(pt[0] * w), int(pt[1] * h)
        cv2.circle(out, (px, py), radius, GREEN, -1, lineType=cv2.LINE_AA)
    return out


# ─── FrameCache ──────────────────────────────────────────────────────────────

class FrameCache:
    LIMIT = 180

    def __init__(self, mp4_path: str | None):
        self._cap: cv2.VideoCapture | None = None
        self._cache: dict[int, np.ndarray] = {}
        self._order: list[int] = []
        if mp4_path and os.path.exists(mp4_path):
            self._cap = cv2.VideoCapture(mp4_path)

    def get(self, fi: int) -> np.ndarray | None:
        if fi < 0 or self._cap is None:
            return None
        if fi in self._cache:
            self._order.remove(fi); self._order.append(fi)
            return self._cache[fi]
        self._cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ret, frame = self._cap.read()
        if not ret:
            return None
        frame = _center_crop_square(frame)
        if len(self._order) >= self.LIMIT:
            del self._cache[self._order.pop(0)]
        self._cache[fi] = frame; self._order.append(fi)
        return frame

    def frame_size(self) -> tuple[int, int]:
        if self._cap is None:
            return 640, 640
        w = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        s = min(w, h); return s, s

    def fps(self) -> float:
        if self._cap is None:
            return 30.0
        v = self._cap.get(cv2.CAP_PROP_FPS)
        return v if v > 0 else 30.0

    def release(self):
        if self._cap:
            self._cap.release(); self._cap = None


# ─── EpisodeLoader ───────────────────────────────────────────────────────────

class EpisodeLoader:
    def __init__(self, data_dir: str, ep: dict):
        self.ep = ep; self.data_dir = data_dir
        h5p  = os.path.join(data_dir, ep["h5"])
        mp4p = os.path.join(data_dir, ep["mp4"]) if ep["mp4"] else None
        with h5py.File(h5p, "r") as f:
            self.timestamp    = f["timestamp"][:]
            self.rcm_pos      = f["rcm_position"][:]
            self.rcm_quat_rel = f["rcm_quat_rel"][:]
            self.raw_quat     = f["raw_quat"][:]
            self.dist         = f["dist"][:]
            self.grip         = f["grip"][:]
            self.frame_idx    = f["frame_idx"][:]
            self.h5_attrs     = dict(f.attrs)
            self._extra: dict[str, np.ndarray] = {}
            def _col(name, obj):
                if isinstance(obj, h5py.Dataset):
                    self._extra[name] = obj[:]
            f.visititems(_col)
        self.n = len(self.timestamp)
        self.cache = FrameCache(mp4p)
        self.frame_size = self.cache.frame_size()
        self.fps = self.cache.fps()

    def get_frame(self, step: int) -> np.ndarray | None:
        return self.cache.get(int(self.frame_idx[step]))

    def release(self):
        self.cache.release()


# ─── Export ──────────────────────────────────────────────────────────────────

def save_annotated(loader, ann: AnnotationState, out_dir: str, progress_cb=None):
    os.makedirs(out_dir, exist_ok=True)
    base   = loader.ep["base"]
    out_h5 = os.path.join(out_dir, base + ".h5")
    out_mp4= os.path.join(out_dir, base + ".mp4")
    cs, ce = ann.crop_start, ann.crop_end + 1
    n, fi  = ce - cs, loader.frame_idx[cs:ce]

    needed: list[int] = []
    seen: set[int] = set()
    for v in fi:
        v = int(v)
        if v >= 0 and v not in seen:
            needed.append(v); seen.add(v)
    needed.sort()
    fi_remap = {old: new for new, old in enumerate(needed)}

    # MP4 — codec fallback for cross-platform compatibility
    # avc1 (H.264)  : macOS AVFoundation / Windows Media Foundation
    # mp4v (MPEG-4) : macOS / Linux / Windows(FFmpeg 포함 빌드)
    # XVID          : Windows fallback (.avi 로 확장자 변경)
    FW, FH = loader.frame_size
    writer: cv2.VideoWriter | None = None
    for _codec, _ext in [("avc1", ".mp4"), ("mp4v", ".mp4"), ("XVID", ".avi")]:
        _path   = os.path.splitext(out_mp4)[0] + _ext
        _fourcc = cv2.VideoWriter_fourcc(*_codec)
        _w      = cv2.VideoWriter(_path, _fourcc, loader.fps, (FW, FH))
        if _w.isOpened():
            writer  = _w
            out_mp4 = _path
            break
        _w.release()
    if writer is None:
        raise RuntimeError("MP4 VideoWriter를 열 수 없습니다. OpenCV 코덱 설정을 확인하세요.")
    cap_src = loader.cache._cap; own_cap = False
    if cap_src is None and loader.ep["mp4"]:
        cap_src = cv2.VideoCapture(os.path.join(loader.data_dir, loader.ep["mp4"]))
        own_cap = True

    current_pos = int(cap_src.get(cv2.CAP_PROP_POS_FRAMES)) if cap_src is not None else -1

    for idx, orig in enumerate(needed):
        if progress_cb:
            progress_cb(idx, len(needed) + 1, "MP4 작성 중...")
        if cap_src is not None:
            if current_pos != orig:
                if 0 < orig - current_pos <= 30:
                    for _ in range(orig - current_pos):
                        cap_src.grab()
                else:
                    cap_src.set(cv2.CAP_PROP_POS_FRAMES, orig)
                current_pos = orig

            ret, frame = cap_src.read()  
            current_pos += 1
            frame = _center_crop_square(frame) if ret else np.zeros((FH, FW, 3), np.uint8)
        else:
            frame = np.zeros((FH, FW, 3), np.uint8)
        writer.write(_draw_needle_points(frame, ann.insertion_point, ann.extraction_point))
    writer.release()
    if own_cap and cap_src:
        cap_src.release()

    # H5
    if progress_cb:
        progress_cb(len(needed), len(needed) + 1, "H5 작성 중...")
    new_fi = np.array([fi_remap.get(int(v), -1) for v in fi], dtype=np.int64)
    ts_out = loader.timestamp[cs:ce].copy(); ts_out -= ts_out[0]

    with h5py.File(out_h5, "w") as dst:
        for k, v in loader.h5_attrs.items():
            try: dst.attrs[k] = v
            except Exception: pass
        dst.attrs["annotation_original_crop_start"] = cs
        dst.attrs["annotation_original_crop_end"]   = ce - 1
        dst.attrs["annotation_original_n_steps"]    = loader.n
        if ann.insertion_point:
            dst.attrs["annotation_insertion_point"]  = list(ann.insertion_point)
        if ann.extraction_point:
            dst.attrs["annotation_extraction_point"] = list(ann.extraction_point)

        def _ds(name, data):
            dst.create_dataset(name, data=data, compression="gzip", compression_opts=4)

        _ds("timestamp",    ts_out)
        _ds("rcm_position", loader.rcm_pos[cs:ce])
        _ds("rcm_quat_rel", loader.rcm_quat_rel[cs:ce])
        _ds("raw_quat",     loader.raw_quat[cs:ce])
        _ds("dist",         loader.dist[cs:ce])
        _ds("grip",         loader.grip[cs:ce])
        _ds("frame_idx",    new_fi)

        skip = {"timestamp","rcm_position","rcm_quat_rel","raw_quat","dist","grip","frame_idx"}
        for name, arr in loader._extra.items():
            if name in skip: continue
            try: _ds(name, arr[cs:ce])
            except Exception: pass

        str_dt = h5py.string_dtype(encoding="utf-8")
        _ds("task", np.array([ann.task_for_step(s) for s in range(cs, ce)], dtype=str_dt))

        ip = np.tile(ann.insertion_point,  (n, 1)).astype(np.float32) if ann.insertion_point  else np.full((n, 2), np.nan, np.float32)
        ep = np.tile(ann.extraction_point, (n, 1)).astype(np.float32) if ann.extraction_point else np.full((n, 2), np.nan, np.float32)
        _ds("annotation/insertion_point",  ip)
        _ds("annotation/extraction_point", ep)

    if progress_cb:
        progress_cb(len(needed) + 1, len(needed) + 1, "완료")


# ─── VideoWidget ─────────────────────────────────────────────────────────────

class VideoWidget(QLabel):
    needle_clicked = pyqtSignal(float, float)

    def __init__(self):
        super().__init__()
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(360, 360)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setStyleSheet("background:#141414;")
        self._click_mode = False
        self._img_rect   = QRect()

    def set_click_mode(self, on: bool):
        self._click_mode = on
        self.setCursor(Qt.CursorShape.CrossCursor if on else Qt.CursorShape.ArrowCursor)

    def mousePressEvent(self, e: QMouseEvent):
        if self._click_mode and e.button() == Qt.MouseButton.LeftButton and not self._img_rect.isEmpty():
            rx = max(0., min(1., (e.position().x() - self._img_rect.x()) / self._img_rect.width()))
            ry = max(0., min(1., (e.position().y() - self._img_rect.y()) / self._img_rect.height()))
            self.needle_clicked.emit(rx, ry)
        super().mousePressEvent(e)

    def show_frame(self, bgr, ins=None, ext=None, click=False, task=""):
        W, H = self.width(), self.height()
        if bgr is None:
            pix = QPixmap(W, H); pix.fill(QColor(25, 25, 25))
            p = QPainter(pix); p.setPen(QColor(90, 90, 90))
            p.setFont(QFont("monospace", 13))
            p.drawText(pix.rect(), Qt.AlignmentFlag.AlignCenter, "No frame"); p.end()
            self.setPixmap(pix); self._img_rect = QRect(); return

        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        fh, fw = rgb.shape[:2]
        qi  = QImage(rgb.data, fw, fh, fw * 3, QImage.Format.Format_RGB888)
        src = QPixmap.fromImage(qi)
        scale = min(W / fw, H / fh)
        dw, dh = int(fw * scale), int(fh * scale)
        dx, dy = (W - dw) // 2, (H - dh) // 2
        self._img_rect = QRect(dx, dy, dw, dh)

        canvas = QPixmap(W, H); canvas.fill(QColor(20, 20, 20))
        p = QPainter(canvas)
        p.drawPixmap(self._img_rect, src)

        # 바늘 포인트 오버레이
        r = max(6, int(dw * 0.016))
        for pt, col, lbl in [(ins, QColor(0, 220, 0), "INS"), (ext, QColor(0, 200, 80), "EXT")]:
            if pt is None: continue
            px = int(dx + pt[0] * dw); py = int(dy + pt[1] * dh)
            p.setPen(QPen(col, 3)); p.setBrush(QColor(col.red(), col.green(), col.blue(), 160))
            p.drawEllipse(QPoint(px, py), r, r)
            if pt is ext:
                p.setPen(QPen(QColor(255,255,255), 1))
                p.drawLine(px - r + 2, py, px + r - 2, py)
                p.drawLine(px, py - r + 2, px, py + r - 2)
            p.setPen(QPen(QColor(255,255,255), 1))
            p.setFont(QFont("monospace", 8, QFont.Weight.Bold))
            p.drawText(px + r + 3, py + 4, lbl)

        if task:
            tcol = TASK_COLORS.get(task, QColor(200,200,200))
            p.fillRect(dx, dy, dw, 18, QColor(0,0,0,130))
            p.setPen(tcol); p.setFont(QFont("monospace", 9, QFont.Weight.Bold))
            p.drawText(dx + 5, dy + 13, task)

        if click:
            p.setPen(QPen(QColor(255,220,0), 2, Qt.PenStyle.DashLine))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRect(self._img_rect.adjusted(2, 2, -2, -2))
        p.end()
        self.setPixmap(canvas)


# ─── UnifiedTimeline ─────────────────────────────────────────────────────────

class UnifiedTimeline(QWidget):
    """
    슬라이더 1개로 통합:
      - 회색 핸들(◀/▶): crop 시작/끝
      - 흰색 핸들: 태스크 경계(NP→INS, INS→EXT, EXT→PULL)
      - 노란색 재생헤드: 클릭하거나 빈 공간 클릭으로 탐색
    """
    seek_requested   = pyqtSignal(int)          # step
    crop_changed     = pyqtSignal(int, int)     # crop_start, crop_end
    boundary_changed = pyqtSignal(int, int)     # idx, step

    # 핸들 종류
    _NONE = -1; _CS = 0; _CE = 1; _B0 = 2; _B1 = 3; _B2 = 4

    CROP_HW = 8    # crop handle half-width (px)
    BND_HW  = 5    # boundary handle half-width (px)
    HIT_TOL = 12   # hit tolerance

    def __init__(self):
        super().__init__()
        self.setFixedHeight(84)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setMouseTracking(True)
        self._n   = 1
        self._ann: AnnotationState | None = None
        self._cur = 0
        self._drag = self._NONE
        self._hover= self._NONE
        self._seek_drag = False   # True when dragging on empty space (seek)

    def set_state(self, n: int, ann: AnnotationState):
        self._n = max(1, n); self._ann = ann; self.update()

    def set_current(self, step: int):
        self._cur = step; self.update()

    def _sx(self, step: int) -> int:
        return int(step / max(self._n - 1, 1) * (self.width() - 1))

    def _xs(self, x: float) -> int:
        return max(0, min(self._n - 1, int(round(x / max(self.width() - 1, 1) * (self._n - 1)))))

    def _handle_at(self, x: float) -> int:
        if self._ann is None:
            return self._NONE
        ann = self._ann
        candidates = [
            (self._CS, self._sx(ann.crop_start),       self.HIT_TOL + self.CROP_HW),
            (self._CE, self._sx(ann.crop_end),         self.HIT_TOL + self.CROP_HW),
            (self._B0, self._sx(ann.boundaries[0]),    self.HIT_TOL),
            (self._B1, self._sx(ann.boundaries[1]),    self.HIT_TOL),
            (self._B2, self._sx(ann.boundaries[2]),    self.HIT_TOL),
        ]
        best, best_d = self._NONE, 9999
        for htype, hx, tol in candidates:
            d = abs(x - hx)
            if d <= tol and d < best_d:
                best, best_d = htype, d
        return best

    # ── 그리기 ────────────────────────────────────────────────────────────
    def paintEvent(self, _ev):
        if self._ann is None:
            return
        ann = self._ann
        W, H = self.width(), self.height()
        BY, BH = 14, 52          # 밴드 y 시작, 높이
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(0, 0, W, H, QColor(22, 22, 22))

        cs = self._sx(ann.crop_start)
        ce = self._sx(ann.crop_end)
        bs = [self._sx(ann.boundaries[i]) for i in range(3)]

        # ── task 색상 밴드 (crop 내부)
        segs = [(cs, bs[0], "needle_position"), (bs[0], bs[1], "insertion"),
                (bs[1], bs[2], "extraction"),   (bs[2], ce,    "pull")]
        for x0, x1, tk in segs:
            if x1 > x0:
                c = QColor(TASK_COLORS[tk]); c.setAlpha(200)
                p.fillRect(x0, BY, x1 - x0, BH, c)

        # ── crop 외부 어두운 오버레이
        DARK = QColor(0, 0, 0, 150)
        if cs > 0:
            p.fillRect(0, BY, cs, BH, DARK)
        if ce < W - 1:
            p.fillRect(ce, BY, W - ce, BH, DARK)

        # ── 전체 progress strip (하단)
        strip_y = BY + BH + 2; strip_h = 10
        p.fillRect(0, strip_y, W, strip_h, QColor(40, 40, 40))
        px_cur = self._sx(self._cur)
        prog_c = QColor(TASK_COLORS.get(ann.task_for_step(self._cur), QColor(100,100,100)))
        prog_c.setAlpha(180)
        p.fillRect(0, strip_y, px_cur, strip_h, prog_c)

        # ── crop 경계 점선
        for cx in (cs, ce):
            p.setPen(QPen(QColor(180, 180, 180), 1, Qt.PenStyle.DotLine))
            p.drawLine(cx, BY, cx, BY + BH)

        # ── task 경계 핸들
        BND_LABELS = ["NP→INS", "INS→EXT", "EXT→PULL"]
        for i, bx in enumerate(bs):
            hot = (i + self._B0 == self._hover or i + self._B0 == self._drag)
            c = QColor(255, 220, 0) if hot else QColor(240, 240, 240)
            p.setPen(QPen(c, 2))
            p.setBrush(c)
            p.drawRect(bx - self.BND_HW, BY, self.BND_HW * 2, BH)
            p.setPen(QPen(QColor(20,20,20), 1))
            if bx + self.BND_HW + 2 + 45 < W:
                p.setFont(QFont("monospace", 6))
                p.drawText(bx + self.BND_HW + 2, BY + 10, BND_LABELS[i])

        # ── crop 핸들 (◀ / ▶)
        for htype, hx, arrow in [(self._CS, cs, "◀"), (self._CE, ce, "▶")]:
            hot = (htype == self._hover or htype == self._drag)
            c = QColor(200, 200, 200) if hot else QColor(130, 130, 130)
            p.setPen(QPen(c, 2)); p.setBrush(QColor(c.red(), c.green(), c.blue(), 180))
            p.drawRect(hx - self.CROP_HW, BY - 2, self.CROP_HW * 2, BH + 4)
            p.setPen(QPen(QColor(30, 30, 30), 1))
            p.setFont(QFont("monospace", 9, QFont.Weight.Bold))
            p.drawText(hx - 5, BY + BH // 2 + 4, arrow)

        # ── task 이름 레이블
        p.setFont(QFont("monospace", 7))
        short = ["NP", "INS", "EXT", "PULL"]
        xs_segs = [cs, bs[0], bs[1], bs[2]]
        xe_segs = [bs[0], bs[1], bs[2], ce]
        for i in range(4):
            x0, x1 = xs_segs[i], xe_segs[i]
            if x1 - x0 > 20:
                p.setPen(QColor(255, 255, 255))
                p.drawText((x0 + x1) // 2 - 8, BY + 12, short[i])

        # ── 타임라인 경계 tick 레이블 (상단)
        p.setFont(QFont("monospace", 6))
        p.setPen(QColor(160, 160, 160))
        p.drawText(max(0, cs - 4), BY - 2, f"{ann.crop_start}")
        p.drawText(min(W - 30, ce - 4), BY - 2, f"{ann.crop_end}")

        # ── 재생 헤드
        p.setPen(QPen(QColor(255, 220, 0), 2))
        p.drawLine(px_cur, BY - 2, px_cur, BY + BH + strip_h + 2)
        tri = QPolygon([QPoint(px_cur - 5, BY - 2),
                        QPoint(px_cur + 5, BY - 2),
                        QPoint(px_cur, BY + 9)])
        p.setPen(Qt.PenStyle.NoPen); p.setBrush(QColor(255, 220, 0))
        p.drawPolygon(tri)
        p.end()

    # ── 마우스 이벤트 ─────────────────────────────────────────────────────
    def mousePressEvent(self, e: QMouseEvent):
        if e.button() != Qt.MouseButton.LeftButton:
            return
        x = e.position().x()
        h = self._handle_at(x)
        if h != self._NONE:
            self._drag = h
            self._seek_drag = False
        else:
            self._seek_drag = True
            step = self._xs(x)
            self._cur = step
            self.seek_requested.emit(step)
        self.update()

    def mouseMoveEvent(self, e: QMouseEvent):
        x = e.position().x()
        if self._drag != self._NONE and self._ann is not None:
            step = self._xs(x)
            ann  = self._ann
            if self._drag == self._CS:
                ann.crop_start = step; ann.clamp()
                self.crop_changed.emit(ann.crop_start, ann.crop_end)
            elif self._drag == self._CE:
                ann.crop_end = step; ann.clamp()
                self.crop_changed.emit(ann.crop_start, ann.crop_end)
            else:
                idx = self._drag - self._B0
                ann.boundaries[idx] = step; ann.clamp()
                self.boundary_changed.emit(idx, ann.boundaries[idx])
            self.update()
        elif self._seek_drag:
            step = self._xs(x); self._cur = step
            self.seek_requested.emit(step)
            self.update()
        else:
            prev = self._hover
            self._hover = self._handle_at(x)
            if self._hover != prev:
                self.update()

    def mouseReleaseEvent(self, _e: QMouseEvent):
        self._drag = self._NONE; self._seek_drag = False


# ─── SensorVizCanvas ─────────────────────────────────────────────────────────

class SensorVizCanvas(FigureCanvas):
    """
    상단 (65%): 3D 위치/방향 (dataset_visualizer 스타일)
    하단 (35%): 그리퍼 개폐각 실시간 라인 그래프 (전체 에피소드)
    """

    def __init__(self):
        self.fig = Figure(figsize=(3.8, 4.6), facecolor="#111111")
        super().__init__(self.fig)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumWidth(240)

        self.ax3d = self.fig.add_subplot(3, 1, (1, 2), projection="3d")
        self.axg  = self.fig.add_subplot(3, 1, 3)
        self.fig.subplots_adjust(left=0.08, right=0.97, top=0.97, bottom=0.07, hspace=0.4)

        self._setup_3d()
        self._setup_grip()
        self._init_artists()

        self._grip_data: np.ndarray | None = None
        self._ts_data:   np.ndarray | None = None

    # ── 초기화 ────────────────────────────────────────────────────────────
    def _setup_3d(self):
        ax = self.ax3d; ax.set_facecolor("#111111")
        LIM = 300
        ax.set_xlim([-LIM, LIM]); ax.set_ylim([-LIM, LIM]); ax.set_zlim([-LIM, LIM])
        for v in ([[-LIM,LIM],[0,0],[0,0]], [[0,0],[-LIM,LIM],[0,0]], [[0,0],[0,0],[-LIM,LIM]]):
            ax.plot(v[0], v[1], v[2], color="#2a2a2a", lw=0.6)
        ax.scatter(0, 0, 0, color="white", s=40, marker="o")
        ax.set_xlabel("X",  color="#666", fontsize=6, labelpad=0)
        ax.set_ylabel("Y",  color="#666", fontsize=6, labelpad=0)
        ax.set_zlabel("Z",  color="#666", fontsize=6, labelpad=0)
        ax.tick_params(colors="#444", labelsize=5, pad=0)
        for pn in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
            pn.fill = False; pn.set_edgecolor("#2a2a2a")

    def _setup_grip(self):
        ax = self.axg; ax.set_facecolor("#111111")
        ax.set_ylabel("Grip (%)", color="#888", fontsize=7)
        ax.set_xlabel("Time (s)", color="#888", fontsize=7)
        ax.set_ylim(-5, 105)
        ax.tick_params(colors="#666", labelsize=6)
        for sp in ax.spines.values():
            sp.set_color("#333")

    def _init_artists(self):
        ax = self.ax3d
        self._shaft, = ax.plot([], [], [], color="#777", lw=3, alpha=0.85)
        self._ax_x,  = ax.plot([], [], [], color="red",  lw=2)
        self._ax_y,  = ax.plot([], [], [], color="lime", lw=2)
        self._ax_z,  = ax.plot([], [], [], color="cyan", lw=2)
        self._trail, = ax.plot([], [], [], color="#555", lw=0.9, alpha=0.6)
        self._title  = ax.set_title("", fontsize=7, color="#ccc", pad=2)

        # 그립 그래프 아티스트
        self._g_line,  = self.axg.plot([], [], color="#445566", lw=0.9, alpha=0.8)
        self._g_vline  = self.axg.axvline(0, color="#FFD700", lw=1.4, zorder=5)
        self._g_dot,   = self.axg.plot([], [], "o", color="#00DD00", ms=4, zorder=6)
        self._g_txt    = self.axg.text(
            0.02, 0.88, "", transform=self.axg.transAxes,
            fontsize=7, color="#ccc", va="top"
        )

    # ── 에피소드 로드 시 전체 그립 trace 설정 ────────────────────────────
    def set_episode(self, grip: np.ndarray, timestamps: np.ndarray):
        self._grip_data = grip
        self._ts_data   = timestamps
        self._g_line.set_xdata(timestamps); self._g_line.set_ydata(grip)
        self.axg.set_xlim(timestamps[0] - 0.5, timestamps[-1] + 0.5)
        self._g_vline.set_xdata([timestamps[0], timestamps[0]])
        self._g_dot.set_xdata([timestamps[0]]); self._g_dot.set_ydata([grip[0]])
        self._g_txt.set_text(f"Grip: {grip[0]:.0f}%")
        self.draw()

    # ── 스텝 갱신 ────────────────────────────────────────────────────────
    def update_step(
        self, rcm_pos, quat_rel, dist, grip, step, n, task, trail_pos
    ):
        try:
            rot  = SciR.from_quat(quat_rel)
            axes = rot.apply(np.eye(3))
        except Exception:
            return

        gpos    = rcm_pos
        imu_pos = -dist * axes[0]
        ARROW   = 55
        ends    = [gpos + axes[j] * ARROW for j in range(3)]

        self._shaft.set_data_3d([imu_pos[0],gpos[0]], [imu_pos[1],gpos[1]], [imu_pos[2],gpos[2]])
        self._ax_x.set_data_3d([gpos[0],ends[0][0]], [gpos[1],ends[0][1]], [gpos[2],ends[0][2]])
        self._ax_y.set_data_3d([gpos[0],ends[1][0]], [gpos[1],ends[1][1]], [gpos[2],ends[1][2]])
        self._ax_z.set_data_3d([gpos[0],ends[2][0]], [gpos[1],ends[2][1]], [gpos[2],ends[2][2]])
        if len(trail_pos) >= 2:
            tp = np.stack(trail_pos)
            self._trail.set_data_3d(tp[:,0], tp[:,1], tp[:,2])
        else:
            self._trail.set_data_3d([], [], [])

        tcol = TASK_COLORS_MPL.get(task, "#aaa")
        self._title.set_text(
            f"[{step+1}/{n}]  {task}\ndepth: {dist:.1f} mm"
        )
        self._title.set_color(tcol)

        # 그립 그래프 업데이트
        if self._ts_data is not None:
            ts = self._ts_data[step]
            self._g_vline.set_xdata([ts, ts])
            self._g_dot.set_xdata([ts]); self._g_dot.set_ydata([grip])
            self._g_txt.set_text(
                f"Grip: {grip:.0f}%   Depth: {dist:.1f} mm"
            )

        self.draw_idle()


# ─── MainWindow ───────────────────────────────────────────────────────────────

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Laparoscopic Dataset Annotator  v3")
        self.resize(1540, 900)

        self._loader:    EpisodeLoader   | None = None
        self._ann:       AnnotationState | None = None
        self._data_dir   = ""; self._ann_dir = ""
        self._episodes:  list[dict] = []
        self._cur_step   = 0
        self._playing    = False; self._speed = 1.0
        self._click_mode: str | None = None
        self._trail_buf: list[np.ndarray] = []
        self._TRAIL = 80

        self._play_timer = QTimer(self)
        self._play_timer.setInterval(33)
        self._play_timer.timeout.connect(self._play_advance)

        self._build_ui()
        self.statusBar().showMessage("데이터셋 폴더를 선택하세요.")

        # Space 키가 포커스된 버튼을 누르는 대신 항상 재생/정지로만 작동하도록
        # 앱 레벨에서 KeyPress를 먼저 가로챈다.
        QApplication.instance().installEventFilter(self)

    # ─── UI ──────────────────────────────────────────────────────────────────
    def _build_ui(self):
        cw = QWidget(); self.setCentralWidget(cw)
        root = QHBoxLayout(cw)
        root.setContentsMargins(5, 5, 5, 5); root.setSpacing(5)
        split = QSplitter(Qt.Orientation.Horizontal); root.addWidget(split)

        # ── 왼쪽: 에피소드 목록
        left = QWidget(); left.setFixedWidth(210)
        lv = QVBoxLayout(left); lv.setContentsMargins(0,0,0,0); lv.setSpacing(4)
        btn_open = QPushButton("📁  데이터셋 폴더 열기")
        btn_open.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        btn_open.clicked.connect(self._open_folder); lv.addWidget(btn_open)
        self._folder_lbl = QLabel("(미선택)")
        self._folder_lbl.setStyleSheet("color:#999;font-size:10px;"); self._folder_lbl.setWordWrap(True)
        lv.addWidget(self._folder_lbl)
        lv.addWidget(self._sep())
        lv.addWidget(QLabel("에피소드 목록:"))
        self._ep_list = QListWidget()
        self._ep_list.currentRowChanged.connect(self._on_ep_selected)
        lv.addWidget(self._ep_list)
        lv.addWidget(QLabel("🟢 어노테이션 완료  ⬜ 미완료") )
        split.addWidget(left)

        # ── 중앙: 비디오 + 센서 + 통합 타임라인 + 재생 컨트롤
        center = QWidget()
        cv = QVBoxLayout(center); cv.setContentsMargins(0,0,0,0); cv.setSpacing(4)

        top_split = QSplitter(Qt.Orientation.Horizontal)
        self._video = VideoWidget()
        self._video.needle_clicked.connect(self._on_needle_click)
        top_split.addWidget(self._video)
        self._viz = SensorVizCanvas()
        top_split.addWidget(self._viz)
        top_split.setStretchFactor(0, 3); top_split.setStretchFactor(1, 2)
        cv.addWidget(top_split, stretch=10)

        # 통합 타임라인
        self._timeline = UnifiedTimeline()
        self._timeline.seek_requested.connect(self._seek_to)
        self._timeline.crop_changed.connect(self._on_crop_changed)
        self._timeline.boundary_changed.connect(self._on_bnd_changed)
        cv.addWidget(self._timeline)

        # 재생 컨트롤
        pb = QHBoxLayout(); pb.setSpacing(3)
        def _btn(l, cb, tip=""):
            b = QPushButton(l); b.setFixedHeight(26)
            b.setFocusPolicy(Qt.FocusPolicy.NoFocus)  # Space가 버튼을 트리거하지 않도록
            b.clicked.connect(cb)
            if tip: b.setToolTip(tip)
            return b
        pb.addWidget(_btn("⏮", self._go_start))
        pb.addWidget(_btn("◀◀", lambda: self._seek_rel(-30)))
        pb.addWidget(_btn("◀",  lambda: self._seek_rel(-1)))
        self._btn_play = _btn("▶", self._toggle_play, "Space")
        pb.addWidget(self._btn_play)
        pb.addWidget(_btn("▶",  lambda: self._seek_rel(1)))
        pb.addWidget(_btn("▶▶", lambda: self._seek_rel(30)))
        pb.addWidget(_btn("⏭", self._go_end))
        pb.addSpacing(8); pb.addWidget(QLabel("속도:"))
        pb.addWidget(_btn("−", self._spd_dn))
        self._spd_lbl = QLabel("1.0×"); self._spd_lbl.setFixedWidth(36)
        pb.addWidget(self._spd_lbl)
        pb.addWidget(_btn("+", self._spd_up))
        pb.addStretch()
        self._step_lbl = QLabel("Step 0/0  t=0.00s")
        pb.addWidget(self._step_lbl)
        cv.addLayout(pb)
        split.addWidget(center)

        # ── 오른쪽: 어노테이션 패널
        scroll = QScrollArea(); scroll.setWidgetResizable(True); scroll.setFixedWidth(260)
        right = QWidget(); rv = QVBoxLayout(right); rv.setContentsMargins(5,5,5,5); rv.setSpacing(8)

        # Crop 현황
        cgrp = QGroupBox("① Crop 현황 (타임라인 회색 핸들)")
        cgv  = QVBoxLayout(cgrp)
        self._cr_lbl = QLabel("시작: -\n끝:   -\n구간: -")
        self._cr_lbl.setStyleSheet("font-size:10px;color:#ccc;")
        cgv.addWidget(self._cr_lbl)
        def _nf_btn(label, callback):
            """NoFocus 버튼 — Space 키가 이 버튼을 누르지 않도록."""
            b = QPushButton(label)
            b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            b.clicked.connect(callback)
            return b

        r_cs = QHBoxLayout()
        btn_cs = _nf_btn("◀  현재→시작", self._crop_start_here)
        btn_ce = _nf_btn("현재→끝 ▶ (4)",  self._crop_end_here)
        r_cs.addWidget(btn_cs); r_cs.addWidget(btn_ce)
        cgv.addLayout(r_cs); rv.addWidget(cgrp)

        # Task 경계
        tgrp = QGroupBox("② Task 경계 (타임라인 흰색 핸들 드래그)")
        tgv  = QVBoxLayout(tgrp)
        self._bnd_lbls: list[QLabel] = []
        for i, nm in enumerate(["NP  →  INS", "INS →  EXT", "EXT → PULL"]):
            row = QHBoxLayout()
            lbl = QLabel(f"{nm}: -"); lbl.setStyleSheet("font-size:10px;")
            self._bnd_lbls.append(lbl)
            btn = _nf_btn(f"현재로 ({i+1})", lambda _, idx=i: self._bnd_here(idx))
            btn.setFixedWidth(65)
            row.addWidget(lbl); row.addWidget(btn); tgv.addLayout(row)
        cleg = QHBoxLayout()
        for tk, qc in TASK_COLORS.items():
            d = QLabel("■"); d.setStyleSheet(f"color:rgb({qc.red()},{qc.green()},{qc.blue()});"); d.setToolTip(tk)
            cleg.addWidget(d)
        tgv.addLayout(cleg); rv.addWidget(tgrp)

        # 바늘 포인트
        pgrp = QGroupBox("③ 바늘 포인트 설정 (클릭)")
        pgv  = QVBoxLayout(pgrp)
        self._ins_lbl = QLabel("삽입점: 미설정"); self._ins_lbl.setStyleSheet("font-size:10px;color:#9f9;")
        self._ext_lbl = QLabel("추출점: 미설정"); self._ext_lbl.setStyleSheet("font-size:10px;color:#9f9;")
        btn_ins = _nf_btn("🟢  삽입점 클릭 설정 (Q)", lambda: self._enter_click("insertion"))
        btn_ext = _nf_btn("🟢  추출점 클릭 설정 (W)", lambda: self._enter_click("extraction"))
        pgv.addWidget(btn_ins); pgv.addWidget(self._ins_lbl)
        pgv.addWidget(btn_ext); pgv.addWidget(self._ext_lbl)
        rcl = QHBoxLayout()
        bci = _nf_btn("삽입 초기화", lambda: self._clear_pt("insertion"))
        bce = _nf_btn("추출 초기화", lambda: self._clear_pt("extraction"))
        rcl.addWidget(bci); rcl.addWidget(bce); pgv.addLayout(rcl)
        self._click_hint = QLabel("")
        self._click_hint.setStyleSheet("color:#ffd700;font-size:10px;"); self._click_hint.setWordWrap(True)
        pgv.addWidget(self._click_hint); rv.addWidget(pgrp)

        # 저장
        sgrp = QGroupBox("④ 저장")
        sgv  = QVBoxLayout(sgrp)
        self._save_btn = _nf_btn("💾  어노테이션 저장 (H5 + MP4) (S)", self._save)
        self._save_btn.setFixedHeight(36)
        sgv.addWidget(self._save_btn)
        self._out_lbl = QLabel("출력:\nannotated_datasets/...")
        self._out_lbl.setStyleSheet("font-size:9px;color:#888;"); self._out_lbl.setWordWrap(True)
        sgv.addWidget(self._out_lbl); rv.addWidget(sgrp)
        rv.addStretch()

        scroll.setWidget(right)
        split.addWidget(scroll)
        split.setStretchFactor(0,0); split.setStretchFactor(1,1); split.setStretchFactor(2,0)

    @staticmethod
    def _sep():
        f = QFrame(); f.setFrameShape(QFrame.Shape.HLine); f.setStyleSheet("color:#333;"); return f

    def _st(self, msg):
        self.statusBar().showMessage(msg)

    # ─── 폴더 열기 ───────────────────────────────────────────────────────────
    def _open_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "데이터셋 폴더 선택", os.path.expanduser("~"))
        if not folder:
            return
        folder         = os.path.normpath(folder)   # trailing slash / Windows 역슬래시 정규화
        self._data_dir = folder
        self._ann_dir  = compute_annotated_dir(folder)
        parent_name    = os.path.basename(os.path.dirname(folder))
        subset_name    = os.path.basename(folder)
        self._folder_lbl.setText(f"{parent_name}/{subset_name}")
        self._out_lbl.setText(f"출력:\n{self._ann_dir}")
        self._episodes = find_episodes(folder)
        self._refresh_ep_list()
        self._st(f"{len(self._episodes)}개 에피소드")

    def _ann_h5(self, ep):
        return os.path.join(self._ann_dir, ep["base"] + ".h5")

    def _is_annotated(self, ep):
        return os.path.exists(self._ann_h5(ep))

    def _refresh_ep_list(self):
        cur = self._ep_list.currentRow()
        self._ep_list.blockSignals(True); self._ep_list.clear()
        for ep in self._episodes:
            done = self._is_annotated(ep)
            mp4  = "✅" if ep["mp4"] else "❌"
            item = QListWidgetItem(f"{'🟢' if done else '⬜'} {ep['base'][-13:]}\n     MP4:{mp4}")
            if done:
                item.setForeground(QColor(100, 230, 120))
            self._ep_list.addItem(item)
        self._ep_list.blockSignals(False)
        if 0 <= cur < self._ep_list.count():
            self._ep_list.setCurrentRow(cur)

    # ─── 에피소드 로드 ───────────────────────────────────────────────────────
    def _on_ep_selected(self, row: int):
        if row < 0 or row >= len(self._episodes):
            return
        self._play_timer.stop(); self._playing = False
        if self._loader:
            self._loader.release()

        ep = self._episodes[row]
        self._st(f"로딩: {ep['base']} ...")
        QApplication.processEvents()
        try:
            self._loader = EpisodeLoader(self._data_dir, ep)
        except Exception as e:
            QMessageBox.critical(self, "로드 실패", str(e)); return

        n = self._loader.n
        self._ann = AnnotationState(n)

        ann_h5 = self._ann_h5(ep)
        if os.path.exists(ann_h5):
            loaded = load_annotation_from_h5(ann_h5, n)
            if loaded:
                self._ann = loaded

        self._timeline.set_state(n, self._ann)
        self._trail_buf.clear()

        # 그립 그래프에 전체 에피소드 데이터 설정
        self._viz.set_episode(self._loader.grip, self._loader.timestamp)

        self._seek_to(self._ann.crop_start)
        self._update_ann_panel()
        self._out_lbl.setText(f"출력:\n{self._ann_dir}")
        self._st(f"{ep['base']}  ({n} steps, {self._loader.timestamp[-1]:.1f}s)")

    # ─── 재생 ────────────────────────────────────────────────────────────────
    def _toggle_play(self):
        if not self._loader: return
        self._playing = not self._playing
        self._btn_play.setText("⏸" if self._playing else "▶")
        self._play_timer.start() if self._playing else self._play_timer.stop()

    def _play_advance(self):
        if not self._loader: return
        nxt = self._cur_step + max(1, int(self._speed))
        if nxt >= self._loader.n:
            nxt = self._loader.n - 1
            self._play_timer.stop(); self._playing = False; self._btn_play.setText("▶")
        self._seek_to(nxt)

    def _seek_to(self, step: int):
        if not self._loader: return
        step = max(0, min(step, self._loader.n - 1))
        self._cur_step = step
        self._timeline.set_current(step)
        self._refresh_frame(); self._refresh_viz(); self._update_step_lbl()

    def _seek_rel(self, d: int):
        if self._loader: self._seek_to(self._cur_step + d)

    def _go_start(self): self._seek_to(0)
    def _go_end(self):
        if self._loader: self._seek_to(self._loader.n - 1)

    def _spd_up(self):
        self._speed = min(self._speed * 2, 8.)
        self._play_timer.setInterval(max(4, int(33 / self._speed)))
        self._spd_lbl.setText(f"{self._speed:.1f}×")

    def _spd_dn(self):
        self._speed = max(self._speed / 2, 0.25)
        self._play_timer.setInterval(max(4, int(33 / self._speed)))
        self._spd_lbl.setText(f"{self._speed:.1f}×")

    # ─── 렌더링 ──────────────────────────────────────────────────────────────
    def _refresh_frame(self):
        if not self._loader:
            self._video.show_frame(None); return
        bgr  = self._loader.get_frame(self._cur_step)
        ann  = self._ann
        task = ann.task_for_step(self._cur_step) if ann else ""
        self._video.show_frame(bgr,
            ins=ann.insertion_point  if ann else None,
            ext=ann.extraction_point if ann else None,
            click=self._click_mode is not None,
            task=task)

    def _refresh_viz(self):
        if not self._loader or not self._ann: return
        i = self._cur_step
        self._trail_buf.append(self._loader.rcm_pos[i].copy())
        if len(self._trail_buf) > self._TRAIL: self._trail_buf.pop(0)
        self._viz.update_step(
            self._loader.rcm_pos[i], self._loader.rcm_quat_rel[i],
            float(self._loader.dist[i]), float(self._loader.grip[i]),
            i, self._loader.n, self._ann.task_for_step(i), self._trail_buf,
        )

    def _update_step_lbl(self):
        if not self._loader: return
        i = self._cur_step; ts = float(self._loader.timestamp[i])
        task = self._ann.task_for_step(i) if self._ann else "-"
        self._step_lbl.setText(f"Step {i+1}/{self._loader.n}  t={ts:.2f}s  [{task}]")

    # ─── Crop ────────────────────────────────────────────────────────────────
    def _on_crop_changed(self, cs: int, ce: int):
        if not self._ann: return
        self._update_ann_panel()

    def _crop_start_here(self):
        if not self._ann: return
        self._ann.crop_start = self._cur_step; self._ann.clamp()
        self._timeline.update(); self._update_ann_panel()

    def _crop_end_here(self):
        if not self._ann: return
        self._ann.crop_end = self._cur_step; self._ann.clamp()
        self._timeline.update(); self._update_ann_panel()

    # ─── Task ────────────────────────────────────────────────────────────────
    def _bnd_here(self, idx: int):
        if not self._ann: return
        self._ann.boundaries[idx] = self._cur_step; self._ann.clamp()
        self._timeline.update(); self._update_ann_panel()

    def _on_bnd_changed(self, _idx, _step):
        self._update_ann_panel()

    # ─── 바늘 포인트 ─────────────────────────────────────────────────────────
    def _enter_click(self, mode: str):
        self._click_mode = mode; self._video.set_click_mode(True)
        self._click_hint.setText({"insertion":"삽입점 클릭","extraction":"추출점 클릭"}[mode] + " (ESC 취소)")
        self._refresh_frame()

    def _on_needle_click(self, rx: float, ry: float):
        if not self._ann or not self._click_mode: return
        if self._click_mode == "insertion": self._ann.insertion_point  = (rx, ry)
        else:                               self._ann.extraction_point = (rx, ry)
        self._exit_click(); self._update_ann_panel(); self._refresh_frame()

    def _exit_click(self):
        self._click_mode = None; self._video.set_click_mode(False); self._click_hint.setText("")

    def _clear_pt(self, which: str):
        if not self._ann: return
        if which == "insertion": self._ann.insertion_point  = None
        else:                    self._ann.extraction_point = None
        self._update_ann_panel(); self._refresh_frame()

    # ─── 패널 갱신 ───────────────────────────────────────────────────────────
    def _update_ann_panel(self):
        if not self._ann or not self._loader: return
        ann = self._ann; ts  = self._loader.timestamp
        t_cs = float(ts[ann.crop_start]); t_ce = float(ts[ann.crop_end])
        n_crop = ann.crop_end - ann.crop_start + 1
        self._cr_lbl.setText(
            f"시작: step {ann.crop_start}  ({t_cs:.2f}s)\n"
            f"끝:   step {ann.crop_end}  ({t_ce:.2f}s)\n"
            f"구간: {n_crop} steps  ({t_ce-t_cs:.2f}s)"
        )
        BN = ["NP  →  INS", "INS →  EXT", "EXT → PULL"]
        for i, lbl in enumerate(self._bnd_lbls):
            tb = float(ts[ann.boundaries[i]])
            lbl.setText(f"{BN[i]}: step {ann.boundaries[i]}  ({tb:.2f}s)")
        def _pt_txt(pt, name):
            return f"{name}: ({pt[0]:.3f}, {pt[1]:.3f})" if pt else f"{name}: 미설정"
        self._ins_lbl.setText(_pt_txt(ann.insertion_point,  "삽입점"))
        self._ext_lbl.setText(_pt_txt(ann.extraction_point, "추출점"))
        self._update_step_lbl()

    # ─── 저장 ────────────────────────────────────────────────────────────────
    def _save(self):
        if not self._loader or not self._ann:
            QMessageBox.warning(self, "저장", "에피소드를 먼저 로드하세요."); return
        ann   = self._ann
        n_out = ann.crop_end - ann.crop_start + 1
        if n_out < 2:
            QMessageBox.warning(self, "저장", "Crop 구간이 너무 짧습니다."); return
        # ── 바늘 포인트 미설정 경고 ──────────────────────────────────────────
        missing = []
        if ann.insertion_point is None:
            missing.append("삽입점 (Insertion Point)")
        if ann.extraction_point is None:
            missing.append("추출점 (Extraction Point)")
        if missing:
            warn_reply = QMessageBox.warning(
                self, "⚠️  바늘 포인트 미설정",
                "다음 포인트가 아직 설정되지 않았습니다:\n\n"
                + "".join(f"  •  {m}\n" for m in missing)
                + "\n포인트 없이 계속 저장하시겠습니까?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if warn_reply != QMessageBox.StandardButton.Yes:
                return
        t_dur = float(self._loader.timestamp[ann.crop_end]) - float(self._loader.timestamp[ann.crop_start])
        reply = QMessageBox.question(
            self, "저장 확인",
            f"에피소드: {self._loader.ep['base']}\n"
            f"Crop: step {ann.crop_start}~{ann.crop_end}  ({n_out}steps, {t_dur:.1f}s)\n"
            f"출력: {self._ann_dir}\n\n저장하시겠습니까?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes: return

        prog = QProgressDialog("저장 중...", "취소", 0, 100, self)
        prog.setWindowModality(Qt.WindowModality.WindowModal); prog.show()
        def cb(cur, total, msg):
            prog.setValue(int(cur / max(total,1) * 100)); prog.setLabelText(msg)
            QApplication.processEvents()
        try:
            save_annotated(self._loader, ann, self._ann_dir, cb)
        except Exception as e:
            QMessageBox.critical(self, "저장 실패", str(e)); prog.close(); return
        prog.close()
        self._refresh_ep_list()
        self._st(f"저장 완료 → {self._ann_dir}")
        QMessageBox.information(self, "완료",
            f"저장 완료!\n{self._loader.ep['base']}.h5\n{self._loader.ep['base']}.mp4\n\n폴더: {self._ann_dir}")

    # ─── 키보드 ──────────────────────────────────────────────────────────────
    def eventFilter(self, obj, event):
        """
        앱 레벨에서 단축키를 먼저 가로채 처리한다.
        QListWidget 등에서 키 이벤트를 먹어버리는 현상을 방지.
        """
        from PyQt6.QtCore import QEvent
        if event.type() == QEvent.Type.KeyPress:
            k = event.key()
            if k == Qt.Key.Key_Space:
                self._toggle_play()
                return True
            elif k == Qt.Key.Key_Q:
                self._enter_click("insertion")
                return True
            elif k == Qt.Key.Key_W:
                self._enter_click("extraction")
                return True
            elif k == Qt.Key.Key_1:
                self._bnd_here(0)
                return True
            elif k == Qt.Key.Key_2:
                self._bnd_here(1)
                return True
            elif k == Qt.Key.Key_3:
                self._bnd_here(2)
                return True
            elif k == Qt.Key.Key_4:
                self._crop_end_here()
                return True
            elif k == Qt.Key.Key_S:
                self._save()
                return True
        return False

    def keyPressEvent(self, e: QKeyEvent):
        k = e.key()
        # 주요 단축키(Space, Q, W, 1, 2, 3)는 eventFilter에서 먼저 가로챔
        if   k == Qt.Key.Key_Escape:               self._exit_click(); self._refresh_frame()
        elif k == Qt.Key.Key_Right:                self._seek_rel(1)
        elif k == Qt.Key.Key_Left:                 self._seek_rel(-1)
        elif k == Qt.Key.Key_Up:                   self._seek_rel(10)
        elif k == Qt.Key.Key_Down:                 self._seek_rel(-10)
        elif k == Qt.Key.Key_Home:                 self._go_start()
        elif k == Qt.Key.Key_End:                  self._go_end()
        elif k in (Qt.Key.Key_Plus, Qt.Key.Key_Equal): self._spd_up()
        elif k == Qt.Key.Key_Minus:                self._spd_dn()
        else: super().keyPressEvent(e)

    def closeEvent(self, e):
        QApplication.instance().removeEventFilter(self)
        self._play_timer.stop()
        if self._loader: self._loader.release()
        e.accept()


# ─── main ─────────────────────────────────────────────────────────────────────

def main():
    plt.switch_backend("QtAgg")
    app = QApplication(sys.argv); app.setStyle("Fusion")

    from PyQt6.QtGui import QPalette
    pal = QPalette()
    BG = QColor(42,42,42); BG2 = QColor(28,28,28); TXT = QColor(220,220,220)
    BTN = QColor(58,58,58); HIGH = QColor(70,130,190)
    pal.setColor(QPalette.ColorRole.Window,          BG)
    pal.setColor(QPalette.ColorRole.WindowText,      TXT)
    pal.setColor(QPalette.ColorRole.Base,            BG2)
    pal.setColor(QPalette.ColorRole.AlternateBase,   QColor(50,50,50))
    pal.setColor(QPalette.ColorRole.Text,            TXT)
    pal.setColor(QPalette.ColorRole.Button,          BTN)
    pal.setColor(QPalette.ColorRole.ButtonText,      TXT)
    pal.setColor(QPalette.ColorRole.Highlight,       HIGH)
    pal.setColor(QPalette.ColorRole.HighlightedText, QColor(0,0,0))
    pal.setColor(QPalette.ColorRole.ToolTipBase,     BG2)
    pal.setColor(QPalette.ColorRole.ToolTipText,     TXT)
    app.setPalette(pal)

    win = MainWindow()
    if len(sys.argv) > 1:
        folder = os.path.normpath(os.path.expanduser(sys.argv[1]))
        if os.path.isdir(folder):
            win._data_dir = folder
            win._ann_dir  = compute_annotated_dir(folder)
            pn = os.path.basename(os.path.dirname(folder)); sn = os.path.basename(folder)
            win._folder_lbl.setText(f"{pn}/{sn}")
            win._out_lbl.setText(f"출력:\n{win._ann_dir}")
            win._episodes = find_episodes(folder)
            win._refresh_ep_list()
            win._st(f"{len(win._episodes)}개 에피소드")
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
