"""
Laparoscopic Dataset Recorder + ROS2 Publisher (Combined)
==========================================================
- 시리얼/카메라 수신은 백그라운드 스레드에서 처리
- ROS2 토픽 퍼블리시 (녹화 여부 무관, 항상 30Hz):
    /fr5_right/desired_pose_wrt_rcm  (geometry_msgs/Pose, 단위: m)
    /fr5_right/desired_gripper_pose  (std_msgs/Float32, continuous raw 0=open, 100=closed)
- HDF5/MP4 저장은 R키로 토글 (30Hz)
- 카메라 영상은 OpenCV 전용 창으로 분리
- Matplotlib: 3D 시각화 + 상태 텍스트 (20Hz)
키 조작: [C] RCM 영점  [R] 녹화 시작/정지  [Q] 종료
"""

import serial
import serial.tools.list_ports
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.lines import Line2D
import numpy as np
from scipy.spatial.transform import Rotation as R
import h5py
import cv2
import argparse
import threading
import time
import sys
import os
from datetime import datetime

import rclpy
from geometry_msgs.msg import Pose
from std_msgs.msg import Float32, String

from rali.data.recording_metadata import (
    DigitalTwinRecordingGate,
    append_followability_metadata,
    append_gripper_metadata,
    create_followability_datasets,
    create_gripper_datasets,
    derive_reset_metadata_from_followability,
    hardware_grip_to_raw_command,
    parse_followability_report_json,
    write_digital_twin_episode_metadata,
)
from rali.data.data_quality_contracts import (
    DATA_QUALITY_SCHEMA_VERSION,
    QUALITY_FIELD_HOST_MONOTONIC_NS,
    QUALITY_FIELD_REASON_CODES,
    QUALITY_FIELD_SCHEMA_VERSION,
    QUALITY_FIELD_SENSOR_AGE_NS,
    QUALITY_FIELD_VALID_FOR_TRAINING_RECOMMENDED,
    QUALITY_FIELD_VALID_FOR_TRAINING_STRICT,
    QUALITY_REASON_MP4_FRAME_MISSING,
    QUALITY_REASON_OK,
    QUALITY_REASON_STALE_CAMERA,
    QUALITY_REASON_STALE_GRIPPER,
    QUALITY_REASON_STALE_POSE,
    evaluate_quality_preset,
    quality_reasons_to_json,
)
try:
    from .camera_frame_utils import center_crop_to_height_square, height_square_frame_size
except ImportError:
    from camera_frame_utils import center_crop_to_height_square, height_square_frame_size

# ──────────────────────────────────────────
# 0. CLI / 저장 경로 설정
# ──────────────────────────────────────────
def _env_phantom_trocar_index():
    raw = os.environ.get("RALI_PHANTOM_TROCAR_INDEX", "").strip()
    if not raw:
        return None
    try:
        index = int(raw)
    except ValueError as exc:
        raise SystemExit(
            f"RALI_PHANTOM_TROCAR_INDEX must be an integer in 0..2, got {raw!r}"
        ) from exc
    if not 0 <= index <= 2:
        raise SystemExit(
            f"RALI_PHANTOM_TROCAR_INDEX must be in 0..2, got {index}"
        )
    return index


def _parse_cli_args():
    parser = argparse.ArgumentParser(
        description="Laparoscopic dataset recorder + ROS2 publisher"
    )
    parser.add_argument(
        "--save-dir",
        default=os.environ.get("RALI_DATASET_DIR", "collected_data"),
        help="Dataset root directory (default: collected_data).",
    )
    parser.add_argument(
        "--phantom-trocar-index",
        type=int,
        choices=range(3),
        default=_env_phantom_trocar_index(),
        help=(
            "Physical phantom trocar index 0..2. When set, episodes are saved "
            "under <save-dir>/phantom_trocar_<index>/."
        ),
    )
    args, _unknown = parser.parse_known_args()
    return args


CLI_ARGS = _parse_cli_args()
PHANTOM_TROCAR_INDEX = CLI_ARGS.phantom_trocar_index


def _resolve_save_dir(save_root, phantom_trocar_index):
    if phantom_trocar_index is None:
        return save_root
    return os.path.join(save_root, f"phantom_trocar_{phantom_trocar_index}")


# ──────────────────────────────────────────
# 1. 전역 상태 및 락
# ──────────────────────────────────────────
q_ref = None

data_lock   = threading.Lock()
camera_lock = threading.Lock()
rec_lock    = threading.Lock()

latest_sensor = {
    'quat': [0.0, 0.0, 0.0, 1.0], 'dist': 0.0, 'grip': 0.0,
    'firmware_timestamp': None, 'sample_sequence': 0,
    'host_monotonic_ns': None, 'pose_host_monotonic_ns': None,
    'gripper_host_monotonic_ns': None,
    'has_new': False, 'running': True,
}

latest_frame = {'bgr': None, 'host_monotonic_ns': None, 'has_new': False}

recording = {
    'active': False, 'h5_file': None, 'writer': None, 'index': 0,
    'start_ts': None, 'h5_path': None, 'mp4_path': None,
    'ds_ts': None, 'ds_rcm_pos': None, 'ds_rcm_quat_rel': None,
    'ds_raw_quat': None, 'ds_dist': None, 'ds_grip': None, 'ds_frame_idx': None,
    'quality_datasets': None, 'gripper_datasets': None,
    'followability_datasets': None, 'followability_gate': None,
}
latest_digital_twin_reset_report = None
latest_followability_report = None

CHUNK = 256

# ──────────────────────────────────────────
# 1. 시리얼 포트 연결
# ──────────────────────────────────────────
def select_serial_port():
    ports = serial.tools.list_ports.comports()
    if not ports:
        print("❌ 연결된 시리얼 포트가 없습니다."); sys.exit()
    print("\n=== 사용 가능한 시리얼 포트 ===")
    for i, p in enumerate(ports):
        print(f"  [{i+1}] {p.device}  {p.description}")
    while True:
        choice = input("번호 선택 (q 종료): ")
        if choice.lower() == 'q': sys.exit()
        try:
            idx = int(choice) - 1
            if 0 <= idx < len(ports): return ports[idx].device
        except ValueError: pass
        print("⚠️ 유효한 번호를 입력하세요.")

PORT = select_serial_port()
BAUD_RATE = 115200

try:
    ser = serial.Serial(PORT, BAUD_RATE, timeout=0.1)
    print(f"✅ {PORT} 연결 완료\n")
except Exception as e:
    print(f"❌ 연결 실패: {e}"); sys.exit()

# ──────────────────────────────────────────
# 2. 카메라 연결
# ──────────────────────────────────────────
def select_camera():
    raw = input("사용할 카메라 인덱스 (기본값 0): ").strip()
    return int(raw) if raw.isdigit() else 0

CAMERA_REQUEST_WIDTH = int(os.environ.get("RALI_CAMERA_WIDTH", "1280"))
CAMERA_REQUEST_HEIGHT = int(os.environ.get("RALI_CAMERA_HEIGHT", "720"))
CAMERA_REQUEST_FPS = float(os.environ.get("RALI_CAMERA_FPS", "30"))
CAMERA_REQUEST_FOURCC = os.environ.get("RALI_CAMERA_FOURCC", "MJPG").strip().upper()
CAMERA_REQUEST_EXPOSURE = os.environ.get("RALI_CAMERA_EXPOSURE", "").strip()
CAMERA_BACKEND = os.environ.get("RALI_CAMERA_BACKEND", "V4L2").strip().upper()

def _decode_fourcc(value):
    try:
        value_int = int(value)
    except (TypeError, ValueError):
        return "----"
    if value_int <= 0:
        return "----"
    chars = [chr((value_int >> (8 * i)) & 0xFF) for i in range(4)]
    return "".join(chars).strip() or "----"

def configure_camera_capture(capture):
    if len(CAMERA_REQUEST_FOURCC) == 4:
        capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*CAMERA_REQUEST_FOURCC))
    elif CAMERA_REQUEST_FOURCC:
        print(f"⚠️ RALI_CAMERA_FOURCC는 4글자여야 합니다: {CAMERA_REQUEST_FOURCC!r}")
    capture.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_REQUEST_WIDTH)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_REQUEST_HEIGHT)
    capture.set(cv2.CAP_PROP_FPS, CAMERA_REQUEST_FPS)
    if hasattr(cv2, "CAP_PROP_BUFFERSIZE"):
        capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    if CAMERA_REQUEST_EXPOSURE:
        try:
            if hasattr(cv2, "CAP_PROP_AUTO_EXPOSURE"):
                capture.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
            capture.set(cv2.CAP_PROP_EXPOSURE, float(CAMERA_REQUEST_EXPOSURE))
        except ValueError:
            print(f"⚠️ RALI_CAMERA_EXPOSURE 값이 숫자가 아닙니다: {CAMERA_REQUEST_EXPOSURE!r}")

    actual_w = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    actual_fps = float(capture.get(cv2.CAP_PROP_FPS))
    actual_fourcc = _decode_fourcc(capture.get(cv2.CAP_PROP_FOURCC))
    print(
        f"📷 카메라 요청: {CAMERA_REQUEST_FOURCC or 'default'} "
        f"{CAMERA_REQUEST_WIDTH}x{CAMERA_REQUEST_HEIGHT} @ {CAMERA_REQUEST_FPS:g}fps"
    )
    print(f"   실제 캡처: {actual_fourcc} {actual_w}x{actual_h} @ {actual_fps:.1f}fps")
    if CAMERA_REQUEST_EXPOSURE:
        print(f"   수동 노출 요청: {CAMERA_REQUEST_EXPOSURE}")

def open_camera_capture(camera_idx):
    backend_options = []
    if CAMERA_BACKEND in ("", "AUTO"):
        if hasattr(cv2, "CAP_V4L2"):
            backend_options.append(("V4L2", cv2.CAP_V4L2))
        backend_options.append(("default", None))
    elif CAMERA_BACKEND == "DEFAULT":
        backend_options.append(("default", None))
    else:
        backend_attr = f"CAP_{CAMERA_BACKEND}"
        if hasattr(cv2, backend_attr):
            backend_options.append((CAMERA_BACKEND, getattr(cv2, backend_attr)))
        else:
            print(f"⚠️ 알 수 없는 RALI_CAMERA_BACKEND={CAMERA_BACKEND!r}. 기본 백엔드로 시도합니다.")
            backend_options.append(("default", None))

    for backend_name, backend_id in backend_options:
        capture = cv2.VideoCapture(camera_idx, backend_id) if backend_id is not None else cv2.VideoCapture(camera_idx)
        if capture.isOpened():
            print(f"📷 카메라 백엔드: {backend_name}")
            return capture
        capture.release()

    return None

CAM_IDX = select_camera()
cap = open_camera_capture(CAM_IDX)
if cap is None:
    print(f"⚠️ 카메라 {CAM_IDX} 연결 실패. 카메라 없이 실행."); cap = None
else:
    configure_camera_capture(cap)

CAPTURE_W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) if cap else CAMERA_REQUEST_WIDTH
CAPTURE_H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) if cap else CAMERA_REQUEST_HEIGHT
CAPTURE_W = CAPTURE_W if CAPTURE_W > 0 else CAMERA_REQUEST_WIDTH
CAPTURE_H = CAPTURE_H if CAPTURE_H > 0 else CAMERA_REQUEST_HEIGHT
CAM_W, CAM_H = height_square_frame_size(CAPTURE_W, CAPTURE_H)
_actual_fps = float(cap.get(cv2.CAP_PROP_FPS)) if cap else CAMERA_REQUEST_FPS
CAM_FPS = _actual_fps if _actual_fps > 1.0 else CAMERA_REQUEST_FPS
PREVIEW_SCALE = 0.5
PREVIEW_W = max(1, int(CAM_W * PREVIEW_SCALE))
PREVIEW_H = max(1, int(CAM_H * PREVIEW_SCALE))
PREVIEW_WINDOW = "Camera Feed [OpenCV]"
if (CAM_W, CAM_H) != (CAPTURE_W, CAPTURE_H):
    print(f"   정사각형 crop 저장/표시: {CAPTURE_W}x{CAPTURE_H} → {CAM_W}x{CAM_H}")

# ──────────────────────────────────────────
# 3. ROS2 초기화
# ──────────────────────────────────────────
rclpy.init(args=None)
ros_node = rclpy.create_node('laparoscopic_sensor_publisher')

pose_pub = ros_node.create_publisher(Pose,    '/fr5_right/desired_pose_wrt_rcm',  10)
grip_pub = ros_node.create_publisher(Float32, '/fr5_right/desired_gripper_pose',  10)

def _consume_followability_report_json(payload):
    global latest_digital_twin_reset_report, latest_followability_report
    report = parse_followability_report_json(payload)
    if report is None:
        print("⚠️ digital_twin followability JSON 파싱 실패 — camera frame recording continues")
        return False
    latest_followability_report = report
    latest_digital_twin_reset_report = derive_reset_metadata_from_followability(report)
    return True

def _followability_report_cb(msg):
    _consume_followability_report_json(getattr(msg, 'data', None))

followability_sub = ros_node.create_subscription(
    String,
    '/rali/digital_twin/followability',
    _followability_report_cb,
    10,
)

print("🌐 ROS2 Node Started:")
print("   - Publishing Pose    → /fr5_right/desired_pose_wrt_rcm")
print("   - Publishing Float32 → /fr5_right/desired_gripper_pose")
print("   - Subscribing String → /rali/digital_twin/followability\n")

def _ros_spin_fn():
    rclpy.spin(ros_node)

ros_spin_thread = threading.Thread(target=_ros_spin_fn, daemon=True)
ros_spin_thread.start()

# ──────────────────────────────────────────
# 4. 백그라운드 수신 스레드
# ──────────────────────────────────────────
def serial_thread_fn():
    while latest_sensor['running']:
        try:
            if ser.in_waiting > 0:
                line = ser.readline().decode('utf-8', errors='ignore').strip()
                parts = line.split(',')
                if len(parts) == 7:
                    firmware_ts, w, x, y, z, dist, grip = map(float, parts)
                    host_monotonic_ns = time.monotonic_ns()
                    with data_lock:
                        latest_sensor['quat']    = [x, y, z, w]
                        latest_sensor['dist']    = dist
                        latest_sensor['grip']    = grip
                        latest_sensor['firmware_timestamp'] = firmware_ts
                        latest_sensor['sample_sequence'] += 1
                        latest_sensor['host_monotonic_ns'] = host_monotonic_ns
                        latest_sensor['pose_host_monotonic_ns'] = host_monotonic_ns
                        latest_sensor['gripper_host_monotonic_ns'] = host_monotonic_ns
                        latest_sensor['has_new'] = True
        except: pass

def camera_thread_fn():
    while latest_sensor['running']:
        if cap and cap.isOpened():
            # cap.read() 자체가 카메라 vsync에 맞춰 ~33ms 블록킹하므로 sleep 불필요.
            # 추가 sleep이 있으면 33ms + 33ms = 66ms → 실질 15Hz로 떨어져 화면이 끊김.
            ret, frame = cap.read()
            if ret:
                frame = center_crop_to_height_square(frame)
                with camera_lock:
                    latest_frame['bgr']     = frame
                    latest_frame['host_monotonic_ns'] = time.monotonic_ns()
                    latest_frame['has_new'] = True
        else:
            time.sleep(0.005)  # 카메라 없을 때만 busy-wait 방지

preview_window_ready = False
preview_enabled = True

def _draw_preview_center_dot(preview):
    height, width = preview.shape[:2]
    radius = max(2, min(width, height) // 180)
    center = (width // 2, height // 2)
    cv2.circle(preview, center, radius, (0, 0, 0), -1, lineType=cv2.LINE_AA)
    return preview

def update_camera_preview():
    global preview_window_ready, preview_enabled

    if not latest_sensor['running'] or not preview_enabled:
        return

    with camera_lock:
        bgr_src = latest_frame['bgr']

    if bgr_src is None:
        return

    try:
        if not preview_window_ready:
            cv2.namedWindow(PREVIEW_WINDOW, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(PREVIEW_WINDOW, PREVIEW_W, PREVIEW_H)
            preview_window_ready = True

        preview = cv2.resize(bgr_src, (PREVIEW_W, PREVIEW_H), interpolation=cv2.INTER_AREA)
        _draw_preview_center_dot(preview)
        if recording['active']:
            rec_radius = max(5, min(PREVIEW_W, PREVIEW_H) // 80)
            cv2.circle(preview, (rec_radius * 3, rec_radius * 3), rec_radius, (0, 0, 255), -1)
        cv2.imshow(PREVIEW_WINDOW, preview)
        cv2.waitKey(1)
    except cv2.error as exc:
        print(f"⚠️ OpenCV 미리보기 비활성화: {exc}")
        preview_enabled = False

serial_thread = threading.Thread(target=serial_thread_fn, daemon=True)
camera_thread = threading.Thread(target=camera_thread_fn, daemon=True)
serial_thread.start()
camera_thread.start()

# ──────────────────────────────────────────
# 5. 녹화 로직
# ──────────────────────────────────────────
SAVE_DIR = _resolve_save_dir(CLI_ARGS.save_dir, PHANTOM_TROCAR_INDEX)
os.makedirs(SAVE_DIR, exist_ok=True)
print(f"💾 데이터 저장 폴더: {os.path.abspath(SAVE_DIR)}")
if PHANTOM_TROCAR_INDEX is not None:
    print(f"   phantom_trocar_index={PHANTOM_TROCAR_INDEX}")

def _create_extendable_dataset(h5, name, shape, dtype, chunk_shape):
    return h5.create_dataset(
        name, shape=(0,) + shape, maxshape=(None,) + shape,
        dtype=dtype, chunks=(chunk_shape,) + shape,
        compression="gzip", compression_opts=4,
    )


SENSOR_STALE_NS = 100_000_000


def _create_quality_datasets(h5, chunk_shape):
    string_dtype = h5py.string_dtype(encoding="utf-8")
    fields = (
        (QUALITY_FIELD_SCHEMA_VERSION, (), string_dtype),
        (QUALITY_FIELD_HOST_MONOTONIC_NS, (), "i8"),
        (QUALITY_FIELD_SENSOR_AGE_NS, (), "i8"),
        (QUALITY_FIELD_VALID_FOR_TRAINING_RECOMMENDED, (), "?"),
        (QUALITY_FIELD_VALID_FOR_TRAINING_STRICT, (), "?"),
        (QUALITY_FIELD_REASON_CODES, (), string_dtype),
        ("quality/sample_sequence", (), "i8"),
        ("quality/firmware_timestamp", (), "f8"),
        ("quality/pose_host_monotonic_ns", (), "i8"),
        ("quality/gripper_host_monotonic_ns", (), "i8"),
        ("quality/camera_host_monotonic_ns", (), "i8"),
    )
    return {
        name: _create_extendable_dataset(h5, name, shape, dtype, chunk_shape)
        for name, shape, dtype in fields
    }


def _append_quality_metadata(datasets, row):
    values = {
        QUALITY_FIELD_SCHEMA_VERSION: DATA_QUALITY_SCHEMA_VERSION,
        QUALITY_FIELD_HOST_MONOTONIC_NS: int(row["host_monotonic_ns"]),
        QUALITY_FIELD_SENSOR_AGE_NS: int(row["sensor_age_ns"]),
        QUALITY_FIELD_VALID_FOR_TRAINING_RECOMMENDED: bool(row["valid_for_training_recommended"]),
        QUALITY_FIELD_VALID_FOR_TRAINING_STRICT: bool(row["valid_for_training_strict"]),
        QUALITY_FIELD_REASON_CODES: quality_reasons_to_json(row["reason_codes"]),
        "quality/sample_sequence": int(row["sample_sequence"]),
        "quality/firmware_timestamp": float(row["firmware_timestamp"]),
        "quality/pose_host_monotonic_ns": int(row["pose_host_monotonic_ns"]),
        "quality/gripper_host_monotonic_ns": int(row["gripper_host_monotonic_ns"]),
        "quality/camera_host_monotonic_ns": int(row["camera_host_monotonic_ns"]),
    }
    for key, value in values.items():
        _append_scalar(datasets[key], value)


def _quality_row_from_snapshot(sensor_snapshot, camera_snapshot, frame_idx, host_monotonic_ns):
    pose_ts = sensor_snapshot.get("pose_host_monotonic_ns")
    gripper_ts = sensor_snapshot.get("gripper_host_monotonic_ns")
    camera_ts = camera_snapshot.get("host_monotonic_ns")

    pose_age_ns = host_monotonic_ns - int(pose_ts) if pose_ts is not None else SENSOR_STALE_NS + 1
    gripper_age_ns = host_monotonic_ns - int(gripper_ts) if gripper_ts is not None else SENSOR_STALE_NS + 1
    camera_age_ns = host_monotonic_ns - int(camera_ts) if camera_ts is not None else SENSOR_STALE_NS + 1
    sensor_age_ns = max(pose_age_ns, gripper_age_ns)

    reasons = []
    if pose_age_ns > SENSOR_STALE_NS:
        reasons.append(QUALITY_REASON_STALE_POSE)
    if gripper_age_ns > SENSOR_STALE_NS:
        reasons.append(QUALITY_REASON_STALE_GRIPPER)
    if frame_idx < 0:
        reasons.append(QUALITY_REASON_MP4_FRAME_MISSING)
    elif camera_age_ns > SENSOR_STALE_NS:
        reasons.append(QUALITY_REASON_STALE_CAMERA)
    if not reasons:
        reasons.append(QUALITY_REASON_OK)

    local_valid = reasons == [QUALITY_REASON_OK]
    return {
        "host_monotonic_ns": host_monotonic_ns,
        "sensor_age_ns": sensor_age_ns,
        "valid_for_training_recommended": evaluate_quality_preset("OK", local_valid, "clear", False, "recommended"),
        "valid_for_training_strict": evaluate_quality_preset("OK", local_valid, "clear", False, "strict"),
        "reason_codes": tuple(reasons),
        "sample_sequence": sensor_snapshot.get("sample_sequence", 0),
        "firmware_timestamp": (
            float("nan") if sensor_snapshot.get("firmware_timestamp") is None else float(sensor_snapshot["firmware_timestamp"])
        ),
        "pose_host_monotonic_ns": -1 if pose_ts is None else int(pose_ts),
        "gripper_host_monotonic_ns": -1 if gripper_ts is None else int(gripper_ts),
        "camera_host_monotonic_ns": -1 if camera_ts is None else int(camera_ts),
    }

def start_recording():
    with rec_lock:
        if recording['active']: return
        ts_str   = datetime.now().strftime("%Y%m%d_%H%M%S")
        h5_path  = os.path.join(SAVE_DIR, f"episode_{ts_str}.h5")
        mp4_path = os.path.join(SAVE_DIR, f"episode_{ts_str}.mp4")
        writer   = cv2.VideoWriter(mp4_path, cv2.VideoWriter_fourcc(*'mp4v'), CAM_FPS, (CAM_W, CAM_H))
        h5       = h5py.File(h5_path, 'w')
        h5.attrs["phantom_trocar_index"] = (
            -1 if PHANTOM_TROCAR_INDEX is None else int(PHANTOM_TROCAR_INDEX)
        )
        h5.attrs["save_dir"] = os.path.abspath(SAVE_DIR)
        write_digital_twin_episode_metadata(
            h5,
            latest_digital_twin_reset_report,
            phantom_trocar_index=PHANTOM_TROCAR_INDEX,
        )

        recording['ds_ts']           = _create_extendable_dataset(h5, 'timestamp',    (),    'f8', CHUNK)
        recording['ds_rcm_pos']      = _create_extendable_dataset(h5, 'rcm_position', (3,),  'f4', CHUNK)
        recording['ds_rcm_quat_rel'] = _create_extendable_dataset(h5, 'rcm_quat_rel', (4,),  'f4', CHUNK)
        recording['ds_raw_quat']     = _create_extendable_dataset(h5, 'raw_quat',     (4,),  'f4', CHUNK)
        recording['ds_dist']         = _create_extendable_dataset(h5, 'dist',         (),    'f4', CHUNK)
        recording['ds_grip']         = _create_extendable_dataset(h5, 'grip',         (),    'f4', CHUNK)
        recording['ds_frame_idx']    = _create_extendable_dataset(h5, 'frame_idx',    (),    'i8', CHUNK)
        quality_datasets = _create_quality_datasets(h5, CHUNK)
        gripper_datasets = create_gripper_datasets(h5, CHUNK)
        followability_datasets = create_followability_datasets(h5, CHUNK)
        followability_gate = DigitalTwinRecordingGate()

        recording.update({
            'active': True, 'h5_file': h5, 'h5_path': h5_path, 'mp4_path': mp4_path,
            'writer': writer, 'index': 0, 'start_ts': time.time(),
            'quality_datasets': quality_datasets,
            'gripper_datasets': gripper_datasets,
            'followability_datasets': followability_datasets,
            'followability_gate': followability_gate,
        })
        print(f"\n🔴 녹화 시작  →  {h5_path}")

def stop_recording():
    with rec_lock:
        if not recording['active']: return
        recording['active'] = False
        if recording['writer']:  recording['writer'].release()
        if recording['h5_file']: recording['h5_file'].flush(); recording['h5_file'].close()
        print(f"\n⏹  녹화 중지  — {recording['index']} 샘플 저장됨\n")

def _append_scalar(ds, value): ds.resize(ds.shape[0] + 1, axis=0); ds[-1] = value
def _append_vector(ds, vec):   ds.resize(ds.shape[0] + 1, axis=0); ds[-1] = vec

# ──────────────────────────────────────────
# 6. 데이터 처리 + ROS2 퍼블리시 + HDF5 저장 통합 스레드 (30Hz)
# ──────────────────────────────────────────
def data_and_publish_thread_fn():
    global q_ref
    target_dt = 1.0 / CAM_FPS

    while latest_sensor['running']:
        start_t = time.time()

        with data_lock:
            sensor_snapshot = dict(latest_sensor)
            quat = list(sensor_snapshot['quat'])
            dist = sensor_snapshot['dist']
            grip = sensor_snapshot['grip']
        # 락 범위 최소화: 참조만 락 안에서, .copy()는 락 밖에서 수행
        with camera_lock:
            camera_snapshot = dict(latest_frame)
        bgr_src = camera_snapshot['bgr']
        bgr = bgr_src.copy() if bgr_src is not None else None

        if q_ref is not None:
            r_rel        = R.from_quat(q_ref).inv() * R.from_quat(quat)
            rotated_axes = r_rel.apply(np.eye(3))
            gripper_pos  = dist * rotated_axes[0]   # trocar 기준 위치 (mm)
            quat_arr     = r_rel.as_quat()           # [x, y, z, w]

            # ── ROS2 퍼블리시 (녹화 여부 무관, 항상 전송) ──
            pose_msg = Pose()
            pose_msg.position.x    = float(gripper_pos[0] / 1000.0)
            pose_msg.position.y    = float(gripper_pos[1] / 1000.0)
            pose_msg.position.z    = float(gripper_pos[2] / 1000.0)
            pose_msg.orientation.x = float(quat_arr[0])
            pose_msg.orientation.y = float(quat_arr[1])
            pose_msg.orientation.z = float(quat_arr[2])
            pose_msg.orientation.w = float(quat_arr[3])
            pose_pub.publish(pose_msg)

            grip_msg      = Float32()
            grip_msg.data = hardware_grip_to_raw_command(grip)
            grip_pub.publish(grip_msg)

            # ── HDF5/MP4 저장 (녹화 중일 때만) ──
            if recording['active']:
                with rec_lock:
                    if recording['active']:
                        vid_idx = -1
                        if bgr is not None and recording['writer']:
                            if bgr.shape[1] == CAM_W and bgr.shape[0] == CAM_H:
                                recording['writer'].write(bgr)
                            else:
                                recording['writer'].write(cv2.resize(bgr, (CAM_W, CAM_H)))
                            vid_idx = recording['index']

                        ts_now = time.time() - recording['start_ts']
                        _append_scalar(recording['ds_ts'],           ts_now)
                        _append_vector(recording['ds_rcm_pos'],      gripper_pos.astype(np.float32))
                        _append_vector(recording['ds_rcm_quat_rel'], quat_arr.astype(np.float32))
                        _append_vector(recording['ds_raw_quat'],     np.array(quat, dtype=np.float32))
                        _append_scalar(recording['ds_dist'],         float(dist))
                        _append_scalar(recording['ds_grip'],         float(grip))
                        _append_scalar(recording['ds_frame_idx'],    vid_idx)
                        quality_row = _quality_row_from_snapshot(
                            sensor_snapshot, camera_snapshot, vid_idx, time.monotonic_ns()
                        )
                        _append_quality_metadata(recording['quality_datasets'], quality_row)
                        append_gripper_metadata(recording['gripper_datasets'], grip)
                        append_followability_metadata(
                            recording['followability_datasets'],
                            latest_followability_report,
                            recording['followability_gate'],
                        )
                        recording['index'] += 1

        elapsed = time.time() - start_t
        if target_dt > elapsed:
            time.sleep(target_dt - elapsed)

rec_thread = threading.Thread(target=data_and_publish_thread_fn, daemon=True)
rec_thread.start()

# ──────────────────────────────────────────
# 7. Matplotlib 초기화
# ──────────────────────────────────────────
fig = plt.figure(figsize=(10, 6))
fig.canvas.manager.set_window_title("Laparoscopic Recorder + ROS2 Dashboard")

ax_3d   = fig.add_subplot(2, 2, (1, 3), projection='3d')
ax_dist = fig.add_subplot(2, 2, 2)
ax_info = fig.add_subplot(2, 2, 4)
ax_info.axis('off')

lim = 400
ax_3d.set_xlim([-lim, lim]); ax_3d.set_ylim([-lim, lim]); ax_3d.set_zlim([-lim, lim])
ax_3d.set_xlabel('X (mm)'); ax_3d.set_ylabel('Y (mm)'); ax_3d.set_zlabel('Z (mm)')
for v in [[-lim,lim],[0,0],[0,0]], [[0,0],[-lim,lim],[0,0]], [[0,0],[0,0],[-lim,lim]]:
    ax_3d.plot(v[0], v[1], v[2], 'k--', alpha=0.15, linewidth=0.8)
ax_3d.scatter(0, 0, 0, color='black', s=80, marker='o')

line_shaft, = ax_3d.plot([], [], [], color='gray',  linewidth=4, alpha=0.7)
line_x,     = ax_3d.plot([], [], [], color='r',     linewidth=3)
line_y,     = ax_3d.plot([], [], [], color='g',     linewidth=3)
line_z,     = ax_3d.plot([], [], [], color='b',     linewidth=3)

bar_dist = ax_dist.barh(['Depth (mm)'], [0], color='cornflowerblue')
ax_dist.set_xlim([-50, 350])
txt_dist = ax_dist.text(5, 0, "0.0", va='center', fontsize=8)

info_text = ax_info.text(
    0.5, 0.5, "", transform=ax_info.transAxes,
    ha='center', va='center', fontsize=10, family='monospace',
    bbox=dict(boxstyle='round', fc='#f0f0f0', ec='gray', alpha=0.7),
)

def on_key(event):
    global q_ref
    key = (event.key or '').lower()
    if key == 'c':
        with data_lock: q_ref = list(latest_sensor['quat'])
        print("🎯 RCM 좌표계 영점 설정 완료")
    elif key == 'r':
        stop_recording() if recording['active'] else start_recording()
    elif key == 'q':
        stop_recording()
        latest_sensor['running'] = False
        plt.close('all')

fig.canvas.mpl_connect('key_press_event', on_key)

preview_timer = fig.canvas.new_timer(interval=max(1, int(1000 / CAM_FPS)))
preview_timer.add_callback(update_camera_preview)
preview_timer.start()

# ──────────────────────────────────────────
# 8. 화면 업데이트 (20Hz)
# ──────────────────────────────────────────
def update(frame_num):
    global q_ref

    with data_lock:
        current_quat = list(latest_sensor['quat'])
        dist = latest_sensor['dist']
        grip = latest_sensor['grip']

    if q_ref is None:
        q_ref = current_quat
        print("✅ 첫 데이터 수신 — 현재 자세를 RCM 기준으로 설정")

    r_rel        = R.from_quat(q_ref).inv() * R.from_quat(current_quat)
    rotated_axes = r_rel.apply(np.eye(3))
    gripper_pos  = dist * rotated_axes[0]
    imu_pos      = -dist * rotated_axes[0]

    # ROS2 퍼블리시 상태 표시 포함한 타이틀
    pub_grip_val = hardware_grip_to_raw_command(grip)
    ax_3d.set_title(
        f"3D Kinematics [C=zero | R=rec | Q=quit]{'  🔴 REC' if recording['active'] else ''}"
        f"\nROS2: Pose={gripper_pos[0]/1000:.3f},{gripper_pos[1]/1000:.3f},{gripper_pos[2]/1000:.3f}m  Grip→{pub_grip_val:.1f}",
        fontsize=8,
    )

    line_shaft.set_data_3d(
        [imu_pos[0], gripper_pos[0]],
        [imu_pos[1], gripper_pos[1]],
        [imu_pos[2], gripper_pos[2]],
    )
    ends = [gripper_pos + rotated_axes[i] * 80 for i in range(3)]
    line_x.set_data_3d([gripper_pos[0], ends[0][0]], [gripper_pos[1], ends[0][1]], [gripper_pos[2], ends[0][2]])
    line_y.set_data_3d([gripper_pos[0], ends[1][0]], [gripper_pos[1], ends[1][1]], [gripper_pos[2], ends[1][2]])
    line_z.set_data_3d([gripper_pos[0], ends[2][0]], [gripper_pos[1], ends[2][1]], [gripper_pos[2], ends[2][2]])

    bar_dist[0].set_width(dist)
    txt_dist.set_position((max(0, dist) + 5, 0))
    txt_dist.set_text(f"{dist:.1f}")
    ax_dist.set_title(f"Insertion: {dist:.1f} mm | Grip: {float(grip):.1f}%", fontsize=9)

    if recording['active']:
        elapsed = time.time() - recording['start_ts']
        info_text.set_text(f"● RECORDING\nSamples : {recording['index']}\nElapsed : {elapsed:.1f} s\nROS2: Publishing")
        info_text.set_color('red')
        info_text.set_bbox(dict(boxstyle='round', fc='#fff0f0', ec='red', alpha=0.7))
    else:
        info_text.set_text("■  STANDBY\n\n[R] Record\n[C] Zero RCM\n[Q] Quit\nROS2: Publishing")
        info_text.set_color('black')
        info_text.set_bbox(dict(boxstyle='round', fc='#f0f0f0', ec='gray', alpha=0.7))

ani = animation.FuncAnimation(fig, update, interval=50, cache_frame_data=False)

plt.tight_layout()
try:
    plt.show()
except KeyboardInterrupt:
    pass
finally:
    stop_recording()
    preview_timer.stop()
    latest_sensor['running'] = False
    if cap: cap.release()
    if ser.is_open: ser.close()
    cv2.destroyAllWindows()
    ros_node.destroy_node()
    rclpy.shutdown()
    print("프로그램 종료.")
