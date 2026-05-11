"""
Laparoscopic Instrument Dataset Visualizer
==========================================
- 수집된 데이터셋 폴더에서 에피소드를 선택하여 재생
- dataset_recorder.py와 동일한 레이아웃으로 시각화
- H5(센서 데이터) + MP4(카메라 영상) 동기 재생

단축키:
  Space       : 일시정지 / 재생
  ← / →      : 30 프레임 뒤로 / 앞으로
  Home / End  : 처음 / 끝으로 이동
  + / -       : 재생 속도 2배 / 0.5배
  R           : 처음부터 다시 재생
  Q           : 종료
"""

import os
import sys
import time
import h5py
import cv2
import numpy as np
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from scipy.spatial.transform import Rotation as R

try:
    from .camera_frame_utils import center_crop_to_height_square
except ImportError:
    from camera_frame_utils import center_crop_to_height_square


# ─── 1. 에피소드 탐색 및 선택 ────────────────────────────────────────────────

def find_episodes(data_dir: str) -> list[dict]:
    """폴더 내 .h5 파일을 기준으로 에피소드 목록을 구성한다."""
    try:
        files = set(os.listdir(data_dir))
    except FileNotFoundError:
        print(f"❌ 폴더를 찾을 수 없습니다: {data_dir}")
        sys.exit(1)

    h5_files = sorted(f for f in files if f.endswith(".h5"))
    if not h5_files:
        print(f"❌ {data_dir} 안에 .h5 파일이 없습니다.")
        sys.exit(1)

    episodes = []
    for h5_name in h5_files:
        base = h5_name[:-3]
        mp4_name = base + ".mp4"
        episodes.append({
            "base":  base,
            "h5":    h5_name,
            "mp4":   mp4_name if mp4_name in files else None,
        })
    return episodes


def select_episode(data_dir: str) -> dict:
    episodes = find_episodes(data_dir)

    print(f"\n=== 에피소드 목록  ({data_dir}) ===")
    for i, ep in enumerate(episodes):
        mp4_tag = "MP4 ✅" if ep["mp4"] else "MP4 ❌"
        # H5 파일 크기에서 샘플 수 추정
        try:
            with h5py.File(os.path.join(data_dir, ep["h5"]), "r") as f:
                n = f["timestamp"].shape[0]
                dur = f["timestamp"][-1] if n > 0 else 0.0
            size_info = f"{n} samples  {dur:.1f}s"
        except Exception:
            size_info = "읽기 실패"
        print(f"  [{i+1:2d}]  {ep['base']}   {mp4_tag}   ({size_info})")

    print()
    while True:
        raw = input("번호 선택 (q 종료): ").strip()
        if raw.lower() == "q":
            sys.exit(0)
        try:
            idx = int(raw) - 1
            if 0 <= idx < len(episodes):
                return episodes[idx]
        except ValueError:
            pass
        print("⚠️ 유효한 번호를 입력하세요.")


# ─── 2. 데이터 로드 ──────────────────────────────────────────────────────────

def load_h5(h5_path: str) -> dict:
    with h5py.File(h5_path, "r") as f:
        data = {
            "timestamp":    f["timestamp"][:],        # (N,)   float64
            "rcm_pos":      f["rcm_position"][:],     # (N, 3) float32  mm
            "rcm_quat_rel": f["rcm_quat_rel"][:],     # (N, 4) float32  xyzw
            "raw_quat":     f["raw_quat"][:],         # (N, 4) float32
            "dist":         f["dist"][:],             # (N,)   float32  mm
            "grip":         f["grip"][:],             # (N,)   float32  %
            "frame_idx":    f["frame_idx"][:],        # (N,)   int64
        }
    return data


def load_video_frames(mp4_path: str, frame_idxs: np.ndarray) -> dict:
    """mp4 파일에서 frame_idx에 해당하는 프레임을 순차 로드 (fast sequential read)."""
    cap = cv2.VideoCapture(mp4_path)
    if not cap.isOpened():
        print(f"⚠️ MP4 열기 실패: {mp4_path}")
        return {}

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    needed = sorted(set(int(fi) for fi in frame_idxs if 0 <= fi < total))
    if not needed:
        cap.release()
        return {}

    print(f"  비디오 프레임 로드 중 ({len(needed)} / {total} frames)...", end="", flush=True)
    frames: dict[int, np.ndarray] = {}
    needed_set = set(needed)
    cur = 0
    for fi in needed:
        if fi > cur:
            cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
            cur = fi
        ret, frame = cap.read()
        if ret:
            frames[fi] = center_crop_to_height_square(frame)
        cur += 1
    cap.release()
    print(f" 완료 ({len(frames)} 로드)")
    return frames


# ─── 3. Matplotlib 레이아웃 초기화 ───────────────────────────────────────────

def build_figure(episode_name: str):
    """dataset_recorder.py 와 동일한 레이아웃의 figure를 생성한다."""
    fig = plt.figure(figsize=(10, 6))
    fig.canvas.manager.set_window_title(f"Episode Viewer — {episode_name}")

    ax_3d   = fig.add_subplot(2, 2, (1, 3), projection="3d")   # 좌측 3D
    ax_dist = fig.add_subplot(2, 2, 2)                          # 우상단 바
    ax_info = fig.add_subplot(2, 2, 4)                          # 우하단 텍스트
    ax_info.axis("off")

    # 3D 축 설정
    lim = 400
    ax_3d.set_xlim([-lim, lim])
    ax_3d.set_ylim([-lim, lim])
    ax_3d.set_zlim([-lim, lim])
    ax_3d.set_xlabel("X (mm)")
    ax_3d.set_ylabel("Y (mm)")
    ax_3d.set_zlabel("Z (mm)")
    for v in ([[-lim, lim], [0, 0], [0, 0]],
              [[0, 0], [-lim, lim], [0, 0]],
              [[0, 0], [0, 0], [-lim, lim]]):
        ax_3d.plot(v[0], v[1], v[2], "k--", alpha=0.15, linewidth=0.8)
    ax_3d.scatter(0, 0, 0, color="black", s=80, marker="o")

    # 아티스트 생성 (set_data_3d로 매 프레임 업데이트)
    line_shaft, = ax_3d.plot([], [], [], color="gray",  linewidth=4, alpha=0.7)
    line_x,     = ax_3d.plot([], [], [], color="r",     linewidth=3)
    line_y,     = ax_3d.plot([], [], [], color="g",     linewidth=3)
    line_z,     = ax_3d.plot([], [], [], color="b",     linewidth=3)

    # 축 레이블 텍스트 (3D)
    lbl_x = ax_3d.text(0, 0, 0, "+X", color="r",  fontsize=9, fontweight="bold")
    lbl_y = ax_3d.text(0, 0, 0, "+Y", color="g",  fontsize=9, fontweight="bold")
    lbl_z = ax_3d.text(0, 0, 0, "+Z", color="b",  fontsize=9, fontweight="bold")

    # 트로카 원점 범례
    from matplotlib.lines import Line2D
    legend_elems = [
        Line2D([0], [0], color="gray", lw=4, alpha=0.7,      label="Shaft"),
        Line2D([0], [0], marker="o", color="w",
               markerfacecolor="black", markersize=8,          label="Trocar (0,0,0)"),
        Line2D([0], [0], color="r", lw=3,                     label="Gripper +X"),
        Line2D([0], [0], color="g", lw=3,                     label="Gripper +Y"),
        Line2D([0], [0], color="b", lw=3,                     label="Gripper +Z"),
    ]
    ax_3d.legend(handles=legend_elems, loc="upper left", fontsize=8)

    # Depth 바 차트
    bar_dist = ax_dist.barh(["Depth (mm)"], [0], color="cornflowerblue")
    ax_dist.set_xlim([-50, 350])
    txt_dist = ax_dist.text(5, 0, "0.0", va="center", fontsize=8)

    # 정보 패널
    info_text = ax_info.text(
        0.5, 0.5, "",
        transform=ax_info.transAxes,
        ha="center", va="center",
        fontsize=10, family="monospace",
        bbox=dict(boxstyle="round", fc="#f0f0f0", ec="gray", alpha=0.7),
    )

    artists = dict(
        line_shaft=line_shaft, line_x=line_x, line_y=line_y, line_z=line_z,
        lbl_x=lbl_x, lbl_y=lbl_y, lbl_z=lbl_z,
        bar_dist=bar_dist, txt_dist=txt_dist, info_text=info_text,
        ax_3d=ax_3d, ax_dist=ax_dist,
    )
    return fig, artists


class EpisodeReplayDashboard:
    """Non-blocking dashboard with the same layout as the dataset visualizer."""

    def __init__(self, data: dict, frames: dict, episode_name: str):
        self.data = data
        self.frames = frames
        self.n = len(data["timestamp"])
        self.timestamps = data["timestamp"]
        self.fig, self.art = build_figure(episode_name)
        self.closed = False
        self.fig.canvas.mpl_connect("key_press_event", self._on_key)
        plt.tight_layout()

    def _on_key(self, event):
        key = (event.key or "").lower()
        if key == "q":
            self.closed = True
            plt.close(self.fig)
            cv2.destroyAllWindows()

    def update(self, idx: int, *, paused: bool = False, speed: float = 1.0):
        if self.closed or self.n <= 0:
            return
        i = max(0, min(int(idx), self.n - 1))

        rcm_pos  = self.data["rcm_pos"][i]
        quat_rel = self.data["rcm_quat_rel"][i]
        dist     = float(self.data["dist"][i])
        grip     = float(self.data["grip"][i])
        ts       = float(self.timestamps[i])
        fi       = int(self.data["frame_idx"][i])

        rotated_axes = R.from_quat(quat_rel).apply(np.eye(3))
        inst_x       = rotated_axes[0]
        gripper_pos  = rcm_pos
        imu_pos      = -dist * inst_x

        arrow = 80
        ends = [gripper_pos + rotated_axes[j] * arrow for j in range(3)]
        status = "PAUSED" if paused else "PLAYING"
        self.art["ax_3d"].set_title(
            f"3D Kinematics  [{status}  x{speed:.2f}]  [Q=quit]\n"
            f"t = {ts:.2f} s    Sample {i+1} / {self.n}",
            fontsize=8,
        )

        self.art["line_shaft"].set_data_3d(
            [imu_pos[0], gripper_pos[0]],
            [imu_pos[1], gripper_pos[1]],
            [imu_pos[2], gripper_pos[2]],
        )
        self.art["line_x"].set_data_3d(
            [gripper_pos[0], ends[0][0]],
            [gripper_pos[1], ends[0][1]],
            [gripper_pos[2], ends[0][2]],
        )
        self.art["line_y"].set_data_3d(
            [gripper_pos[0], ends[1][0]],
            [gripper_pos[1], ends[1][1]],
            [gripper_pos[2], ends[1][2]],
        )
        self.art["line_z"].set_data_3d(
            [gripper_pos[0], ends[2][0]],
            [gripper_pos[1], ends[2][1]],
            [gripper_pos[2], ends[2][2]],
        )
        for j, key in enumerate(("lbl_x", "lbl_y", "lbl_z")):
            self.art[key].set_position_3d(ends[j])

        self.art["bar_dist"][0].set_width(dist)
        self.art["txt_dist"].set_position((max(0, dist) + 5, 0))
        self.art["txt_dist"].set_text(f"{dist:.1f}")
        self.art["ax_dist"].set_title(
            f"Insertion: {dist:.1f} mm  |  Grip: {int(grip)} %", fontsize=9
        )

        progress_pct = i / max(self.n - 1, 1) * 100
        bar_len = 20
        filled = int(progress_pct / 100 * bar_len)
        prog_bar = "#" * filled + "." * (bar_len - filled)
        self.art["info_text"].set_text(
            f"{status}\n\n"
            f"Sample : {i+1:4d} / {self.n}\n"
            f"Time   : {ts:6.2f} s / {self.timestamps[-1]:.2f} s\n"
            f"Depth  : {dist:6.1f} mm\n"
            f"Grip   : {int(grip):3d} %\n\n"
            f"[{prog_bar}]\n"
            f"{progress_pct:5.1f} %"
        )

        if fi >= 0 and fi in self.frames:
            cv2.imshow("Camera Feed", self.frames[fi])
            cv2.waitKey(1)
        elif self.frames:
            sample_frame = next(iter(self.frames.values()))
            blank = np.zeros_like(sample_frame)
            cv2.putText(blank, "No frame", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (128, 128, 128), 2)
            cv2.imshow("Camera Feed", blank)
            cv2.waitKey(1)

        self.fig.canvas.draw_idle()
        plt.pause(0.001)

    def close(self):
        self.closed = True
        plt.close(self.fig)
        cv2.destroyAllWindows()


# ─── 4. 메인 재생기 ──────────────────────────────────────────────────────────

def run_visualizer(data: dict, frames: dict, episode_name: str):
    n = len(data["timestamp"])
    timestamps = data["timestamp"]

    fig, art = build_figure(episode_name)

    # 재생 상태 (dict로 클로저 공유)
    pb = {
        "idx":        0,
        "paused":     False,
        "speed":      1.0,
        "wall_start": time.time(),
        "data_off":   0.0,   # 현재 재생 기준 타임스탬프 오프셋
    }

    def reset_clock(from_idx: int = 0):
        pb["idx"]        = from_idx
        pb["wall_start"] = time.time()
        pb["data_off"]   = timestamps[from_idx]

    reset_clock(0)

    # ── 키 핸들러 ──────────────────────────────────────────────────────────
    def on_key(event):
        key = (event.key or "").lower()
        if key == " ":
            pb["paused"] = not pb["paused"]
            if not pb["paused"]:
                reset_clock(pb["idx"])       # 재개 시 클럭 재동기화
        elif key == "right":
            reset_clock(min(pb["idx"] + 30, n - 1))
        elif key == "left":
            reset_clock(max(pb["idx"] - 30, 0))
        elif key == "home":
            reset_clock(0)
        elif key == "end":
            reset_clock(n - 1); pb["paused"] = True
        elif key in ("+", "="):
            pb["speed"] = min(pb["speed"] * 2.0, 8.0)
            reset_clock(pb["idx"])
        elif key == "-":
            pb["speed"] = max(pb["speed"] / 2.0, 0.25)
            reset_clock(pb["idx"])
        elif key == "r":
            reset_clock(0); pb["paused"] = False
        elif key == "q":
            plt.close("all")
            cv2.destroyAllWindows()

    fig.canvas.mpl_connect("key_press_event", on_key)

    # ── 프레임 업데이트 함수 ────────────────────────────────────────────────
    def update(_frame_num):
        # 재생 중이면 실벽 시계 기반으로 인덱스 결정
        if not pb["paused"]:
            elapsed = (time.time() - pb["wall_start"]) * pb["speed"]
            target_ts = pb["data_off"] + elapsed
            i = int(np.searchsorted(timestamps, target_ts))
            i = min(i, n - 1)
            pb["idx"] = i
            if i >= n - 1:
                pb["paused"] = True   # 끝 도달 시 일시정지
        else:
            i = pb["idx"]

        # ── 데이터 추출 ────────────────────────────────────────────────────
        rcm_pos  = data["rcm_pos"][i]        # (3,) mm
        quat_rel = data["rcm_quat_rel"][i]   # (4,) xyzw
        dist     = float(data["dist"][i])    # mm
        grip     = float(data["grip"][i])    # %
        ts       = float(timestamps[i])
        fi       = int(data["frame_idx"][i])

        # ── 회전 행렬 계산 ─────────────────────────────────────────────────
        rotated_axes = R.from_quat(quat_rel).apply(np.eye(3))   # (3, 3)
        inst_x       = rotated_axes[0]
        gripper_pos  = rcm_pos                                   # 녹화 시 저장된 값
        imu_pos      = -dist * inst_x

        # ── 3D 축 제목 ─────────────────────────────────────────────────────
        ARROW = 80
        ends = [gripper_pos + rotated_axes[j] * ARROW for j in range(3)]

        status = "⏸ PAUSED" if pb["paused"] else "▶ PLAYING"
        art["ax_3d"].set_title(
            f"3D Kinematics  [{status}  ×{pb['speed']:.2f}]  "
            f"[Space=pause | ←/→=skip | +/-=speed | R=reset | Q=quit]\n"
            f"t = {ts:.2f} s    Sample {i+1} / {n}",
            fontsize=8,
        )

        art["line_shaft"].set_data_3d(
            [imu_pos[0], gripper_pos[0]],
            [imu_pos[1], gripper_pos[1]],
            [imu_pos[2], gripper_pos[2]],
        )
        art["line_x"].set_data_3d(
            [gripper_pos[0], ends[0][0]],
            [gripper_pos[1], ends[0][1]],
            [gripper_pos[2], ends[0][2]],
        )
        art["line_y"].set_data_3d(
            [gripper_pos[0], ends[1][0]],
            [gripper_pos[1], ends[1][1]],
            [gripper_pos[2], ends[1][2]],
        )
        art["line_z"].set_data_3d(
            [gripper_pos[0], ends[2][0]],
            [gripper_pos[1], ends[2][1]],
            [gripper_pos[2], ends[2][2]],
        )
        for j, key in enumerate(("lbl_x", "lbl_y", "lbl_z")):
            art[key].set_position_3d(ends[j])

        # ── Depth 바 차트 ──────────────────────────────────────────────────
        art["bar_dist"][0].set_width(dist)
        art["txt_dist"].set_position((max(0, dist) + 5, 0))
        art["txt_dist"].set_text(f"{dist:.1f}")
        art["ax_dist"].set_title(
            f"Insertion: {dist:.1f} mm  |  Grip: {int(grip)} %", fontsize=9
        )

        # ── 정보 패널 ──────────────────────────────────────────────────────
        progress_pct = i / max(n - 1, 1) * 100
        bar_len = 20
        filled = int(progress_pct / 100 * bar_len)
        prog_bar = "█" * filled + "░" * (bar_len - filled)

        art["info_text"].set_text(
            f"{status}\n\n"
            f"Sample : {i+1:4d} / {n}\n"
            f"Time   : {ts:6.2f} s / {timestamps[-1]:.2f} s\n"
            f"Depth  : {dist:6.1f} mm\n"
            f"Grip   : {int(grip):3d} %\n\n"
            f"[{prog_bar}]\n"
            f"{progress_pct:5.1f} %"
        )

        # ── 카메라 피드 (OpenCV 창) ────────────────────────────────────────
        if fi >= 0 and fi in frames:
            bgr = frames[fi]
            cv2.imshow("Camera Feed", bgr)
            cv2.waitKey(1)
        elif frames:
            # frame_idx가 없으면 빈 검정 프레임
            sample_frame = next(iter(frames.values()))
            blank = np.zeros_like(sample_frame)
            cv2.putText(blank, "No frame", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (128, 128, 128), 2)
            cv2.imshow("Camera Feed", blank)
            cv2.waitKey(1)

    ani = animation.FuncAnimation(fig, update, interval=50, cache_frame_data=False)

    plt.tight_layout()
    print("\n=== 재생 시작 ===")
    print("  Space : 일시정지/재생   ← → : 30프레임 이동   +/- : 속도 조절   R : 처음부터   Q : 종료")
    try:
        plt.show()
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()


# ─── main ────────────────────────────────────────────────────────────────────

def main():
    # 데이터 폴더 경로 지정
    if len(sys.argv) > 1:
        data_dir = sys.argv[1]
    else:
        raw = input("데이터 폴더 경로 (기본값: collected_data): ").strip()
        data_dir = raw if raw else "collected_data"

    data_dir = os.path.expanduser(data_dir)

    # 에피소드 선택
    ep = select_episode(data_dir)
    print(f"\n📂  에피소드 로드: {ep['base']}")

    # H5 로드
    h5_path = os.path.join(data_dir, ep["h5"])
    print("  H5 로드 중...", end="", flush=True)
    data = load_h5(h5_path)
    n = len(data["timestamp"])
    dur = data["timestamp"][-1] if n > 0 else 0.0
    print(f" 완료  ({n} samples, {dur:.1f} s)")

    # 비디오 로드
    frames: dict = {}
    if ep["mp4"]:
        mp4_path = os.path.join(data_dir, ep["mp4"])
        frames = load_video_frames(mp4_path, data["frame_idx"])

    # 시각화
    run_visualizer(data, frames, ep["base"])
    print("종료.")


if __name__ == "__main__":
    main()
