# Laparoscopic Dataset Annotator — 사용 설명서

> `dataset_annotator.py` v3  
> 복강경 수술 데이터셋(H5 + MP4)에 대한 **Crop / Task 구분 / 바늘 포인트** 어노테이션 GUI 도구

---

## 목차
1. [시스템 요구사항](#1-시스템-요구사항)
2. [설치](#2-설치)
3. [폴더 구조](#3-폴더-구조)
4. [실행 방법](#4-실행-방법)
5. [UI 구성](#5-ui-구성)
6. [어노테이션 절차](#6-어노테이션-절차)
7. [키보드 단축키](#7-키보드-단축키)
8. [출력 파일 형식](#8-출력-파일-형식)
9. [Windows 설치 참고사항](#9-windows-설치-참고사항)
10. [문제 해결](#10-문제-해결)

---

## 1. 시스템 요구사항

| 항목 | 최소 사양 |
|------|-----------|
| Python | 3.10 이상 |
| OS | Windows 10/11, macOS 12+, Ubuntu 20.04+ |
| RAM | 8 GB 이상 권장 |
| 디스플레이 | 1440 × 900 이상 권장 |

---

## 2. 설치

### 2-1. 패키지 설치 (공통)

```bash
pip install PyQt6 opencv-python h5py numpy scipy matplotlib
```

### 2-2. macOS

추가 설치 없이 위 명령어만으로 동작합니다.

```bash
# 가상환경 사용 권장
python3 -m venv .venv
source .venv/bin/activate
pip install PyQt6 opencv-python h5py numpy scipy matplotlib
```

### 2-3. Windows

```bat
:: 가상환경 사용 권장
python -m venv .venv
.venv\Scripts\activate
pip install PyQt6 opencv-python h5py numpy scipy matplotlib
```

> **Windows 주의사항**
> - `opencv-python` (pip 설치본)은 FFmpeg 기반 코덱을 내장하고 있어 별도 코덱 설치가 불필요합니다.
> - Python 공식 설치 파일([python.org](https://python.org)) 사용 권장. Microsoft Store 버전은 일부 경로 문제가 있을 수 있습니다.
> - 첫 실행 시 Windows Defender 방화벽 경고가 나타날 수 있으나, 네트워크를 사용하지 않으므로 무시하거나 허용하세요.

---

## 3. 폴더 구조

```
RALI/
├── raw_datasets/
│   └── phantom_trocar_0/          ← 여기를 GUI에서 선택
│       ├── episode_20260507_165759.h5
│       ├── episode_20260507_165759.mp4
│       ├── episode_20260507_170012.h5
│       └── ...
├── annotated_datasets/            ← 자동 생성됨
│   └── phantom_trocar_0/          ← 자동 생성됨
│       ├── episode_20260507_165759.h5
│       ├── episode_20260507_165759.mp4
│       └── ...
└── dataset_annotator.py
```

> **원본 파일은 절대 수정되지 않습니다.** 어노테이션 결과는 `annotated_datasets/` 아래에 별도로 저장됩니다.

---

## 4. 실행 방법

### 기본 실행

```bash
python dataset_annotator.py
```

### 폴더를 인자로 지정해서 실행 (선택 사항)

```bash
# macOS / Linux
python dataset_annotator.py /path/to/RALI/raw_datasets/phantom_trocar_0

# Windows
python dataset_annotator.py C:\path\to\RALI\raw_datasets\phantom_trocar_0
```

---

## 5. UI 구성

```
┌──────────────────────────────────────────────────────────────────────┐
│  [📁 데이터셋 폴더 열기]                                              │
│  ┌──────────┐  ┌─────────────────────────────────┐  ┌────────────┐  │
│  │          │  │                                 │  │ ① Crop     │  │
│  │ 에피소드  │  │        영상 프레임              │  │ ② Task 경계 │  │
│  │ 목록     │  │                                 │  │ ③ 바늘포인트│  │
│  │          │  ├─────────────────────────────────┤  │ ④ 저장     │  │
│  │ 🟢 완료  │  │      센서 시각화 (3D + 그립)    │  │            │  │
│  │ ⬜ 미완료 │  ├─────────────────────────────────┤  └────────────┘  │
│  └──────────┘  │       통합 타임라인              │                  │
│                ├─────────────────────────────────┤                  │
│                │  ⏮ ◀◀ ◀ ▶ ▶ ▶▶ ⏭   속도: 1.0×  │                  │
│                └─────────────────────────────────┘                  │
└──────────────────────────────────────────────────────────────────────┘
```

### 패널 설명

| 패널 | 설명 |
|------|------|
| **에피소드 목록** | 로드된 폴더의 H5 에피소드 목록. 🟢=어노테이션 완료, ⬜=미완료 |
| **영상 프레임** | 현재 스텝의 영상. 삽입점(INS)/추출점(EXT) 녹색 원 오버레이 |
| **센서 시각화** | 상단: RCM 3D 위치·방향 궤적. 하단: 전체 에피소드 그리퍼 개폐각 그래프 |
| **통합 타임라인** | Crop 범위 + Task 경계 + 재생 헤드를 하나의 위젯으로 통합 |
| **어노테이션 패널** | Crop, Task 경계, 바늘 포인트, 저장 컨트롤 |

### 통합 타임라인 핸들

| 핸들 | 모양 | 기능 |
|------|------|------|
| Crop 시작 | 회색 `◀` | 에피소드 시작점 지정 |
| Crop 끝 | 회색 `▶` | 에피소드 끝점 지정 |
| NP→INS 경계 | 흰색 사각형 | needle_position → insertion 전환 지점 |
| INS→EXT 경계 | 흰색 사각형 | insertion → extraction 전환 지점 |
| EXT→PULL 경계 | 흰색 사각형 | extraction → pull 전환 지점 |
| 재생 헤드 | 노란색 삼각형 | 현재 스텝 (빈 공간 클릭으로 탐색) |

### Task 색상

| Task | 색상 |
|------|------|
| `needle_position` | 파란색 |
| `insertion` | 초록색 |
| `extraction` | 주황색 |
| `pull` | 빨간색 |

---

## 6. 어노테이션 절차

### Step 1 — 폴더 열기
- `📁 데이터셋 폴더 열기` 버튼 클릭
- `raw_datasets/phantom_trocar_0` 와 같은 **서브셋 폴더**를 선택
  - (`raw_datasets` 상위 폴더를 선택하지 않도록 주의)

### Step 2 — 에피소드 로드
- 왼쪽 에피소드 목록에서 항목 클릭
- 이전에 저장된 어노테이션이 있으면 자동으로 복원됨

### Step 3 — Crop 설정
- 타임라인의 회색 `◀` `▶` 핸들을 드래그하거나
- 원하는 프레임으로 이동 후 오른쪽 패널의 `◀  현재→시작` / `현재→끝  ▶` 버튼 클릭

### Step 4 — Task 경계 설정
- 타임라인의 흰색 핸들 3개를 드래그하거나
- 원하는 프레임으로 이동 후 각 경계의 `현재로` 버튼 클릭
- 색상 밴드가 실시간으로 업데이트됨

### Step 5 — 바늘 포인트 설정
1. `🟢 삽입점 클릭 설정` 버튼 클릭 → 영상에 노란 테두리 표시됨
2. 영상에서 삽입점 위치를 클릭
3. `🟢 추출점 클릭 설정` 버튼 클릭 후 동일하게 추출점 클릭
4. `Esc` 키 또는 다른 작업으로 클릭 모드 해제

> 포인트를 잘못 찍었으면 `삽입 초기화` / `추출 초기화` 버튼으로 리셋 가능

### Step 6 — 저장
- `💾 어노테이션 저장 (H5 + MP4)` 버튼 클릭
- 삽입점 또는 추출점이 설정되지 않은 경우 **경고 다이얼로그** 표시 (무시하고 계속 저장 가능)
- 최종 확인 다이얼로그에서 Crop 범위·출력 경로 확인 후 `Yes`

---

## 7. 키보드 단축키

| 키 | 기능 |
|----|------|
| `Space` | 재생 / 정지 |
| `→` | 1 프레임 앞으로 |
| `←` | 1 프레임 뒤로 |
| `Shift + →` | 10 프레임 앞으로 |
| `Shift + ←` | 10 프레임 뒤로 |
| `Home` | 처음(Crop 시작)으로 이동 |
| `End` | 끝(Crop 끝)으로 이동 |
| `Esc` | 바늘 포인트 클릭 모드 해제 |
| `[` | Crop 시작을 현재 위치로 |
| `]` | Crop 끝을 현재 위치로 |

---

## 8. 출력 파일 형식

### H5 파일 구조

```
episode_XXXXXXXX_XXXXXX.h5
├── attrs
│   ├── annotation_original_crop_start   # 원본 기준 Crop 시작 index
│   ├── annotation_original_crop_end     # 원본 기준 Crop 끝 index
│   ├── annotation_original_n_steps      # 원본 총 스텝 수
│   ├── annotation_insertion_point       # [x, y] 정규화 좌표 (0~1)
│   └── annotation_extraction_point      # [x, y] 정규화 좌표 (0~1)
├── timestamp          (N,)    float64  — 0 기준 재정규화된 시간 (초)
├── rcm_position       (N, 3)  float64  — RCM 위치 (mm)
├── rcm_quat_rel       (N, 4)  float64  — 상대 쿼터니언
├── raw_quat           (N, 4)  float64  — 절대 쿼터니언
├── dist               (N,)    float64  — 삽입 깊이 (mm)
├── grip               (N,)    float64  — 그리퍼 개폐각 (%)
├── frame_idx          (N,)    int64    — MP4 내 프레임 인덱스 (재매핑됨)
├── task               (N,)    str      — 각 스텝의 task 라벨
└── annotation/
    ├── insertion_point   (N, 2)  float32  — 전 스텝에 동일 삽입점 타일
    └── extraction_point  (N, 2)  float32  — 전 스텝에 동일 추출점 타일
```

### MP4 파일
- **바늘 포인트 오버레이** (초록 원) 포함
- Crop 구간의 고유 프레임만 포함 (중복 제거)
- 프레임 크기: 원본과 동일한 정사각형 crop
- 코덱 우선순위: `avc1 (H.264)` → `mp4v (MPEG-4)` → `XVID (.avi)` 자동 선택

---

## 9. Windows 설치 참고사항

### 의존성 설치 확인

```bat
python -c "import PyQt6; print('PyQt6 OK')"
python -c "import cv2; print('OpenCV', cv2.__version__)"
python -c "import h5py; print('h5py', h5py.__version__)"
python -c "import matplotlib; print('matplotlib', matplotlib.__version__)"
python -c "import scipy; print('scipy OK')"
```

### 알려진 Windows 이슈

| 현상 | 원인 | 해결 |
|------|------|------|
| 실행해도 창이 안 뜸 | PyQt6 설치 누락 | `pip install PyQt6` |
| MP4 저장 시 파일이 0 bytes | 코덱 문제 | `pip install --upgrade opencv-python` (FFmpeg 내장 최신 버전) |
| H5 파일을 못 읽음 | hdf5 라이브러리 버전 문제 | `pip install --upgrade h5py` |
| 한글 경로에서 파일 못 찾음 | OpenCV 한글 경로 미지원 | 데이터 폴더를 영문 경로로 이동 (예: `C:\RALI\raw_datasets\phantom_trocar_0`) |
| 3D 시각화가 느림 | matplotlib backend 문제 | `pip install --upgrade matplotlib PyQt6` |

---

## 10. 문제 해결

### Q. 에피소드를 클릭해도 영상이 안 보임
- 해당 에피소드에 MP4 파일이 없는 경우 정상 (H5만 있으면 어노테이션은 가능, 영상은 검정 화면)
- MP4 파일이 있는데도 안 보이면 `opencv-python`이 제대로 설치되었는지 확인

### Q. annotated_datasets 폴더가 생성되지 않음
- 폴더 선택 시 `phantom_trocar_0` 같은 **서브셋 폴더**를 선택했는지 확인
- `raw_datasets` 상위 폴더를 선택하면 경로 계산이 달라짐

### Q. 저장된 어노테이션이 다시 열면 초기화됨
- `annotated_datasets/phantom_trocar_0/episode_xxx.h5` 파일이 존재하는지 확인
- 에피소드 목록에서 🟢 표시가 있으면 자동으로 이전 어노테이션을 불러옴

### Q. Space 키를 눌렀을 때 다른 버튼이 눌림
- 앱을 재시작하거나 마우스로 영상 영역을 한 번 클릭한 뒤 사용
- (v3부터 앱 레벨 이벤트 필터로 Space는 항상 재생/정지로만 동작)

### Q. 3D 시각화가 아예 안 뜸 (ImportError: mpl_toolkits)
```bash
pip install --upgrade matplotlib
```
