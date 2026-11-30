"""카메라 숫자들과 좌표 바꾸는 계산"""
import math
import numpy as np

W, H = 320, 180                                  # 그림 크기
FOCAL = 160.0 / math.tan(math.radians(40.0))     # 가로 시야각 80도 -> 초점거리 (픽셀)
CAM_H = 1.5                                      # 카메라 높이 (m)
PITCH = math.radians(8.0)                        # 카메라가 아래로 8도 숙여져 있다
HORIZON = 90.0 - FOCAL * math.tan(PITCH)         # 지평선이 있는 줄 (약 63)
LAB_TOP = 64                                     # 이 줄부터 아래(땅 쪽)만 색 라벨을 만든다

FRONT_FROM_CAM = 1.4      # 내 차 앞 범퍼는 카메라보다 1.4m 앞
REAR_FROM_CAM = 3.6       # 내 차 뒤 범퍼는 카메라보다 3.6m 뒤
CAR_HALF_W = 1.25         # 내 차 반폭 (바퀴 포함)
WHEELBASE = 3.24
REAR_AXLE_BACK = 2.84     # 카메라에서 뒷바퀴 축까지
MAX_WHEEL = 0.4           # 조향 30도 = 앞바퀴 0.4 rad

# ---------- 줄마다 땅까지 앞 거리, 가로 1픽셀이 몇 m 인지 ----------
_rows = np.arange(H) + 0.5
_yc = (_rows - 90.0) / FOCAL
_xd = math.cos(PITCH) - _yc * math.sin(PITCH)
_zd = math.sin(PITCH) + _yc * math.cos(PITCH)
with np.errstate(divide='ignore', invalid='ignore'):
    _t = np.where(_zd > 1e-4, CAM_H / _zd, np.inf)
GROUND_X = _t * _xd
GROUND_K = _t / FOCAL
ROW_TOP = int(np.argmax(GROUND_X <= 48.0))        # 48m 보다 가까운 땅만 도로 찾기에 쓴다


def ground_x_at(v):
    """줄 위치 v -> 땅까지 앞 거리 (지평선 위면 아주 큰 값)"""
    yc = (v - 90.0) / FOCAL
    zd = math.sin(PITCH) + yc * math.cos(PITCH)
    if zd <= 1e-4:
        return 1e3
    return CAM_H / zd * (math.cos(PITCH) - yc * math.sin(PITCH))


def project(X, Y, Z=0.0):
    """카메라 기준 3D 점 (앞 X, 오른쪽 Y, 높이 Z) -> 그림 좌표 (u, v)"""
    zc = X * math.cos(PITCH) + (CAM_H - Z) * math.sin(PITCH)
    yd = -X * math.sin(PITCH) + (CAM_H - Z) * math.cos(PITCH)
    return 160.0 + FOCAL * Y / zc, 90.0 + FOCAL * yd / zc


def project_many(X, Y):
    """땅 위 점 여러 개 -> 픽셀 (u, v) 정수 배열"""
    zc = X * math.cos(PITCH) + CAM_H * math.sin(PITCH)
    yd = -X * math.sin(PITCH) + CAM_H * math.cos(PITCH)
    return np.floor(160.0 + FOCAL * Y / zc).astype(int), np.floor(90.0 + FOCAL * yd / zc).astype(int)


# ---------- 위에서 본 지도(BEV) 칸 -> 라벨 배열 번호 (IPM, L6) ----------
# 카메라가 땅을 보는 건 앞 2.3m 부터지만, 차 옆/뒤 칸도 만들어 둔다
BX0, BDX, BNX = -6.2, 0.25, 230      # 뒤 6.2m ~ 앞 51m
BY0, BDY, BNY = -14.0, 0.25, 113     # 왼쪽 14m ~ 오른쪽 14m
_gx = BX0 + BDX * np.arange(BNX)
_gy = BY0 + BDY * np.arange(BNY)
BEV_X, BEV_Y = np.meshgrid(_gx, _gy, indexing='ij')     # 칸마다 (앞 X, 옆 Y) 좌표
with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
    _front = BEV_X > 1.0                                 # 카메라 뒤쪽 칸은 계산에서 뺀다
    _U, _V = project_many(np.where(_front, BEV_X, 10.0), BEV_Y)
_valid = _front & (_U >= 0) & (_U < W) & (_V >= ROW_TOP) & (_V < H)
BEV_IDX = np.where(_valid, (_V - LAB_TOP) * W + _U, -1)
