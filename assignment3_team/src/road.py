"""도로 찾기 (Lecture 6 도로/차선 인식)

1. 색으로 나눈 그림을 IPM 으로 위에서 본 지도(BEV, 0.25m 칸)로 바꾼다.
2. 지도에서 도로 왼쪽 끝 y_L, 오른쪽 끝 y_R 를 찾는다.
   중앙선 = (y_L + y_R) / 2, 도로 폭 = y_R - y_L
3. 가까운 곳은 차선 모델로 한 번에 맞추고, 먼 곳은 1m 씩 걸어가며 찾는다.
4. 지난 프레임 결과와 섞어서 값이 튀지 않게 한다.

좌표: 카메라 기준 X = 앞, Y = 오른쪽 (m)
도로 좌표: s = 중앙선 따라 간 거리, q = 중앙선에서 오른쪽으로 떨어진 거리
"""
import math
import numpy as np
from .camera import (BX0, BDX, BNX, BY0, BDY, BNY, BEV_IDX, BEV_X, BEV_Y, WHEELBASE, MAX_WHEEL, REAR_AXLE_BACK,
                     LAB_TOP, W, project_many)

import os
USE_LANE_MODEL = os.environ.get('A3_LANE_MODEL', '1') == '1'     # 비교 실험용 스위치
# 옆으로 찾다가 차를 만나면 멈출지 (끔: 도로 끝 색이 차처럼 보여서 끝을 못 찾는다)
STOP_AT_CARS = os.environ.get('A3_STOP_AT_CARS', '0') == '1'
# 지나온 도로 기억하기 (끔: 미끄러질 때 내 위치 계산이 틀려진다)
USE_MEMORY = os.environ.get('A3_MEMORY', '0') == '1'
# 바로 앞에 차가 있으면 그 차를 지나서 도로 끝을 찾는다
THRU_LEAD = os.environ.get('A3_THRU_LEAD', '1') == '1'
# 차선 모델 값을 칼만 필터로 부드럽게 한다
LANE_KF = os.environ.get('A3_LANE_KF', '1') == '1'
WIDTH_LOCK = os.environ.get('A3_WIDTH_LOCK', '1') == '1'   # 도로 폭은 맵 안에서 같다 -> 충분히 잰 뒤에는 거의 고정
# 급커브에서는 원 모양 차선 모델을 쓴다
CIRCLE = os.environ.get('A3_CIRCLE', '1') == '1'
# 도로를 잠깐 놓쳤을 때 쓰는 다른 방법 (끔)
DR_FIX = os.environ.get('A3_DR_FIX', '0') == '1'
# 먼 곳의 도로 끝은 색이 섞여서 얇은 '기타' 띠로 보인다 -> 그 띠를 도로 끝으로 본다
EDGE_MIX = os.environ.get('A3_EDGE_MIX', '1') == '1'
EDGE_MIX_LEN = 1.0     # 이것보다 얇은 띠만 (m)
EDGE_MIX_X = 12.0      # 이것보다 먼 곳에서만 (m)
# 출발선(결승선)의 검은 칸도 '기타' 띠로 보인다 -> 얇은 띠 뒤에 도로가 있으면 지나간다
LINE_PASS = os.environ.get('A3_LINE_PASS', '1') == '1'
LINE_PASS_LEN = 3.0
KF_Q = np.diag([0.03, 0.01, 0.004]) ** 2          # 예측 오차 (한 프레임)
KF_R_BOTH = np.diag([0.35, 0.06, 0.02]) ** 2      # 측정 오차 (양쪽 끝이 다 보일 때)
KF_R_ONE = np.diag([0.6, 0.08, 0.03]) ** 2        # 측정 오차 (한쪽만 보일 때)
KF_GATE = 13.8                                    # 마할라노비스 거리^2 가 이것보다 크면 튀는 값
# 칼만 필터는 시간 대신 달린 거리로 센다 (서 있으면 차선도 그대로)
KF_DIST = os.environ.get('A3_KF_DIST', '1') == '1'
KF_D_FRAME = 0.16          # 한 프레임에 달리는 거리 (8 m/s 일 때)
KF_RESET_DIST = 3.0        # 다른 값이 이만큼 달리는 동안 계속 나오면 새 값으로 다시 시작 (m)
KF_HOLD_DIST = 5.0         # 측정이 없어도 이만큼은 예측으로 버틴다 (m)
RAY_D = 0.25 * np.arange(1, 37)            # 옆으로 쏘는 광선 (0.25m ~ 9m)
RAY_LIST = [float(v) for v in RAY_D]
FAN = (0, 10, -10, 20, -20, 30, -30, 40, -40, 50, -50, 60, -60, 70, -70, 80, -80, 90, -90)


# ---------------- 도로 좌표 바꾸기 ----------------
def to_frenet(r, X, Y):
    """카메라 좌표 (X, Y) -> 도로 좌표 (s, q)"""
    k = int(np.argmin((r['X'] - X) ** 2 + (r['Y'] - Y) ** 2))
    dx, dy = X - r['X'][k], Y - r['Y'][k]
    return float(r['S'][k] + dx * r['tx'][k] + dy * r['ty'][k]), float(dx * r['nx'][k] + dy * r['ny'][k])


def from_frenet(r, s, q):
    """도로 좌표 (s, q) -> 카메라 좌표 (X, Y)"""
    X = np.interp(s, r['S'], r['X'])
    Y = np.interp(s, r['S'], r['Y'])
    nx = np.interp(s, r['S'], r['nx'])
    ny = np.interp(s, r['S'], r['ny'])
    return X + q * nx, Y + q * ny


def make_road(P, data_end):
    """중앙선 점들 -> 도로 정보 dict"""
    T = np.gradient(P, axis=0)
    T = T / (np.hypot(T[:, 0], T[:, 1])[:, None] + 1e-9)
    S = np.r_[0.0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]
    ang = np.unwrap(np.arctan2(T[:, 1], T[:, 0]))
    kappa = np.gradient(ang) / np.maximum(np.gradient(S), 1e-3)     # 곡률 (1/m)
    if len(kappa) >= 5:
        kappa = np.convolve(np.pad(kappa, 2, mode='edge'), np.ones(5) / 5, mode='valid')   # 평균 내서 부드럽게
    return dict(X=P[:, 0], Y=P[:, 1], tx=T[:, 0], ty=T[:, 1], nx=-T[:, 1], ny=T[:, 0], S=S,
                kappa=kappa, length=float(S[-1]), data_end=data_end)


MEM_TIME = 6.0      # 이것보다 오래전에 본 칸은 잊는다 (초)
MEM_WRITE_X = 25.0  # 이것보다 가까운 칸만 기억한다 (m)
MEM_CELL = 0.25     # 기억 지도 칸 크기 (m)
MEM_N = 640         # 기억 지도 칸 수


class BevMemory:
    """지나온 곳을 기억하는 지도 (지금은 꺼 둠: USE_MEMORY)
    - 속도와 조향으로 내 위치를 계속 계산한다
    - 본 칸을 땅에 고정된 큰 지도에 적어 둔다
    - 지금 안 보이는 칸은 그 지도에서 꺼내 쓴다"""

    def __init__(self):
        self.grid = np.full((MEM_N, MEM_N), 3, np.uint8)
        self.stamp = np.full((MEM_N, MEM_N), -1e9, np.float32)
        self.ox = self.oy = -MEM_N * MEM_CELL / 2      # 지도 첫 칸의 땅 좌표
        self.x = self.y = 0.0                           # 카메라 땅 좌표
        self.a = 0.0                                    # 차 방향 (왼쪽으로 돌면 +)
        self.t = 0.0

    def move(self, v, steering_deg, dt):
        """자전거 모델로 한 프레임 움직이기 (오른쪽 조향 = 오른쪽으로 돈다)"""
        dpsi = v * math.tan(steering_deg / 30.0 * MAX_WHEEL) / WHEELBASE * dt
        rx = self.x - REAR_AXLE_BACK * math.cos(self.a)        # 뒷바퀴 축
        ry = self.y - REAR_AXLE_BACK * math.sin(self.a)
        am = self.a - dpsi / 2
        rx += v * dt * math.cos(am)
        ry += v * dt * math.sin(am)
        self.a -= dpsi
        self.x = rx + REAR_AXLE_BACK * math.cos(self.a)
        self.y = ry + REAR_AXLE_BACK * math.sin(self.a)
        self.t += dt
        self._recenter()

    def _recenter(self):
        """차가 지도 끝에 가까워지면 지도를 옮긴다"""
        for axis, pos in ((0, self.x), (1, self.y)):
            origin = self.ox if axis == 0 else self.oy
            k = int(round((pos - (origin + MEM_N * MEM_CELL / 2)) / MEM_CELL))
            if abs(k) * MEM_CELL < 45.0:
                continue
            self.grid = np.roll(self.grid, -k, axis=axis)
            self.stamp = np.roll(self.stamp, -k, axis=axis)
            sl = [slice(None), slice(None)]
            sl[axis] = slice(MEM_N - k, None) if k > 0 else slice(None, -k)
            self.grid[tuple(sl)] = 3
            self.stamp[tuple(sl)] = -1e9
            if axis == 0:
                self.ox += k * MEM_CELL
            else:
                self.oy += k * MEM_CELL

    def _cells(self, X, Y):
        """차 기준 (X, Y) -> 기억 지도 칸 번호, 지도 안인지"""
        ca, sa = math.cos(self.a), math.sin(self.a)
        gi = np.floor((self.x + X * ca + Y * sa - self.ox) / MEM_CELL).astype(np.int32)
        gj = np.floor((self.y + X * sa - Y * ca - self.oy) / MEM_CELL).astype(np.int32)
        ok = (gi >= 0) & (gi < MEM_N) & (gj >= 0) & (gj < MEM_N)
        return gi, gj, ok

    def fuse(self, bev):
        """지금 본 지도 + 기억 -> 합친 지도. 본 칸은 기억에 적는다"""
        out = bev.copy()
        unseen = bev == 3
        gi, gj, ok = self._cells(BEV_X[unseen], BEV_Y[unseen])
        vals = np.full(len(gi), 3, np.uint8)
        fresh = np.zeros(len(gi), bool)
        fresh[ok] = (self.t - self.stamp[gi[ok], gj[ok]]) < MEM_TIME
        vals[fresh] = self.grid[gi[fresh], gj[fresh]]
        out[unseen] = vals
        # 가까운 칸만 적는다. 한 칸을 4점으로 적어서 빈 칸이 안 생기게
        seen = ~unseen & (BEV_X < MEM_WRITE_X)
        X, Y, v = BEV_X[seen], BEV_Y[seen], bev[seen]
        for dx, dy in ((-0.0625, -0.0625), (-0.0625, 0.0625), (0.0625, -0.0625), (0.0625, 0.0625)):
            gi, gj, ok = self._cells(X + dx, Y + dy)
            self.grid[gi[ok], gj[ok]] = v[ok]
            self.stamp[gi[ok], gj[ok]] = self.t
        return out


class RoadTracker:
    def __init__(self):
        self.width_est = 8.6      # 도로 폭 (맵마다 달라서 계속 잰다)
        self.width_n = 0
        self.road = None
        self.reject = 0
        self.reject_dist = 0.0    # 새 도로를 계속 버리는 동안 달린 거리 (m)
        self.lost = 0
        self.bev = None
        self.bevl = None
        self.pts = []
        self.memory = BevMemory()
        self.circle = None        # 급커브 원 (중심 x, 중심 y, 반지름)
        self.kf_x = None          # 칼만 필터 상태 [d, psi, kappa]
        self.kf_P = None
        self.kf_age = 99.0        # 마지막 측정 뒤 지난 시간 (초)
        self.kf_rej = 0           # 연속으로 버린 측정 수
        self.kf_zlast = None      # 지난번에 버린 측정
        self.kf_dist = 0.0        # 마지막 측정 뒤 달린 거리 (m)
        self.kf_rej_dist = 0.0    # 측정을 계속 버리는 동안 달린 거리 (m)

    # ---------------- 위에서 본 지도 ----------------
    def make_bev(self, lab):
        """라벨 -> 위에서 본 지도. 1 도로, 2 풀, 3 모름(화면 밖), 4 기타(차 등)"""
        flat = np.array([4, 1, 2, 1], np.uint8)[lab].ravel()
        bev = np.full(BEV_IDX.shape, 3, np.uint8)
        ok = BEV_IDX >= 0
        bev[ok] = flat[BEV_IDX[ok]]
        return bev

    def cast(self, px, py, nx, ny, through_cars=False, edge_mix=0.0):
        """(px, py) 에서 (nx, ny) 방향으로 가면서 도로가 끝나는 거리를 찾는다.
        반환 (거리, 끝난 이유: 2 풀 / 3 모름 / 4 차 / 0 끝까지 도로)
        through_cars: 차를 도로로 보고 지나간다
        edge_mix: 얇은 '기타' 띠 뒤가 풀이면 그 띠가 도로 끝, 뒤가 도로면 지나간다 (m, 0 이면 안 씀)"""
        bl = self.bevl
        inside = THRU_LEAD           # 차 안에서 시작하면 그 차를 지날 때까지 계속 간다
        run = None                   # '기타' 띠가 시작된 거리
        for d in RAY_LIST:
            fx = (px + nx * d - BX0) * 4.0 + 0.5
            fy = (py + ny * d - BY0) * 4.0 + 0.5
            if fx < 0 or fy < 0:
                return (d, 3) if run is None else (run, 4)
            ix = int(fx)
            iy = int(fy)
            if ix >= BNX or iy >= BNY:
                return (d, 3) if run is None else (run, 4)
            v = bl[ix][iy]
            if v == 4 and inside:
                continue
            inside = False
            if edge_mix:
                if v == 4:
                    if run is None:
                        run = d
                    if d - run < edge_mix:
                        continue
                    return run, 4                 # 넓은 '기타' = 차
                if run is not None:
                    if v == 2:
                        return 0.5 * (run + d), 2  # 띠 다음이 풀 = 도로 끝
                    if v == 1:
                        run = None                 # 띠 다음이 도로 -> 계속
                        continue
                    return run, v
            if v != 1 and (v != 4 or through_cars or not STOP_AT_CARS):
                return d, v
        return (9.0, 0) if run is None else (run, 4)

    def cast_many(self, P, D):
        """cast 를 여러 점에서 한 번에"""
        xs = P[:, 0:1] + D[:, 0:1] * RAY_D[None, :]
        ys = P[:, 1:2] + D[:, 1:2] * RAY_D[None, :]
        ix = np.floor((xs - BX0) / BDX + 0.5).astype(int)
        iy = np.floor((ys - BY0) / BDY + 0.5).astype(int)
        ok = (ix >= 0) & (ix < BNX) & (iy >= 0) & (iy < BNY)
        vals = np.full(xs.shape, 3, np.uint8)
        vals[ok] = self.bev[ix[ok], iy[ok]]
        bad = (vals != 1) & ((vals != 4) | STOP_AT_CARS)    # 도로가 아닌 칸에서 멈춘다
        anybad = bad.any(1)
        k = bad.argmax(1)
        dist = np.where(anybad, RAY_D[k], 9.0)
        stat = np.where(anybad, vals[np.arange(len(P)), k], 0)
        return dist, stat

    def wall_offsets(self, P, T):
        """점마다 양옆 풀까지 재서, 가운데로 가려면 옆으로 얼마나 옮길지"""
        Wn = self.width_est
        N_ = np.stack([-T[:, 1], T[:, 0]], 1)
        dr, sr = self.cast_many(P, N_)
        dl, sl = self.cast_many(P, -N_)
        both = (sr == 2) & (sl == 2)
        onlyr = (sr == 2) & ~both
        onlyl = (sl == 2) & ~both
        off = np.zeros(len(P))
        off[both] = (dr[both] - dl[both]) / 2
        off[onlyr] = dr[onlyr] - Wn / 2
        off[onlyl] = Wn / 2 - dl[onlyl]
        return off, both | onlyr | onlyl

    def _fan(self, px, py, th):
        """부채꼴로 쏴서 제일 열린 방향 (각도, 거리)"""
        best, bestd = None, -1.0
        for dd in FAN:
            a = th + math.radians(dd)
            dist, _ = self.cast(px, py, math.cos(a), math.sin(a), through_cars=True,
                                edge_mix=LINE_PASS_LEN if LINE_PASS else 0.0)
            if dist >= 7.0:
                return dd, dist
            if dist > bestd:
                best, bestd = dd, dist
        return best, bestd

    def fit_lane_model(self):
        """L6 차선 모델: 가까운 곳(3~12m)의 왼쪽/오른쪽 도로 끝 점으로
            y_L = d - B/2 + psi x + kappa x^2 / 2
            y_R = d + B/2 + psi x + kappa x^2 / 2
        를 최소제곱으로 푼다. d 가운데 위치, psi 각도, kappa 곡률, B 도로 폭.
        튀는 점은 빼고 다시 푼다. 반환 (d, psi, kappa, B, 쓴 제일 먼 x, 양쪽 다 봤나) 또는 None"""
        bev = self.bev
        prev = self.road
        rows, sides, xs, ys = [], [], [], []
        for ix in range(int((3.0 - BX0) / BDX), int((12.0 - BX0) / BDX), 2):
            x = BX0 + ix * BDX
            yc = 0.0
            if prev is not None:               # 지난 도로 가운데에서 양옆으로 찾는다
                yc = float(np.interp(x, prev['X'], prev['Y'])) if prev['X'][0] < x < prev['X'][-1] else 0.0
            c = int(np.clip(round((yc - BY0) / BDY), 1, BNY - 2))
            row = bev[ix]
            if row[c] not in (1, 4):
                continue
            # 차를 지나서 찾은 끝이 너무 멀면 버린다 (큰 차는 지도에서 넓게 퍼진다)
            far = self.width_est / 2 + 0.6
            left = row[c::-1]
            k0 = int(np.argmax(left != 4)) if THRU_LEAD and left[0] == 4 else 0
            k = k0 + int(np.argmax(left[k0:] != 1))
            if left[k] == 2 and k > 0 and not (WIDTH_LOCK and k0 > 0 and k * BDY > far):
                xs.append(x); ys.append(BY0 + (c - k + 0.5) * BDY); sides.append(-1.0)
            right = row[c:]
            k0 = int(np.argmax(right != 4)) if THRU_LEAD and right[0] == 4 else 0
            k = k0 + int(np.argmax(right[k0:] != 1))
            if right[k] == 2 and k > 0 and not (WIDTH_LOCK and k0 > 0 and k * BDY > far):
                xs.append(x); ys.append(BY0 + (c + k - 0.5) * BDY); sides.append(1.0)
        if len(xs) < 8:
            return None
        xs, ys, sides = np.array(xs), np.array(ys), np.array(sides)
        if xs.max() - xs.min() < 4.0:
            return None
        both = (sides > 0).sum() >= 4 and (sides < 0).sum() >= 4
        w = np.ones(len(xs))
        for _ in range(3):
            if both:       # 모르는 값 [d, psi, kappa, B]
                A = np.stack([np.ones_like(xs), xs, xs ** 2 / 2, sides / 2], 1)
                rhs = ys
            else:          # 한쪽만 보이면 B 는 지금 아는 도로 폭
                A = np.stack([np.ones_like(xs), xs, xs ** 2 / 2], 1)
                rhs = ys - sides * self.width_est / 2
            # 곡률이 너무 커지지 않게 살짝 잡아 준다
            reg = np.zeros((1, A.shape[1]))
            reg[0, 2] = 3.0
            sw = np.sqrt(w)
            sol = np.linalg.lstsq(np.vstack([A * sw[:, None], reg]), np.r_[rhs * sw, 0.0], rcond=None)[0]
            res = np.abs(A @ sol - rhs)
            w = np.where(res < 0.4, 1.0, 0.01)
        if (w > 0.5).sum() < 6:
            return None
        d, psi, kap = sol[0], sol[1], sol[2]
        B = sol[3] if both else self.width_est
        if both and not 6.5 < B < 10.8:
            return None
        return float(d), float(psi), float(kap), float(B), float(xs[w > 0.5].max()), both

    def find_road(self):
        """지도에서 도로 중앙선 찾기 (못 찾으면 None).
        가까운 곳은 차선 모델, 먼 곳은 1m 씩 걸어가며 찾는다"""
        bev = self.bev
        Wn = self.width_est
        cy0 = int(round((0.0 - BY0) / BDY))
        self.model = self.fit_lane_model() if USE_LANE_MODEL else None
        if LANE_KF:
            self.model = self.kf_correct(self.model)
        if CIRCLE:
            # 급커브거나 2차식이 안 맞으면 원 모델을 써 본다
            kf_sharp = LANE_KF and self.kf_x is not None and abs(self.kf_x[2]) > 1.0 / 30.0
            sharp = self.model is None or abs(self.model[2]) > 1.0 / 25.0 or self.circle is not None or kf_sharp
            circ = self.try_circle() if sharp else None
            self.circle = None if circ is None else circ[2]
            if circ is None and self.model is not None and abs(self.model[2]) > 1.0 / 30.0:
                # 원을 못 맞췄으면 차선 모델의 곡률로 원을 만든다
                d, psi, kap = self.model[0], self.model[1], self.model[2]
                n = math.sqrt(1 + psi * psi)
                Rk = n ** 3 / abs(kap)
                sg = math.copysign(1.0, kap)
                arc = self.arc_near(-psi / n * Rk * sg, d + 1 / n * Rk * sg, Rk)
                if arc is not None:
                    circ = (arc[0], arc[1], None)
            if circ is not None:
                near, th_end, _ = circ
                pts, last_seen, widths = self.walk(near[-1][0], near[-1][1], th_end, prefix=near)
                if len(pts) >= 2:
                    return self.finish_road(pts, last_seen, [], extend_back=False)
        if self.model is not None:
            d, psi, kap, B, xmax, both = self.model
            if both:
                self.width_n += 1
                self.width_est += (B - self.width_est) / self.width_rate()
            # 2차식은 멀리 가면 안 맞는다 -> 맞는 곳까지만 쓰고 나머지는 걸어서 찾는다
            x_end = 4.0
            for x in np.arange(4.0, min(xmax, 9.0) + 0.01, 1.0):
                if abs(psi + kap * x) > 0.55:
                    break
                y = d + psi * x + kap * x * x / 2
                ix, iy = int(round((x - BX0) / BDX)), int(round((y - BY0) / BDY))
                if not (0 <= ix < BNX and 0 <= iy < BNY) or bev[ix, iy] not in (1, 4):
                    break
                x_end = x
            if x_end >= 5.0:
                near = [(x, d + psi * x + kap * x * x / 2) for x in np.arange(-4.0, x_end + 0.01, 1.0)]
                th = math.atan(psi + kap * x_end)
                pts, last_seen, widths = self.walk(near[-1][0], near[-1][1], th, prefix=near)
                if len(pts) >= 2:
                    return self.finish_road(pts, last_seen, [], extend_back=False)
        # 시작점: 앞 5~14m 중 양쪽 풀이 다 보이는 제일 가까운 곳
        x0, y0, th = None, 0.0, 0.0
        mids = {}
        for xs in range(5, 15):
            if bev[int(round((xs - BX0) / BDX)), cy0] not in (1, 4):
                continue          # 바로 앞이 풀이면 건너뛴다
            dr, sr = self.cast(float(xs), 0.0, 0.0, 1.0)
            dl, sl = self.cast(float(xs), 0.0, 0.0, -1.0)
            if sr == 2 and sl == 2 and 5.5 < dr + dl < 14.0:
                mids[xs] = (dr - dl) / 2
        if mids:
            x0 = min(mids)
            y0 = mids[x0]
            if x0 + 2 in mids:
                th = math.atan2(mids[x0 + 2] - y0, 2.0)
            elif x0 + 1 in mids:
                th = math.atan2(mids[x0 + 1] - y0, 1.0)
        else:
            for xs in range(5, 15):     # 한쪽 끝만 보이면 도로 폭으로 가운데를 정한다
                if bev[int(round((xs - BX0) / BDX)), cy0] not in (1, 4):
                    continue
                dr, sr = self.cast(float(xs), 0.0, 0.0, 1.0)
                dl, sl = self.cast(float(xs), 0.0, 0.0, -1.0)
                if sr == 2:
                    x0, y0 = float(xs), dr - Wn / 2
                    break
                if sl == 2:
                    x0, y0 = float(xs), Wn / 2 - dl
                    break
        if x0 is None:
            start = self.side_start()          # 바로 앞이 풀이면 옆에서 도로를 찾는다
            if start is None:
                return None
            x0, y0, th = start
        else:
            th = max(-0.6, min(0.6, th))
        pts, last_seen, widths = self.walk(float(x0), y0, th)
        if len(pts) < 2:
            return None
        return self.finish_road(pts, last_seen, widths, extend_back=True)

    def side_start(self):
        """바로 앞이 풀일 때 시작점 찾기.
        앞 3~12m 가로줄에서 도로 구간을 찾고, 내 앞에 제일 가까운 곳에서 시작한다.
        반환 (x, y, 방향) 또는 None"""
        bev = self.bev
        Wn = self.width_est
        for xs in np.arange(3.0, 12.01, 1.0):
            row = bev[int(round((xs - BX0) / BDX))]
            on = ((row == 1) | (row == 4)).astype(np.int8)
            edge = np.diff(np.r_[0, on, 0])
            best = None
            for a, b in zip(np.flatnonzero(edge == 1), np.flatnonzero(edge == -1)):   # 도로 칸 [a, b)
                if b - a < 8:
                    continue                                 # 2m 보다 좁으면 도로가 아니다
                grass_l = a > 0 and row[a - 1] == 2
                grass_r = b < BNY and row[b] == 2
                ya, yb = BY0 + a * BDY, BY0 + (b - 1) * BDY
                if grass_l and grass_r and yb - ya < Wn + 2.0:
                    yc = (ya + yb) / 2                      # 양쪽 다 풀 -> 가운데
                elif grass_l and (not grass_r or abs(ya) < abs(yb)):
                    yc = ya + Wn / 2                        # 왼쪽 끝 + 도로 폭 반
                elif grass_r:
                    yc = yb - Wn / 2
                else:
                    continue
                if best is None or abs(yc) < abs(best):
                    best = yc
            if best is not None:
                th0 = math.atan2(best, xs)
                turn, dist = self._fan(xs, best, th0)
                if turn is None or dist < 2.0:
                    continue
                return xs, best, th0 + math.radians(turn)
        return None

    def walk(self, x0, y0, th, prefix=None):
        """(x0, y0) 에서 th 방향으로 1m 씩 걸어가며, 그 자리의 가운데 (y_L + y_R) / 2 로 맞춘다.
        prefix: 앞에 붙일 점들 (가까운 곳 차선 모델 결과)"""
        bev = self.bev
        Wn = self.width_est
        pts = list(prefix[:-1]) if prefix else []
        px, py = float(x0), float(y0)
        blind = 0
        widths = []
        last_seen = max(len(pts) - 1, 0)
        fails = 0
        for _ in range(64):
            nx, ny = -math.sin(th), math.cos(th)
            em = EDGE_MIX_LEN if (EDGE_MIX and px > EDGE_MIX_X) else 0.0   # 먼 곳에서만
            dr, sr = self.cast(px, py, nx, ny, edge_mix=em)
            dl, sl = self.cast(px, py, -nx, -ny, edge_mix=em)
            off = 0.0
            seen = True
            if sr == 2 and sl == 2:
                off = (dr - dl) / 2
                if px < 14:
                    widths.append(dr + dl)
            elif sr == 2:
                off = dr - Wn / 2
            elif sl == 2:
                off = Wn / 2 - dl
            else:
                seen = False
            off = max(-1.2, min(1.2, off))
            px += nx * off * 0.8
            py += ny * off * 0.8
            ix = int(round((px - BX0) / BDX))
            iy = int(round((py - BY0) / BDY))
            if not (0 <= ix < BNX and 0 <= iy < BNY) or bev[ix, iy] not in (1, 4):
                # 풀로 나갔다 -> 앞 점으로 돌아가서 열린 방향을 찾는다 (3번까지)
                fails += 1
                if not pts or fails > 3:
                    break
                px, py = pts[-1]
                best, bestd = self._fan(px, py, th)
                if best is None or bestd < 1.5:
                    break
                th += math.radians(best) * 0.8
                px += math.cos(th) * 0.7
                py += math.sin(th) * 0.7
                continue
            pts.append((px, py))
            if seen:
                last_seen = len(pts) - 1
                blind = 0
            else:
                blind += 1
                if px > 7 and blind > 6:
                    break
            # 방향 바꾸기
            df, _ = self.cast(px, py, math.cos(th), math.sin(th), through_cars=True,
                              edge_mix=LINE_PASS_LEN if LINE_PASS else 0.0)
            stepl = 1.0
            if df < 5.5:
                # 앞이 막힘 = 급커브 -> 부채꼴로 열린 방향 찾기
                best, bestd = self._fan(px, py, th)
                if best is None or (bestd < 1.5 and df < 1.5):
                    break
                th += math.radians(best) * 0.7
                if df < 2.0:
                    stepl = 0.5
            elif len(pts) >= 3:
                th_new = math.atan2(pts[-1][1] - pts[-3][1], pts[-1][0] - pts[-3][0])
                d = (th_new - th + math.pi) % (2 * math.pi) - math.pi
                th += max(-0.3, min(0.3, d)) * 0.7
            elif len(pts) == 2:
                th_new = math.atan2(pts[-1][1] - pts[-2][1], pts[-1][0] - pts[-2][0])
                d = (th_new - th + math.pi) % (2 * math.pi) - math.pi
                th += max(-0.3, min(0.3, d)) * 0.5
            px += math.cos(th) * stepl
            py += math.sin(th) * stepl
        self.pts = pts
        return pts, last_seen, widths

    def finish_road(self, pts, last_seen, widths, extend_back):
        """모은 점들 다듬기: 1m 간격, 도로 폭 업데이트, 부드럽게, 필요하면 내 차 쪽으로 늘리기"""
        P = np.array(pts)
        seen_pt = P[min(last_seen, len(P) - 1)].copy()
        # 점 간격을 1m 로
        cum = np.r_[0.0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]
        grid = np.arange(0.0, cum[-1] + 0.01, 1.0)
        if len(grid) >= 2:
            P = np.stack([np.interp(grid, cum, P[:, 0]), np.interp(grid, cum, P[:, 1])], 1)
        # 도로 폭 업데이트 (양쪽 다 보인 곳만)
        if len(widths) >= 3:
            wm = float(np.median(widths)) - 0.15
            if 6.5 < wm < 10.8:
                self.width_n += 1
                self.width_est += (wm - self.width_est) / self.width_rate()
        # 부드럽게 하고 다시 가운데로 (2번)
        for _ in range(2):
            Q = P.copy()
            Q[1:-1] = 0.25 * P[:-2] + 0.5 * P[1:-1] + 0.25 * P[2:]
            T = np.gradient(Q, axis=0)
            T = T / (np.hypot(T[:, 0], T[:, 1])[:, None] + 1e-9)
            off, seen = self.wall_offsets(Q, T)
            nrm = np.stack([-T[:, 1], T[:, 0]], 1)
            P = Q + nrm * (np.clip(off, -1.0, 1.0) * 0.6 * seen)[:, None]
        if not extend_back:
            return self._road_with_seen(P, seen_pt)
        # 내 차 쪽으로 늘리기: 처음 10m 의 곡률로 이어 붙인다
        m = min(10, len(P) - 1)
        sg = np.diff(P[:m + 1], axis=0)
        ang = np.unwrap(np.arctan2(sg[:, 1], sg[:, 0]))
        if len(ang) >= 3:
            smid = np.cumsum(np.hypot(sg[:, 0], sg[:, 1])) - 0.5 * np.hypot(sg[:, 0], sg[:, 1])
            kap, th0 = np.polyfit(smid, ang, 1)
        else:
            kap, th0 = 0.0, ang[0]
        kap = float(np.clip(kap, -0.2, 0.2))
        nb = int(P[0][0]) + 4
        ss = -np.arange(nb, 0, -1.0)
        if abs(kap) < 1e-3:
            bx = P[0][0] + ss * math.cos(th0)
            by = P[0][1] + ss * math.sin(th0)
        else:
            bx = P[0][0] + (np.sin(th0 + kap * ss) - math.sin(th0)) / kap
            by = P[0][1] - (np.cos(th0 + kap * ss) - math.cos(th0)) / kap
        P = np.vstack([np.stack([bx, by], 1), P])
        return self._road_with_seen(P, seen_pt)

    @staticmethod
    def _road_with_seen(P, seen_pt):
        """data_end = 도로 끝이 마지막으로 보인 곳까지 거리 (도로 따라)"""
        S = np.r_[0.0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]
        k0 = int(np.argmin(P[:, 0] ** 2 + P[:, 1] ** 2))
        ks = int(np.argmin(((P - seen_pt) ** 2).sum(1)))
        return make_road(P, float(max(S[ks] - S[k0], 0.0)))

    def smooth_road(self, new, v, steering_deg, dt):
        """지난 도로를 내 움직임만큼 옮긴 것(예측)과 새 도로를 섞는다. 너무 다르면 예측을 믿는다"""
        prev = self.road
        if prev is None:
            return new
        wheel = steering_deg / 30.0 * MAX_WHEEL
        dpsi = v * math.tan(wheel) / WHEELBASE * dt
        dx = v * dt
        c, s = math.cos(dpsi), math.sin(dpsi)
        X0, Y0 = prev['X'] - dx, prev['Y']
        pred = np.stack([c * X0 + s * Y0, -s * X0 + c * Y0], 1)
        keep = pred[:, 0] > -6
        if keep.sum() >= 2:
            pred = pred[keep]
        if new is None:
            # 못 찾았다 -> 옮긴 지난 도로를 쓴다. 앞에 남은 게 거의 없으면 포기
            self.reject += 1
            self.reject_dist += dx
            if DR_FIX:
                # 내 앞쪽이고 4m 넘게 떨어진 점으로 센다
                ahead = (pred[:, 0] > 1.0) & (np.hypot(pred[:, 0], pred[:, 1]) > 4.0)
                if self.reject > 200 or ahead.sum() < 2:
                    return None
            elif self.reject > 200 or (pred[:, 0] > 5.0).sum() < 2:
                return None
            return make_road(pred, max(prev['data_end'] - dx, 0.0))
        P = np.stack([new['X'], new['Y']], 1)
        near = (P[:, 0] > 3) & (P[:, 0] < 16)
        if near.sum() >= 3 and len(pred) >= 2:
            d2 = ((P[near][:, None, :] - pred[None, :, :]) ** 2).sum(2)
            # 예측과 많이 다르면 6프레임까지는 예측을 믿는다
            # KF_DIST: 2m 도 안 움직였으면 계속 예측을 믿는다 (서 있으면 도로는 그대로)
            still = KF_DIST and self.reject_dist < 2.0
            if np.median(np.sqrt(d2.min(1))) > 1.3 and (self.reject < 6 or still) and self.reject < 200:
                self.reject += 1
                self.reject_dist += dx
                return make_road(pred, max(prev['data_end'] - dx, 0.0))
        self.reject = 0
        self.reject_dist = 0.0
        if len(pred) >= 2:
            d2 = ((P[:, None, :] - pred[None, :, :]) ** 2).sum(2)
            k = d2.argmin(1)
            ok = np.sqrt(d2[np.arange(len(P)), k]) < 1.5
            P[ok] = 0.7 * P[ok] + 0.3 * pred[k[ok]]
        return make_road(P, new['data_end'])

    # ---------------- 급커브: 원 차선 모델 ----------------
    def circle_edges(self):
        """가로줄(2.5~14m)마다 가운데에서 양옆으로 풀까지 찾아서 도로 끝 점을 모은다.
        반환 (x, y, 왼쪽 -1 / 오른쪽 +1)"""
        bev = self.bev
        prev = self.road
        xs, ys, sides = [], [], []
        far = self.width_est / 2 + 0.6
        for ix in range(int((2.5 - BX0) / BDX), int((14.0 - BX0) / BDX), 2):
            x = BX0 + ix * BDX
            yc = None
            if self.circle is not None:
                cx, cy, R = self.circle
                if abs(x - cx) < R:
                    yc = cy - math.copysign(math.sqrt(R * R - (x - cx) ** 2), cy)    # 원의 가까운 쪽
            elif prev is not None:
                cross = np.flatnonzero(np.diff(np.sign(prev['X'] - x)) != 0)          # 중앙선이 이 줄을 지나는 곳
                if len(cross):
                    k = int(cross[0])
                    x0, x1 = prev['X'][k], prev['X'][k + 1]
                    f = (x - x0) / (x1 - x0) if x1 != x0 else 0.0
                    yc = float(prev['Y'][k] + f * (prev['Y'][k + 1] - prev['Y'][k]))
            if yc is None:
                continue
            c = int(round((yc - BY0) / BDY))
            if not 1 <= c < BNY - 1:
                continue
            row = bev[ix]
            if row[c] not in (1, 4):
                continue
            for side, line in ((-1.0, row[c::-1]), (1.0, row[c:])):
                k0 = int(np.argmax(line != 4)) if THRU_LEAD and line[0] == 4 else 0
                k = k0 + int(np.argmax(line[k0:] != 1))
                if line[k] == 2 and k > 0 and not (k0 > 0 and k * BDY > far):
                    xs.append(x)
                    ys.append(BY0 + (c + side * (k - 0.5)) * BDY)
                    sides.append(side)
        return np.array(xs), np.array(ys), np.array(sides)

    def try_circle(self):
        """원 차선 모델: 도로 양쪽 끝은 중심이 같은 두 원이다 (반지름 R -+ B/2).
        중심 (cx, cy) 와 반지름 R 을 최소제곱으로 여러 번 고쳐 가며 푼다. 튀는 점은 무게를 줄인다.
        반환 (가까운 중앙선 점들, 끝 방향, (cx, cy, R)) 또는 None"""
        xs, ys, sides = self.circle_edges()
        if len(xs) < 8 or xs.max() - xs.min() < 3.0:
            return None
        B = self.width_est
        # 처음 값: 지난 원 -> 차선 모델의 곡률 원 -> 한쪽 끝 점에 바로 맞춘 원
        if self.circle is not None:
            cx, cy, R = self.circle
        elif self.model is not None and abs(self.model[2]) > 1e-3:
            d, psi, kap = self.model[0], self.model[1], self.model[2]
            n = math.sqrt(1 + psi * psi)
            Rk = n ** 3 / abs(kap)
            sg = math.copysign(1.0, kap)
            cx, cy, R = -psi / n * Rk * sg, d + 1 / n * Rk * sg, Rk
        else:
            sd = 1.0 if (sides > 0).sum() >= (sides < 0).sum() else -1.0
            m = sides == sd
            if m.sum() < 5:
                return None
            A = np.stack([xs[m], ys[m], np.ones(m.sum())], 1)
            sol = np.linalg.lstsq(A, -(xs[m] ** 2 + ys[m] ** 2), rcond=None)[0]
            cx, cy = -sol[0] / 2, -sol[1] / 2
            r_side = math.sqrt(max(cx * cx + cy * cy - sol[2], 1e-6))
            sg = math.copysign(1.0, cy)
            R = r_side + sg * sd * B / 2       # 안쪽 끝이면 +B/2, 바깥쪽이면 -B/2
        sg = math.copysign(1.0, cy)            # 커브 방향 (오른쪽 +1)
        w = np.ones(len(xs))
        for _ in range(8):
            dx, dy = xs - cx, ys - cy
            rho = np.sqrt(dx * dx + dy * dy) + 1e-9
            r = rho - (R - sg * sides * B / 2)
            J = np.stack([-dx / rho, -dy / rho, -np.ones(len(xs))], 1)
            sw = np.sqrt(w)
            step = np.linalg.lstsq(J * sw[:, None], -r * sw, rcond=None)[0]
            cx, cy, R = cx + step[0], cy + step[1], R + step[2]
            w = np.where(np.abs(r) < 0.4, 1.0, 0.01)
            if math.copysign(1.0, cy) != sg:
                return None
        dx, dy = xs - cx, ys - cy
        r = np.sqrt(dx * dx + dy * dy) - (R - sg * sides * B / 2)
        inl = np.abs(r) < 0.4
        if inl.sum() < 8 or not 5.0 < R < 40.0 or float(np.sqrt(np.mean(r[inl] ** 2))) > 0.3:
            return None
        dist = math.hypot(cx, cy)
        if abs(dist - R) > B / 2 + 1.5:
            return None                        # 내 차가 도로에서 너무 멀다 = 잘못 맞춤
        if LANE_KF and R * R - cx * cx <= 4.0:
            return None
        if LANE_KF:
            h = math.sqrt(R * R - cx * cx)
            d = cy - sg * h
            psi = -sg * cx / h
            kap = sg * (1 + psi * psi) / h
            recent = self.kf_age < 1.0 or (KF_DIST and self.kf_dist < KF_HOLD_DIST)
            if self.kf_x is not None and recent and abs(d - self.kf_x[0]) > 1.0:
                # 필터 예측과 1m 넘게 다르면 잘못 맞춘 원 -> 안 쓴다
                return None
        arc = self.arc_near(cx, cy, R)
        if arc is None:
            return None
        near, th_end = arc
        if LANE_KF:
            # 칼만 필터 값도 원에 맞춰 둔다 (커브를 나갈 때 이어지게)
            self.kf_x, self.kf_P, self.kf_age, self.kf_rej = np.array([d, psi, kap]), KF_R_ONE.copy(), 0.0, 0
            self.kf_dist = self.kf_rej_dist = 0.0
        return near, th_end, (cx, cy, R)

    def arc_near(self, cx, cy, R):
        """원 위의 가까운 중앙선 점들 (내 뒤 4m ~ 앞 12m, 도로 위인 동안).
        반환 (점들, 끝 방향) 또는 None"""
        if not 4.0 < R < 80.0:
            return None
        ph0 = math.atan2(-cy, -cx)
        om = 1.0 if -math.sin(ph0) > 0 else -1.0     # 앞으로 가는 방향
        near = []
        for s in np.arange(-4.0, 12.01, 1.0):
            ph = ph0 + om * s / R
            px, py = cx + R * math.cos(ph), cy + R * math.sin(ph)
            if s > 2.0:
                ix, iy = int(round((px - BX0) / BDX)), int(round((py - BY0) / BDY))
                if not (0 <= ix < BNX and 0 <= iy < BNY) or self.bev[ix, iy] not in (1, 4):
                    break
            near.append((px, py))
        if len(near) < 8:
            return None
        ph_end = ph0 + om * (len(near) - 5) / R
        th_end = math.atan2(om * math.cos(ph_end), -om * math.sin(ph_end))
        return near, th_end

    def width_rate(self):
        """도로 폭 평균 내는 속도. 한 맵 안에서는 폭이 같아서 충분히 잰 뒤에는 거의 고정한다"""
        if WIDTH_LOCK and self.width_n > 300:
            return 3000.0
        return float(min(self.width_n, 60))

    # ---------------- 차선 추적: 칼만 필터 ----------------
    def kf_predict(self, v, steering_deg, dt):
        """예측: 차선 모델을 내 움직임만큼 옮긴다 (L5 자전거 모델).
        앞으로 D 가고 오른쪽으로 dth 돌면
            d' = d + psi D + kappa D^2/2 - dth * (뒷바퀴 축~카메라)
            psi' = psi + kappa D - dth
            kappa' = kappa"""
        if self.kf_x is None:
            return
        wheel = steering_deg / 30.0 * MAX_WHEEL
        D = v * dt
        dth = v * math.tan(wheel) / WHEELBASE * dt
        F = np.array([[1.0, D, D * D / 2], [0.0, 1.0, D], [0.0, 0.0, 1.0]])
        self.kf_x = F @ self.kf_x + np.array([-dth * REAR_AXLE_BACK, -dth, 0.0])
        if KF_DIST:
            # 불확실성은 달린 거리만큼 커진다
            self.kf_P = F @ self.kf_P @ F.T + KF_Q * (D / KF_D_FRAME + 0.1)
        else:
            self.kf_P = F @ self.kf_P @ F.T + KF_Q * (dt / 0.02)
        self.kf_age += dt
        self.kf_dist += D
        if self.kf_rej > 0:
            self.kf_rej_dist += D

    def kf_correct(self, model):
        """보정: 이번에 구한 (d, psi, kappa) 로 칼만 필터를 고친다.
        예측과 너무 다르면 (마할라노비스 거리) 튀는 값이라서 버린다.
        비슷한 값이 계속 나오면 진짜로 바뀐 것이라서 다시 시작한다."""
        hold = KF_DIST and self.kf_dist < KF_HOLD_DIST       # 거의 안 움직였으면 예측을 믿는다
        if model is None:
            if self.kf_x is not None and (self.kf_age < (1.0 if CIRCLE else 0.3) or hold):
                d, psi, kap = (float(v) for v in self.kf_x)
                return d, psi, kap, self.width_est, 9.0, False
            return None
        d, psi, kap, B, xmax, both = model
        z = np.array([d, psi, kap])
        R = KF_R_BOTH if both else KF_R_ONE
        if self.kf_x is None:
            self.kf_x, self.kf_P, self.kf_age, self.kf_rej = z.copy(), R.copy(), 0.0, 0
            self.kf_dist = self.kf_rej_dist = 0.0
            return model
        y = z - self.kf_x
        S = self.kf_P + R
        m2 = float(y @ np.linalg.solve(S, y))
        if m2 > KF_GATE:
            # 버린 값끼리 비슷한지 센다 (진짜로 바뀌었으면 비슷한 값이 계속 나온다)
            if self.kf_zlast is not None and abs(z[0] - self.kf_zlast[0]) < 0.4:
                self.kf_rej += 1
            else:
                self.kf_rej = 0
                self.kf_rej_dist = 0.0
            self.kf_zlast = z.copy()
            if self.kf_rej * 0.02 > 0.3 and (not KF_DIST or self.kf_rej_dist > KF_RESET_DIST):
                self.kf_x, self.kf_P, self.kf_age, self.kf_rej = z.copy(), R.copy(), 0.0, 0
                self.kf_dist = self.kf_rej_dist = 0.0
                return model
            if self.kf_age < 1.0 or hold:
                d, psi, kap = (float(v) for v in self.kf_x)
                return d, psi, kap, B, xmax, both
            return model
        self.kf_zlast = None
        K = self.kf_P @ np.linalg.inv(S)
        self.kf_x = self.kf_x + K @ y
        self.kf_P = (np.eye(3) - K) @ self.kf_P
        self.kf_age, self.kf_rej = 0.0, 0
        self.kf_dist = self.kf_rej_dist = 0.0
        d, psi, kap = (float(v) for v in self.kf_x)
        return d, psi, kap, B, xmax, both

    def update(self, lab, v, steering_deg, dt):
        if LANE_KF:
            self.kf_predict(v, steering_deg, dt)
        self.bev = self.make_bev(lab)
        if USE_MEMORY:
            self.memory.move(v, steering_deg, dt)
            self.bev = self.memory.fuse(self.bev)            # 지금 본 것 + 기억
        self.bevl = self.bev.tolist()
        road = self.smooth_road(self.find_road(), v, steering_deg, dt)
        # 못 찾으면 None
        self.road = road
        self.lost = 0 if road is not None else self.lost + 1
        return road

    # ---------------- 다른 차의 옆 위치 ----------------
    def lateral_of(self, X, Y):
        """다른 차가 도로 가운데에서 오른쪽으로 몇 m 에 있는지 지도에서 바로 잰다. 못 재면 None
        그 차 바로 앞 가로줄에서 도로 왼쪽 끝과 오른쪽 끝을 찾아, 그 사이 어디쯤인지로 계산한다"""
        bev, road = self.bev, self.road
        if bev is None or road is None or X < 8.0:
            return None                      # 가까운 차는 중앙선으로 충분하다
        hw = self.width_est / 2
        k = int(np.argmin((road['X'] - X) ** 2 + (road['Y'] - Y) ** 2))
        c = max(abs(float(road['tx'][k])), 0.3)     # cos(도로 방향과 내 방향 사이 각)
        span = 2 * hw / c                           # 이 가로줄 위의 도로 폭
        iy0 = int(round((Y - BY0) / BDY))
        if not 0 <= iy0 < BNY:
            return None
        qs = []
        for dx in (-1.0, -0.6, -0.3):               # 차 바로 앞 줄들
            ix = int(round((X + dx - BX0) / BDX))
            if not 0 <= ix < BNX:
                continue
            row = bev[ix]
            if row[iy0] in (2, 3):
                continue
            notroad = (row == 2) | (row == 3)
            left = np.flatnonzero(notroad[:iy0])
            right = np.flatnonzero(notroad[iy0:])
            if len(left) == 0 or len(right) == 0:
                continue
            il, ir = int(left[-1]), iy0 + int(right[0])
            yl = BY0 + (il + 0.5) * BDY             # 도로 왼쪽 끝
            yr = BY0 + (ir - 0.5) * BDY             # 도로 오른쪽 끝
            if row[il] == 2 and row[ir] == 2:       # 양쪽 다 풀이 보임
                w = yr - yl
                if abs(w - span) > 0.25 * span + 1.0:
                    continue                        # 폭이 이상하면 안 믿는다
                qs.append(((Y - yl) / w - 0.5) * 2 * hw)
            elif row[ir] == 2 and yr - Y < span:    # 오른쪽 끝만 보임
                qs.append(hw - (yr - Y) * c)
            elif row[il] == 2 and Y - yl < span:    # 왼쪽 끝만 보임
                qs.append(-hw + (Y - yl) * c)
        if not qs:
            return None
        return float(np.clip(np.median(qs), -hw, hw))

    # ---------------- 정지선 찾기 ----------------
    def find_stop_line(self, lab):
        """도로를 가로지르는 흰 띠(정지선)까지 거리 (m). 없으면 None
        출발선은 흰색이 반밖에 없어서 안 걸린다"""
        r = self.road
        if r is None:
            return None
        s_car, _ = to_frenet(r, 0.0, 0.0)
        hw = self.width_est / 2
        ss = s_car + np.arange(3.0, 20.0, 0.25)
        ss = ss[ss < r['S'][-1]]
        if len(ss) < 4:
            return None
        qs = np.linspace(-hw + 0.7, hw - 0.7, 17)
        X, Y = from_frenet(r, ss[:, None], qs[None, :])
        u, v = project_many(X, Y)
        ok = (u >= 0) & (u < W) & (v >= LAB_TOP) & (v < LAB_TOP + lab.shape[0])
        labv = np.full(u.shape, 9, np.uint8)
        labv[ok] = lab[v[ok] - LAB_TOP, u[ok]]
        frac = (labv == 3).mean(1)
        hit = np.flatnonzero(frac >= 0.6)
        if len(hit) == 0:
            return None
        return float(ss[hit[0]] - s_car)
