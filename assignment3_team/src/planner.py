"""다른 차 기억하기(tracking) + 갈 길 찾기 (Lecture 8 의 motion planning)
갈 길은 앞쪽 도로를 격자 그래프로 나누고 A* 로 제일 싼 길을 찾는다 (L8 p44-46, p68-69)
좌표는 도로 좌표 (s = 도로 따라 거리, q = 가운데에서 오른쪽 거리)
s 는 '지금까지 달린 거리(odo)' 기준이라 프레임이 바뀌어도 그대로 쓸 수 있다
"""
import heapq
import math
import os
import numpy as np
from .camera import FRONT_FROM_CAM, REAR_FROM_CAM, CAR_HALF_W
from .detector import CLASSES

V_CRUISE = float(os.environ.get('A3_V_CRUISE', '18.0'))  # 기본 속도 (m/s), 약 65 km/h
CAR_SPEED = 1.67      # 자동차 장애물 속도 (6 km/h)
BIKE_SPEED = 3.4      # 오토바이 처음 추정 속도
# 옆으로 비켜갈 때 여유 (m). 너무 크면 좁은 도로에서 추월을 못 한다
LAT_MARGIN = float(os.environ.get('A3_LAT_MARGIN', '0.6'))
EDGE_MARGIN = float(os.environ.get('A3_EDGE_MARGIN', '0.45'))   # 차 옆면과 도로 끝 사이 여유 (m)
LON_MARGIN = float(os.environ.get('A3_LON_MARGIN', '1.2'))   # 앞뒤 여유 (m)
# 커브에서 옆 가속도 한계 (m/s^2). v = sqrt(A_LAT / 곡률)
# 바퀴가 헛돌거나 잠기지 않으면 옆으로 미끄러지지 않았다 (driving.py 의 TC 가 그걸 막는다) -> 크게 잡는다
A_LAT = float(os.environ.get('A3_A_LAT', '8.0'))
R_TURN = 8.2          # 핸들 끝까지 돌렸을 때 실제로 도는 반지름 (m)
# 이 차는 실제로 아주 세게 선다 (재 보니 약 70 m/s^2). 인식이 틀릴 때를 생각해서 훨씬 작게 잡는다
A_BRAKE = float(os.environ.get('A3_A_BRAKE', '15.0'))   # 브레이크 감속도 (앞차)
A_PLAN = float(os.environ.get('A3_A_PLAN', '10.0'))     # 커브나 안 보이는 곳 앞에서 미리 줄일 때 감속도
# 아래는 비교 실험용 스위치 (환경 변수). 맵 여러 개로 비교해서 좋은 쪽을 기본값으로 둔다
CURVE_CENTER = os.environ.get('A3_CURVE_CENTER', '0') == '1'    # 급커브에서 도로 가운데 쪽으로 (끔)
NO_PASS_CURVE = os.environ.get('A3_NO_PASS_CURVE', '0') == '1'  # 급커브에서 추월 금지 (끔)
NO_PASS_R = float(os.environ.get('A3_NO_PASS_R', '25'))          # 이 반지름보다 급한 커브에서 추월 금지 (m)
# 자동차는 차선을 안 바꾸고 차선 가운데로만 달린다
# -> 여러 번 본 것을 모아서(투표) 왼쪽/오른쪽 차선을 정한다
CAR_LANE = os.environ.get('A3_CAR_LANE', '1') == '1'
# 오토바이는 자기 자리에서 앞뒤로 조금 왔다 갔다 한다 -> 속도는 6km/h 로 두고 앞뒤로 1.5m 더 막는다
BIKE_SLOT = os.environ.get('A3_BIKE_SLOT', '1') == '1'
SLOT_PAD = 1.5
# 도로 한 단면에는 차가 1대만 있다 -> 앞뒤로 가까운 기억 둘은 같은 차로 보고 합친다
ONE_SECTION = os.environ.get('A3_ONE_SECTION', '1') == '1'
SECTION_GAP = 6.0     # 두 차 사이 빈 길이가 이것보다 작으면 같은 차 (m)
# 오토바이는 좌우로 흔들려서 폭에 여유를 더한다 (m)
BIKE_PAD = float(os.environ.get('A3_BIKE_PAD', '0.6'))
# 계획한 길의 처음 몇 m 는 옆으로 천천히만 움직일 수 있다 (0 = 안 씀, 45 = 전체)
KIN_ROWS = int(os.environ.get('A3_KIN', '45'))
# 다른 차 뒤 '다가가는 구역' 비용 (0 = 안 씀) 과 길이 (m)
SOFT_COST = float(os.environ.get('A3_SOFT', '30'))
SOFT_LEN = 8.0
# 차선 투표에서 먼 곳에서 잰 값은 훨씬 덜 믿는다
VOTE2 = os.environ.get('A3_VOTE2', '1') == '1'
# 차 자리 규칙: 30대가 같은 간격(약 32m)으로 놓이고, 자리마다 왼쪽/오른쪽 차선이 번갈아 나온다
#  -> 가까이서 확실히 본 차 하나만 알면, 몇 자리 떨어져 있는지로 먼 차의 차선을 미리 알 수 있다
#     짝수 자리면 같은 차선, 홀수 자리면 반대 차선
#  이 규칙을 투표에 더한다. 이 맵에서 규칙이 안 맞으면 안 쓴다
PARITY = os.environ.get('A3_PARITY', '1') == '1'
SLOT_SPACING = 959.0 / 30
PRIOR_VOTE = float(os.environ.get('A3_PRIOR_VOTE', '10000'))   # 규칙이 확인되면 거의 규칙대로 정한다
NEAR_X = 15.0         # 이것보다 가까이서 잰 옆 위치는 믿을 만하다 (m)
# 오토바이 옆 움직임 예측: 최근 1초 옆 위치로 옆 속도를 재고,
# 내가 그 줄에 도착할 때 오토바이가 있을 위치를 막는다 (오토바이는 가끔 옆 차선으로 넘어간다)
BIKE_PRED = os.environ.get('A3_BIKE_PRED', '1') == '1'
QD_MIN = 0.2          # 이것보다 느리게 옆으로 움직이면 안 움직이는 걸로 (m/s)
T_PRED = 2.0          # 최대 몇 초 뒤까지 예측할지
QD_GATE = os.environ.get('A3_QD_GATE', '0') == '1'   # 옆 위치가 흔들리면 옆 속도 0 (끔)
# 옆으로 겹치는 차가 카메라보다 앞에만 있으면 앞차로 본다
NEAR_LEAD = os.environ.get('A3_NEAR_LEAD', '1') == '1'
# 길 찾기 방법: 'astar' = A* (L8), 'dp' = 동적 계획법 (비교용)
PLANNER = os.environ.get('A3_PLANNER', 'astar')
# 차선 가운데로 가려는 비용 계수
CENTER_W = float(os.environ.get('A3_CENTER_W', '0.03'))
# 도로 끝 비용을 차선 가운데보다 바깥쪽에서만 주기 (끔)
EDGE_OUT = os.environ.get('A3_EDGE_OUT', '0') == '1'


class Tracker:
    """찾은 차를 도로 좌표로 바꿔서 기억한다. 안 보여도 속도로 위치를 예측한다"""

    def __init__(self):
        self.tracks = []
        self.odo = 0.0
        self.time = 0.0
        self.refs = []        # 가까이서 차선을 확실히 본 자동차들: (자리 위치, 차선)
        self.parity_ok = 0    # 자리 규칙이 맞은 횟수
        self.parity_bad = 0   # 안 맞은 횟수
        self.hw = 4.0         # 도로 반폭

    def predict(self, dt, v):
        self.odo += v * dt
        self.time += dt
        for t in self.tracks:
            t['s'] += t['vel'] * dt
            qd = t.get('qd', 0.0)
            if BIKE_PRED and qd:
                # 옆으로 움직이는 오토바이는 안 보여도 그 속도로 계속 옆으로 간다고 예측한다
                # 옆 차선 가운데를 넘어가지는 않는다
                end = math.copysign(self.hw / 2 + 0.3, qd)
                q = t['q_raw'] + qd * dt
                t['q_raw'] = min(q, max(t['q_raw'], end)) if qd > 0 else max(q, min(t['q_raw'], end))

    def update(self, dets, s_car, hw, frenet, lateral=None):
        """lateral: 차의 옆 위치를 지도에서 바로 재는 함수 (못 재면 중앙선 기준 q 를 쓴다)"""
        self.hw = hw
        used = set()
        for d in sorted(dets, key=lambda e: e['X']):
            s, q = frenet(d['X'], d['Yc'])
            if lateral is not None:
                q2 = lateral(d['X'], d['Yc'])
                if q2 is not None:
                    q = q2
            if abs(q) > hw + 0.6:
                continue                       # 도로 밖
            bike = (d['probs'][1] + d['probs'][2]) > (1.0 - d['probs'][0]) * 0.5
            # 차선 투표: 멀리서 잰 것은 덜 믿는다
            if VOTE2:
                vote = float(np.clip(q, -hw / 2, hw / 2)) / (1.0 + (d['X'] / 15.0) ** 4)
            else:
                vote = float(np.clip(q, -hw / 2, hw / 2)) / (1.0 + (d['X'] / 20.0) ** 2)
            if not bike and abs(q) > 0.5:
                q = math.copysign(hw / 2, q)    # 자동차는 차선 가운데로 달린다
            s_abs = self.odo + (s - s_car)
            best, bd = None, 1e9
            for t in self.tracks:
                if id(t) in used:
                    continue
                gap = s_abs - t['s']
                if ONE_SECTION:
                    # 한 단면에 차 1대 -> 앞뒤로 넉넉하게 같은 차로 본다
                    ok = abs(gap) < max(8.0, 0.25 * (t['s'] - self.odo))
                else:
                    ok = abs(q - t['q']) < 2.2 and -3.5 < gap < max(5.0, 0.35 * (t['s'] - self.odo))
                if ok:
                    if abs(gap) < bd:
                        best, bd = t, abs(gap)
            if best is None:
                best = dict(s=s_abs, q=q, q_raw=q, side=0.0, vel=BIKE_SPEED if bike else CAR_SPEED,
                            probs=np.zeros(len(CLASSES)), hits=0, seen=self.time, hist=[], bike=bike)
                self.tracks.append(best)
            else:
                best['s'] += 0.5 * (s_abs - best['s'])
                best['q'] = q if not bike else 0.6 * best['q'] + 0.4 * q
                best['q_raw'] = 0.6 * best['q_raw'] + 0.4 * q
            best['side'] += vote
            if d['X'] < NEAR_X and abs(q) > 0.5:
                best['near'] = best.get('near', 0.0) + math.copysign(1.0, q)   # 가까이서 본 차선
            best['probs'] += d['probs']
            best['hits'] += 1
            best['seen'] = self.time
            best['hist'].append((self.time, s_abs))
            best['hist'] = best['hist'][-40:]
            if bike and d['X'] < 25.0:
                # 옆 위치 기록 (옆 속도 재기용). 먼 곳에서 잰 값은 흔들려서 안 쓴다
                best['qh'] = (best.get('qh', []) + [(self.time, q)])[-60:]
            used.add(id(best))
        keep = []
        for t in self.tracks:
            k = int(np.argmax(t['probs'][1:])) + 1
            _, cw, cl, ch, bike = CLASSES[k]
            t['cls'] = k
            t['bike'] = bike
            t['L'] = cl
            t['w'] = cw + (BIKE_PAD if bike else 0.0)  # 오토바이는 좌우로 흔들려서 넓게 잡는다
            t['pad'] = SLOT_PAD if (bike and BIKE_SLOT) else 0.0
            if PARITY and not bike and not t.get('ref') and abs(t.get('near', 0.0)) >= 10:
                self.add_ref(t)                        # 가까이서 차선을 확실히 봤다 -> 기준 자동차로 기억
            if CAR_LANE:
                # 자동차: 투표로 정한 차선 가운데. 오토바이: 잰 위치를 부드럽게
                side = t['side']
                if PARITY and not bike:
                    side += self.slot_prior(t)      # 자리 규칙도 더한다
                t['q'] = t['q_raw'] if bike else math.copysign(hw / 2, side if side != 0 else t['q_raw'])
            if bike and BIKE_PRED:
                qd = self.lateral_speed(t)
                t['qd'] = t.get('qd', 0.0) if qd is None else qd     # 잴 수 없으면 지난 값
            else:
                t['qd'] = 0.0
            if bike and BIKE_SLOT:
                t['vel'] = CAR_SPEED
            elif bike:
                h = t['hist']
                if len(h) >= 6 and h[-1][0] - h[0][0] > 0.6:
                    tt = np.array([a for a, _ in h])
                    ss = np.array([b for _, b in h])
                    vel = float(np.polyfit(tt - tt[0], ss, 1)[0])
                    t['vel'] = float(np.clip(0.8 * t['vel'] + 0.2 * vel, 2.0, 5.5))
            else:
                t['vel'] = CAR_SPEED
            rel = t['s'] - self.odo
            if rel + t['L'] < -REAR_FROM_CAM - 2.0:
                continue                               # 완전히 지나감
            unseen = self.time - t['seen']
            if rel > 8.0 and unseen > 0.4:
                continue                               # 앞에 있어야 하는데 안 보이면 가짜
            if unseen > 4.0:
                continue
            if t['hits'] < 2 and unseen > 0.25:
                continue
            keep.append(t)
        # 같은 차가 여러 개로 기억된 것 합치기 (가까운 큰 차는 거리가 튀어서 새로 생긴다)
        keep.sort(key=lambda tr: -tr['hits'])
        merged = []
        for t in keep:
            same = None
            if ONE_SECTION:
                for m in merged:
                    if t['s'] < m['s'] + m['L'] + SECTION_GAP and m['s'] < t['s'] + t['L'] + SECTION_GAP:
                        same = m
                        break
            elif not t['bike']:
                for m in merged:
                    if not m['bike'] and abs(t['q'] - m['q']) < 1.0 \
                            and t['s'] < m['s'] + m['L'] and m['s'] < t['s'] + t['L']:
                        same = m
                        break
            if same is None:
                merged.append(t)
            else:
                if ONE_SECTION:
                    # 같은 차: 위치는 더 최근에 본 쪽, 투표와 본 횟수는 합친다
                    if t['seen'] > same['seen']:
                        same['s'], same['q'], same['q_raw'] = t['s'], t['q'], t['q_raw']
                        same['qd'], same['qh'] = t.get('qd', 0.0), t.get('qh', [])
                    same['side'] += t['side']
                    same['hits'] += t['hits']
                    same['probs'] = same['probs'] + t['probs']
                    same['near'] = same.get('near', 0.0) + t.get('near', 0.0)
                    same['ref'] = bool(same.get('ref') or t.get('ref'))
                same['seen'] = max(same['seen'], t['seen'])
        self.tracks = merged

    def lateral_speed(self, t):
        """오토바이 옆 속도 (m/s, 오른쪽 +): 최근 1초 동안 잰 옆 위치에 직선을 맞춘 기울기 (최소제곱).
        잰 게 너무 적으면 None"""
        qh = [(a, b) for a, b in t.get('qh', []) if self.time - a < 1.0]
        if len(qh) < 8 or qh[-1][0] - qh[0][0] < 0.5:
            return None
        tt = np.array([a for a, _ in qh]) - qh[-1][0]
        qq = np.array([b for _, b in qh])
        k, b = np.polyfit(tt, qq, 1)
        if not QD_GATE:
            return float(np.clip(k, -1.5, 1.5))
        if np.std(qq - (k * tt + b)) > 0.25:
            # 직선에서 많이 벗어나면 잰 값이 흔들리는 것 -> 옆 속도 0
            return 0.0
        return float(np.clip(k, -1.0, 1.0))      # 차선 바꾸는 오토바이는 보통 1m/s 아래

    def slot_pos(self, t):
        """차 가운데의 '자리 위치' (모든 자리가 같은 속도로 움직여서, 그만큼 빼면 안 변한다)"""
        return t['s'] + t['L'] / 2 - CAR_SPEED * self.time

    def slot_guess(self, pos):
        """기준 자동차 5대가 '규칙대로면 pos 의 차는 어느 차선' 이라고 투표한 합"""
        total = 0.0
        for ref_pos, ref_side in self.refs[-5:]:
            k = int(round((pos - ref_pos) / SLOT_SPACING))     # 자리 몇 개 떨어져 있나
            if k != 0:
                total += ref_side * (1.0 if k % 2 == 0 else -1.0)
        return total

    def pattern_ok(self):
        """자리 규칙이 이 맵에서 맞는지"""
        return self.parity_ok >= 2 and self.parity_bad * 3 <= self.parity_ok

    def add_ref(self, t):
        """가까이서 차선을 확실히 본 자동차를 기준으로 저장하고, 규칙이 맞는지 센다"""
        pos = self.slot_pos(t)
        side = 1.0 if t['near'] > 0 else -1.0
        g = self.slot_guess(pos)
        if g != 0:
            if g * side > 0:
                self.parity_ok += 1
            else:
                self.parity_bad += 1
        if self.pattern_ok() and abs(g) >= 2 and g * side < 0:
            # 규칙이 이미 확실한데 반대로 쟀다 = 잘못 잰 것 같다 -> 규칙 쪽으로 저장
            side = math.copysign(1.0, g)
        self.refs = (self.refs + [(pos, side)])[-8:]
        t['ref'] = True

    def slot_prior(self, t):
        """자리 규칙으로 예상한 차선 (투표에 더할 값). 규칙이 확인 안 됐으면 0"""
        if not self.pattern_ok():
            return 0.0
        g = self.slot_guess(self.slot_pos(t))
        if abs(g) < 2:
            return 0.0
        return PRIOR_VOTE * math.copysign(1.0, g)


def move_cost(dj):
    """옆으로 dj 칸 움직일 때 비용"""
    return 0.5 * dj * dj


def astar_grid(penalty, j0):
    """격자 그래프에서 A* 로 제일 싼 길 찾기 (L8 p44-46, p68-69)
    마디: (i, j) = 앞으로 i m, 옆으로 j 번째 칸. 출발 (0, j0), 도착은 맨 끝 줄의 아무 칸
    간선: (i, j) -> (i+1, j+dj). 비용 = 1 (간 거리 1m) + 옆으로 움직인 비용 + 도착한 칸 비용
    휴리스틱 h(i) = 남은 줄마다 (그 줄에서 제일 싼 칸 비용 + 1) 을 더한 값
      -> 실제로 남은 비용보다 크지 않아서, A* 가 찾은 길은 항상 제일 싼 길이다"""
    n_rows, nq = penalty.shape
    N = n_rows - 1
    pen = penalty.tolist()
    row_min = penalty.min(axis=1) + 1.0
    h = np.concatenate([np.cumsum(row_min[::-1])[::-1][1:], [0.0]]).tolist()
    INF = float('inf')
    g = [[INF] * nq for _ in range(n_rows)]          # 출발에서 이 칸까지 비용
    prev = [[-1] * nq for _ in range(n_rows)]        # 바로 앞 줄의 어느 칸에서 왔나 (predecessors)
    closed = [[False] * nq for _ in range(n_rows)]
    g[0][j0] = 0.0
    heap = [(h[0], 0, 0.0, j0)]                       # (g + h, -i, g, j): 비용이 같으면 더 앞 줄부터
    j = j0
    while heap:
        _, mi, gc, j = heapq.heappop(heap)
        i = -mi
        if closed[i][j]:
            continue
        closed[i][j] = True
        if i == N:
            break                                     # 맨 끝 줄에 도착
        ni = i + 1
        lim = 1 if ni <= KIN_ROWS else 2              # 처음 KIN_ROWS m 는 1m 에 옆으로 1칸(0.25m)까지만
        row, gn, pn, cn = pen[ni], g[ni], prev[ni], closed[ni]
        for dj in range(-lim, lim + 1):
            nj = j + dj
            if 0 <= nj < nq and not cn[nj]:
                ng = gc + 1.0 + move_cost(dj) + row[nj]
                if ng < gn[nj]:
                    gn[nj] = ng
                    pn[nj] = j
                    heapq.heappush(heap, (ng + h[ni], -ni, ng, nj))
    js = np.zeros(n_rows, np.int64)                   # 끝에서 거꾸로 따라가며 길 만들기
    js[N] = j
    for r in range(N, 0, -1):
        js[r - 1] = prev[r][js[r]]
    return js


def dp_grid(penalty, j0):
    """비교용: 같은 격자를 줄마다 차례로 푸는 동적 계획법 (L4 Bellman 식). A* 와 같은 길이 나온다"""
    n_rows, nq = penalty.shape
    INF = 1e9
    cost = np.full(nq, INF)
    cost[j0] = 0.0
    back = np.zeros((n_rows, nq), np.int64)
    idx = np.arange(nq)
    steps = np.array([-2, -1, 0, 1, 2])
    move = move_cost(steps).astype(float)
    move_near = move.copy()
    move_near[np.abs(steps) == 2] = INF
    pad = np.full(nq + 4, INF)
    for i in range(1, n_rows):
        pad[2:-2] = cost
        mv = move_near if i <= KIN_ROWS else move
        cand = np.stack([pad[2 - dj:2 - dj + nq] for dj in steps]) + mv[:, None]
        k = cand.argmin(0)
        cost = cand[k, idx] + penalty[i]
        back[i] = idx - steps[k]
    j = int(np.argmin(cost))
    js = np.zeros(n_rows, np.int64)
    for i in range(n_rows - 1, -1, -1):
        js[i] = j
        j = back[i, j] if i > 0 else j
    return js


def plan_path(tracks, odo, q_car, hw, v_plan, road_kappa=None, N=45, lat_margin=LAT_MARGIN):
    """격자(앞 1m x 옆 0.25m) 그래프에서 A* 로 제일 싼 길 찾기 (L8 motion planning)
    앞 45m 를 미리 펼쳐 놓고 비용이 제일 작은 길을 고르고, 매 프레임 다시 계산한다 (L5 MPC 와 같은 생각).
    비용 = 옆으로 움직인 양 + 차선 가운데서 벗어난 양 + 막힌 칸(다른 차가 지나갈 자리)
    v_plan: 이 속도로 달린다고 보고 다른 차를 만나는 곳을 계산한다
    lat_margin: 옆 여유"""
    # 바퀴 하나라도 도로 밖이면 도로 이탈 -> 차 옆면이 도로 끝에서 EDGE_MARGIN 은 떨어지게
    qlim = max(0.5, hw - CAR_HALF_W - EDGE_MARGIN)
    qs = np.arange(-qlim, qlim + 1e-6, 0.25)
    nq = len(qs)
    s_grid = np.arange(N + 1, dtype=float)
    blocked = np.zeros((N + 1, nq), bool)
    owner = np.full((N + 1, nq), -1, np.int64)          # 어느 차 때문에 막혔는지
    soft = np.zeros((N + 1, nq))                         # 막힌 칸 바로 앞 '다가가는 구역' (0~1)
    for ti, t in enumerate(tracks):
        if t['hits'] < 2:
            continue
        rel = t['s'] - odo
        a = min(t['vel'] / max(v_plan, 0.5), 0.85)      # 저 차도 움직이니까 만나는 곳이 더 멀다
        pad = t.get('pad', 0.0)                          # 오토바이가 앞뒤로 왔다 갔다 하는 만큼
        s_lo = (rel - pad - FRONT_FROM_CAM - LON_MARGIN) / (1 - a)
        s_hi = (rel + t['L'] + pad + REAR_FROM_CAM + LON_MARGIN) / (1 - a)
        rows = (s_grid >= s_lo) & (s_grid <= s_hi)
        if not rows.any():
            continue
        cols = np.abs(qs - t['q']) < (CAR_HALF_W + t['w'] / 2 + lat_margin)
        if NO_PASS_CURVE and road_kappa is not None:
            # 그 차 옆을 지나갈 구간에 급커브가 있으면 도로 전체를 막는다 (커브에서 추월 금지)
            kk = np.abs(np.asarray(road_kappa))[rows[:len(road_kappa)]]
            if kk.size and kk.max() > 1.0 / NO_PASS_R:
                cols[:] = True
        cols2 = np.broadcast_to(cols[None, :], (N + 1, nq))   # 줄마다 막히는 옆 칸
        qd = t.get('qd', 0.0)
        if BIKE_PRED and abs(qd) > QD_MIN and not cols.all():
            # 옆으로 움직이는 오토바이: 내가 i m 앞 줄에 도착하는 시간에 오토바이가 있을 위치를 막는다
            # 멀리 예측할수록 틀리니까 여유를 늘린다
            tt = np.minimum(s_grid / max(v_plan, 0.5), T_PRED)
            qp = t['q'] + qd * tt
            end = math.copysign(hw / 2 + 0.3, qd)
            qp = np.minimum(qp, max(t['q'], end)) if qd > 0 else np.maximum(qp, min(t['q'], end))
            unc = 0.15 * tt
            cols2 = np.abs(qs[None, :] - qp[:, None]) < (CAR_HALF_W + t['w'] / 2 + lat_margin + unc[:, None])
        cell = rows[:, None] & cols2
        owner[cell & ~blocked] = ti
        blocked |= cell
        if SOFT_COST > 0:
            # 막힌 칸 앞 몇 m 는 가까울수록 비싸게 -> 차선을 미리 바꾼다
            soft_len = max(SOFT_LEN, 1.5 * v_plan)   # 빠를수록 더 일찍
            w = np.clip(1.0 - (s_lo - s_grid) / soft_len, 0.0, 1.0) * (s_grid < s_lo)
            first = cols2[int(np.clip(math.ceil(s_lo), 0, N))]   # 처음 만나는 줄에서 막히는 옆 칸
            soft = np.maximum(soft, w[:, None] * first[None, :])
    lane = hw / 2
    dev = np.minimum(np.abs(qs - lane), np.abs(qs + lane))
    edge0 = max(qlim - 0.5, lane) if EDGE_OUT else qlim - 0.5     # 여기서부터 도로 끝 비용
    node = CENTER_W * dev ** 2 + 2.0 * np.maximum(np.abs(qs) - edge0, 0)
    penalty = node[None, :] + blocked * 300.0 + SOFT_COST * soft
    if road_kappa is not None and CURVE_CENTER:
        # 급커브에서는 도로 가운데 쪽으로 (끔)
        k = np.abs(np.asarray(road_kappa))[:, None]
        sharp = np.clip((k - 1 / 20.0) / (1 / 10.0 - 1 / 20.0), 0.0, 1.0)
        penalty = penalty + sharp * 3.0 * (qs[None, :] / max(hw, 1.0)) ** 2
    elif road_kappa is not None:
        # 급커브 안쪽은 반지름이 너무 작아서 못 돈다 -> 안쪽은 살짝 피한다
        # kappa > 0 = 오른쪽으로 휨 -> 오른쪽(q > 0)이 안쪽
        k = np.asarray(road_kappa)[:, None]
        r_eff = 1.0 / np.maximum(np.abs(k), 1e-4) - qs[None, :] * np.sign(k)
        penalty = penalty + (r_eff < 9.0) * 2.0
    j0 = int(np.argmin(np.abs(qs - q_car)))
    js = dp_grid(penalty, j0) if PLANNER == 'dp' else astar_grid(penalty, j0)
    path = qs[js].astype(float)
    bl = blocked[np.arange(N + 1), js]
    i0 = 0
    while i0 < N and bl[i0]:
        # 처음부터 막힌 칸 안에 있으면 (옆에 차가 지나가는 중) 빠져나오는 동안은 무시한다
        # 단, 그 차가 내 바로 앞에서 옆으로 겹치면 앞차 -> 무시하면 박는다
        t = tracks[int(owner[i0, js[i0]])]
        if t['s'] - odo > (0.0 if NEAR_LEAD else FRONT_FROM_CAM + 0.3) and abs(t['q'] - q_car) < CAR_HALF_W + t['w'] / 2:
            break
        i0 += 1
    hit = np.flatnonzero(bl[i0:]) + i0
    s_free = float('inf') if len(hit) == 0 else float(hit[0])
    # 비켜갈 수 없으면 길을 막는 차 = 앞차
    lead = None if len(hit) == 0 else tracks[int(owner[hit[0], js[hit[0]]])]
    for _ in range(2):
        path[1:-1] = 0.25 * path[:-2] + 0.5 * path[1:-1] + 0.25 * path[2:]
    return path, s_free, lead, qs


