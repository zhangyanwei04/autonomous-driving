"""자율주행 메인: 카메라 그림 + 내 속도/조향 -> [목표 조향각(도), 목표 속도(km/h)]

Lecture 3 의 CAL 구조를 따라했다:
  카메라 -> 인식 -> 중간 값 몇 개(affordance) -> 판단 -> 제어 -> 조향 / 속도
판단과 제어는 Lecture 8 의 계층 구조로 나눴다:
  행동 계획 (behavior planning)  : 상태 기계로 지금 할 행동 고르기     behavior.py
  움직임 계획 (motion planning)  : 격자 그래프에서 A* 로 갈 길 찾기     planner.py
  피드백 제어 (feedback control) : Stanley 로 그 길 따라가기 (L5)      이 파일
  (트랙이 한 바퀴로 정해져 있어서 route planning 은 필요 없다)

한 프레임 순서 (이 버전은 2~4 를 팀원이 만든 모델로 한다: team_perception.py)
 1. 색으로 픽셀 나누기 (도로/풀/흰선/기타)        segment.py
 2. 도로 중앙선, 도로 폭 찾기                      팀원 모델 (차선 분할 + 차선 메모리)
 3. 차 찾기 (YOLO 박스 -> 3D 위치)                 팀원 모델 + detector.py
 4. 신호등 (YOLO 박스), 정지선 찾기                팀원 모델, road.py
 5. 다른 차를 기억하고, A* 로 비켜갈 길 찾기         planner.py
 6. affordance 정리: 중앙선까지 거리, 도로와 각도, 앞차 거리, 빨간불, 위험
 7. 행동 고르기: 상태 기계 (긴급 정지 > 빨간불 > 따라가기 > 비켜가기 > 그냥 달리기)   behavior.py
 8. 가로 제어: Stanley (L5)
"""
import math
import os
import time
import numpy as np
from .camera import W, BX0, BY0, BDY, WHEELBASE, REAR_AXLE_BACK, MAX_WHEEL, FRONT_FROM_CAM, CAR_HALF_W
from .segment import ColorSegmenter
from .road import RoadTracker, to_frenet, from_frenet
from .detector import ObjectDetector, detect_signal
from .planner import (Tracker, plan_path, V_CRUISE, CAR_SPEED, A_LAT, A_BRAKE, A_PLAN, R_TURN,
                      LAT_MARGIN, EDGE_MARGIN)
from .behavior import SignalFSM, BehaviorFSM, follow_speed, FOLLOW_STOP_GAP, MATCH_LEAD, REACT
from .team_perception import TeamPerception

_now = time.monotonic
# 인식 방법: 'team' = 팀원이 만든 모델 (team_perception.py, 이 버전의 기본), 'ours' = 우리 색 분할 + 도로 피팅 + CNN
PERCEPTION = os.environ.get('A3_PERCEPTION', 'team')
RECOVERY = os.environ.get('A3_RECOVERY', '1') == '1'    # 비교 실험용 스위치
ALIGN_DIST = float(os.environ.get('A3_ALIGN_DIST', '10'))      # 앞차 뒤로 줄 설 때 이 거리 안에 앞차 차선으로 옮긴다 (m)
LOCK_TIME = float(os.environ.get('A3_LOCK_TIME', '8'))         # 도로가 화면 옆으로 잘렸을 때 핸들을 끝까지 꺾는 최대 시간 (초)
# 가로 제어 방법: 'pp' = pure pursuit, 'stanley' = Stanley (L5). Stanley 가 커브 안쪽으로 덜 질러갔다
LATERAL = os.environ.get('A3_LATERAL', 'stanley')
STANLEY_K = float(os.environ.get('A3_STANLEY_K', '1.5'))       # 옆 거리 오차 게인
STANLEY_V_SOFT = 1.0                                            # 느릴 때 값이 너무 커지지 않게
STANLEY_D = float(os.environ.get('A3_STANLEY_D', '0.3'))       # 핸들 흔들림 줄이기 (damping)
STAN_TH = float(os.environ.get('A3_STAN_TH', '0.25'))          # 빠를 때 방향 오차를 고치는 시간 (초, 0 = 안 씀)
STAN_PREV = float(os.environ.get('A3_STAN_PREV', '0.1'))       # 길 곡률을 이만큼(초) 앞에서 본다
PASS_GAP = os.environ.get('A3_PASS_GAP', '0') == '1'          # 비켜가는 중 앞차에 다가가는 속도 제한 (끔)
BEV_LATERAL = os.environ.get('A3_BEV_LATERAL', '1') == '1'    # 다른 차 옆 위치를 지도에서 바로 재기
# 비켜갈 길이 없으면 더 느린 속도로도 계획해 본다 (되는 것 중 제일 빠른 것)
PASS_SPEEDS = tuple(float(x) for x in os.environ.get('A3_PASS_SPEEDS', '5.0,3.5,2.3,1.96').split(',') if x)
CREEP2 = os.environ.get('A3_CREEP2', '1') == '1'              # 도로 끝에 걸린 채 앞차 뒤에 서 있으면 천천히 움직이기
NOROAD_AEB = os.environ.get('A3_THRU_LEAD', '1') == '1'       # 도로를 놓쳤을 때도 바로 앞 차 보고 속도 줄이기
EDGE_GUARD = os.environ.get('A3_EDGE_GUARD', '1') == '1'      # 내 차 바로 앞 양옆 풀까지 거리로 도로 끝 지키기
SEE_CARS = os.environ.get('A3_SEE_CARS', '0') == '1'          # 앞 차 위치까지는 도로가 보인 걸로 치기 (끔)
LD_K = float(os.environ.get('A3_LD_K', '0.9'))                 # pure pursuit 앞보기 거리 d = K v + 3
CURVE_MARGIN = os.environ.get('A3_CURVE_MARGIN', '0') == '1'  # 급커브에서 옆 여유 더 두기 (끔)
AEB_LANE = os.environ.get('A3_AEB_LANE', '1') == '1'          # 긴급 제동: 자동차는 자기 차선 가운데에 있다고 보기
EDGE_GUARD_MARGIN = 0.15   # 차 옆면과 풀 사이에 남길 여유 (m)
EDGE_GUARD_GAIN = 40.0     # 1m 넘어갈 때마다 핸들 몇 도 꺾을지
# 보이는 도로 길이로 속도 제한할 때 쓰는 감속도 (m/s^2). v = sqrt(2 A_SEE (보이는 길이 - 여유)) + 1
A_SEE = float(os.environ.get('A3_A_SEE', '8.0'))
# 커브에서 세게 밟거나 세게 서면 바퀴가 미끄러져서 핸들이 안 먹는다 (타이어 힘에는 한계가 있다)
# -> 옆 가속도가 클수록 속도 명령을 지금 속도 가까이로만 바꾼다
TC = os.environ.get('A3_TC', '1') == '1'
TC_DV = float(os.environ.get('A3_TC_DV', '4.0'))       # 커브에서 지금 속도와 명령의 차이 한계 (km/h)
TC_ALAT = float(os.environ.get('A3_TC_ALAT', '15.0'))  # 옆 가속도가 이만큼이면 위 한계를 다 쓴다 (m/s^2)
ALIGN = os.environ.get('A3_ALIGN', '1') == '1'          # 비켜갈 길이 없으면 앞차 바로 뒤로 옮기기
OFFROAD_GO = os.environ.get('A3_OFFROAD_GO', '1') == '1'  # 풀 위에서는 멈추지 않고 도로로 돌아가기
# 바퀴 하나라도 도로 밖이면 '도로 밖' 이고, 5초 계속이면 실격이다
# -> 도로 모델로 네 바퀴 위치를 재서, 나갔으면 서 있지 말고 도로 안으로 들어간다
EDGE_BACK = os.environ.get('A3_EDGE_BACK', '1') == '1'
EDGE_BACK_V = float(os.environ.get('A3_EDGE_BACK_V', '3.0'))   # 이때 최소 속도 (m/s)
WHEEL_HALF = 1.1           # 왼쪽/오른쪽 바퀴가 차 가운데에서 떨어진 거리 (m)
NOROAD_V = float(os.environ.get('A3_NOROAD_V', '3.0'))         # 도로를 놓쳤을 때 도로로 돌아가는 속도 (m/s)
# 명령이 늦게 먹는 만큼 미리 계산하기: 시뮬레이터는 계산을 기다리지 않아서, 그림을 받고 계산하는 동안에도 차는 간다.
# 늦게 먹는 조향으로 Stanley 를 그대로 쓰면 빠를 때 차가 좌우로 점점 크게 흔들렸다.
# -> 자전거 모델(L5)로 명령이 먹을 때쯤의 내 위치를 계산하고, 그 위치에서 Stanley 를 계산한다
PRED = float(os.environ.get('A3_PRED', '2.5'))         # 앞을 볼 시간 = 프레임 간격(계산 시간)의 몇 배 (0 = 안 씀)
PRED_MAX = float(os.environ.get('A3_PRED_MAX', '0.25'))   # 최대 (초)
STEER_RATE = 1.5 / MAX_WHEEL * 30.0                    # 앞바퀴가 돌아가는 최대 빠르기 (명령 단위 도/초, 끝까지 약 0.27초)


def steer_to(tx, ty):
    """pure pursuit (L5): 뒷바퀴 축에서 목표점 (tx, ty) 를 지나는 원을 따라간다.
    곡률 kappa = 2 ty / d^2, 조향각 delta = atan(L kappa)"""
    kappa = 2.0 * ty / ((tx + REAR_AXLE_BACK) ** 2 + ty ** 2)
    wheel = math.atan(WHEELBASE * kappa)
    return float(np.clip(wheel / MAX_WHEEL * 30.0, -30.0, 30.0)), kappa


def predict_pose(v, steer_now, steer_cmd, T):
    """자전거 모델 (L5) 로 T 초 뒤 카메라 위치 계산.
    뒷바퀴 축이 차 방향으로 움직이고, 방향은 v tan(앞바퀴 각) / 축간거리 만큼 바뀐다.
    앞바퀴는 지금 각도에서 지난번에 보낸 명령 쪽으로 STEER_RATE 빠르기로 돌아간다.
    반환 (x 앞, y 오른쪽, a 오른쪽으로 돈 각도) - 지금 카메라 기준"""
    n = max(1, int(math.ceil(T / 0.02)))
    h = T / n
    rx, ry, a = -REAR_AXLE_BACK, 0.0, 0.0
    st = steer_now
    for _ in range(n):
        st += float(np.clip(steer_cmd - st, -STEER_RATE * h, STEER_RATE * h))
        da = v * math.tan(st / 30.0 * MAX_WHEEL) / WHEELBASE * h
        rx += v * h * math.cos(a + da / 2)
        ry += v * h * math.sin(a + da / 2)
        a += da
    return rx + REAR_AXLE_BACK * math.cos(a), ry + REAR_AXLE_BACK * math.sin(a), a


def stanley_steer(road, s_car, path, v, prev_delta, pose=None):
    """Stanley 제어 (L5): delta = psi + atan(k d / (v + v_soft))
    psi: 길 방향 - 내 방향, d: 앞바퀴 축에서 길까지 옆 거리.
    핸들이 덜 흔들리게 지난 조향과 섞는다 (damping).
    pose: 명령이 먹을 때쯤의 내 위치 (predict_pose). 주면 그 위치에서 계산한다
    반환 (조향 명령 -30~30, 조향각 rad)"""
    n = min(len(path), 15)
    idx = np.arange(n, dtype=float)
    X, Y = from_frenet(road, s_car + idx, path[:n])          # 길 위의 점들 (카메라 기준)
    shift = 0.0
    if pose is not None:
        # 길 위 점들을 미리 계산한 내 위치 기준으로 옮긴다 (평행 이동 + 회전)
        px, py, pa = pose
        c, s = math.cos(pa), math.sin(pa)
        dx, dy = X - px, Y - py
        X, Y = c * dx + s * dy, -s * dx + c * dy
        shift = px
    fx = WHEELBASE - REAR_AXLE_BACK                             # 앞바퀴 축 위치
    k = int(np.argmin((X - fx) ** 2 + Y ** 2))
    k2 = min(max(k, 1), n - 1)
    tx, ty = X[k2] - X[k2 - 1], Y[k2] - Y[k2 - 1]
    norm = math.hypot(tx, ty) + 1e-9
    tx, ty = tx / norm, ty / norm
    psi = math.atan2(ty, tx)                                    # 오른쪽 +
    d = (X[k] - fx) * (-ty) + Y[k] * tx                         # 길이 내 오른쪽이면 +
    delta_sc = psi + math.atan(STANLEY_K * d / (v + STANLEY_V_SOFT))
    if STAN_TH > 0 and n >= 6:
        # 빠를 때: 길이 휘는 만큼은 미리 꺾고 (곡률 앞먹임), 방향 오차는 천천히 (STAN_TH 초에 걸쳐) 고친다
        # 빠를수록 방향 오차에 너무 세게 반응하면 차가 좌우로 흔들린다
        j = int(np.clip(round(fx + shift + v * STAN_PREV), 2, n - 3))
        h1 = math.atan2(Y[j] - Y[j - 2], X[j] - X[j - 2])
        h2 = math.atan2(Y[j + 2] - Y[j], X[j + 2] - X[j])
        kap = ((h2 - h1 + math.pi) % (2 * math.pi) - math.pi) / 2.0
        ff = math.atan(WHEELBASE * kap)
        g = min(1.0, WHEELBASE / (max(v, 0.1) * STAN_TH))
        delta_sc = ff + g * (psi - ff) + math.atan(STANLEY_K * d / (v + STANLEY_V_SOFT))
    delta = delta_sc - STANLEY_D * (delta_sc - prev_delta)
    delta = float(np.clip(delta, -MAX_WHEEL, MAX_WHEEL))
    return delta / MAX_WHEEL * 30.0, delta


class Driver:
    def __init__(self, use_cnn=True, weights=None):
        self.seg = ColorSegmenter()
        self.roads = RoadTracker()
        self.detector = ObjectDetector(weights)      # weights=None 이면 models/ 에서 제일 최근 .pth
        self.use_cnn = use_cnn
        self.team = TeamPerception() if PERCEPTION == 'team' else None
        self.tracker = Tracker()
        self.signal = SignalFSM()        # 신호등 상태 기계 (L8)
        self.behavior = BehaviorFSM()    # 행동 상태 기계 (L8)
        self.weather = None
        self.last_time = None
        self.last_steer = 0.0
        self.stopped = 0.0
        self.off_road = 0.0
        self.following = False      # 지난 프레임에 앞차를 따라가고 있었나
        self.lock_t = 0.0           # 핸들 끝까지 꺾고 있던 시간
        self.delta = 0.0            # 지난 조향각 (rad)
        self.dt = 0.02
        self.dt_f = 0.02            # 프레임 간격 평균 (초)
        self.path = None
        self.dets = []              # 지금 쓰는 차 검출 (긴급 제동에 쓴다)
        self.dets_new = []          # 이번 프레임에 새로 찾은 차 (기억하기에 쓴다)
        self.light = None
        self.line = None
        self.v_des = 0.0
        self.lim = ''
        self.sig_state = ''
        self.affordances = {}
        self.debug = {}
        self.caps = {}              # 속도 제한 값들 (디버그용)
        self.sharp = False          # 15m 안에 급커브가 있나
        self.wheel_out = None       # 바퀴가 도로 끝 밖으로 나간 거리 (m, + 면 나감)
        self.out_t = 0.0            # 바퀴가 도로 밖에 있던 시간

    # ---------------- 한 프레임 ----------------
    def step(self, rgb, speed_kmh, steering_deg, metrics=None):
        now = _now()
        dt = 0.02 if self.last_time is None else min(max(now - self.last_time, 0.005), 0.1)
        self.last_time = now
        self.dt = dt
        self.dt_f = 0.8 * self.dt_f + 0.2 * dt      # 프레임 간격 평균 (= 한 번 계산하는 데 걸리는 시간)
        v = max(speed_kmh, 0.0) / 3.6

        w = self.seg.update_weather(rgb)
        if w != self.weather:
            self.weather = w
            self.detector.set_weather(w)
        lab = self.seg.label(rgb)
        self.tracker.predict(dt, v)
        if self.team is not None:
            # 팀원 모델로 도로, 차, 신호등 찾기
            road, self.dets_new, self.dets, self.light = self.team.update(
                rgb, lab, speed_kmh, steering_deg, now, v, dt, self.roads, self.detector)
        else:
            road = self.roads.update(lab, v, steering_deg, dt)
            self.dets = self.dets_new = self.detector.detect(rgb, lab, use_cnn=self.use_cnn)
            self.light = detect_signal(rgb)
        self.line = self.roads.find_stop_line(lab) if road is not None else None
        stop_gap, self.sig_state = self.signal.update(self.tracker.time, self.tracker.odo, self.light, self.line)

        hw = self.roads.width_est / 2
        # ---- affordance (L3 CAL 의 중간 값) ----
        aff = dict(d_center=None, psi=None, road_width=2 * hw, lead_gap=None, lead_speed=None,
                   red_light=stop_gap is not None, stop_dist=stop_gap, hazard_speed=None, cruise_speed=V_CRUISE,
                   pass_speed=None)
        steer = self.last_steer
        if road is not None:
            s_car, q_car = to_frenet(road, 0.0, 0.0)
            k = int(np.argmin(road['X'] ** 2 + road['Y'] ** 2))
            aff['d_center'] = q_car                                         # 중앙선까지 거리 (오른쪽 +)
            aff['psi'] = math.atan2(road['ty'][k], road['tx'][k])           # 도로 방향 - 내 방향 (rad)
            fx = WHEELBASE - REAR_AXLE_BACK
            qw = [to_frenet(road, x, y)[1] for x in (fx, -REAR_AXLE_BACK) for y in (-WHEEL_HALF, WHEEL_HALF)]
            self.wheel_out = max(abs(q) for q in qw) - hw                   # 네 바퀴 중 제일 바깥 바퀴
            self.tracker.update(self.dets_new, s_car, hw, lambda X, Y: to_frenet(road, X, Y),
                                self.roads.lateral_of if BEV_LATERAL else None)
            kap = np.interp(s_car + np.arange(46.0), road['S'], road['kappa'])
            # 지난 프레임에 앞차를 따라가고 있었으면 옆 여유를 0.3m 더 둔다 (왔다 갔다 하지 않게)
            margin = LAT_MARGIN + (0.3 if self.following else 0.0)
            if CURVE_MARGIN and np.abs(kap[:20]).max() > 1.0 / 20.0:
                # 급커브에서는 옆 여유를 더 둔다
                margin += 0.4
            # 먼저 최고 속도로 달린다고 보고 길을 찾는다
            path, s_free, lead, _ = plan_path(self.tracker.tracks, self.tracker.odo, q_car, hw, V_CRUISE, kap,
                                              lat_margin=margin)
            if lead is not None:
                for v_try in PASS_SPEEDS:
                    p2, f2, l2, _ = plan_path(self.tracker.tracks, self.tracker.odo, q_car, hw, v_try, kap,
                                              lat_margin=margin)
                    if l2 is None:            # 이 속도면 비켜갈 수 있다
                        # 막는 차가 아직 멀면 지금 바로 느려질 필요는 없다
                        gap = lead['s'] - self.tracker.odo - FRONT_FROM_CAM
                        vl = lead['vel'] * (0.8 if lead['bike'] else 1.0)
                        v_ok = v_try
                        if PASS_GAP:
                            # 비켜가는 중에도 앞차에 너무 빨리 다가가지 않게
                            v_ok = min(v_try, vl + 0.15 * max(gap - FOLLOW_STOP_GAP, 0.0))
                        aff['pass_speed'] = max(v_ok, follow_speed(gap, vl)) if MATCH_LEAD else v_ok
                        path, s_free, lead = p2, f2, None
                        break
            self.following = lead is not None
            if ALIGN and lead is not None and lead['s'] - self.tracker.odo < 25.0 and not lead['bike']:
                # 비켜갈 길이 없으면 앞차 바로 뒤(같은 차선 가운데)에 선다
                k = np.arange(len(path))
                qmax = hw - CAR_HALF_W - EDGE_MARGIN
                q_lead = float(np.clip(lead['q'], -qmax, qmax))      # 도로 안쪽으로
                path = q_car + (q_lead - q_car) * np.clip(k / ALIGN_DIST, 0, 1)
            self.path = path
            # ---- 가로 제어 ----
            # pure pursuit 앞보기 거리 d = K v + 3 (L5). 이 곡률은 커브 속도 제한에도 쓴다
            ld = min(max(6.0, LD_K * v + 3.0), len(path) - 1.0)
            qt = float(np.interp(ld, np.arange(len(path)), path))
            tx, ty = from_frenet(road, s_car + ld, qt)
            steer, kappa = steer_to(float(tx), float(ty))
            if LATERAL == 'stanley':
                pose = None
                if PRED > 0:
                    # 지금 보낸 명령은 계산 시간만큼 뒤에 먹는다 -> 그때의 내 위치에서 계산
                    pose = predict_pose(v, steering_deg, self.last_steer, min(PRED * self.dt_f, PRED_MAX))
                steer, _ = stanley_steer(road, s_car, path, v, self.delta, pose)
            # 달리는 속도: 커브에서는 옆 가속도 A_LAT 를 넘지 않게, 안 보이는 곳 앞에서는 설 수 있게
            v_pp = math.sqrt(A_LAT / max(abs(kappa), 1e-3))       # 지금 도는 원
            v_cr = min(V_CRUISE, v_pp)
            if abs(kappa) > 1.0 / R_TURN:
                v_cr = min(v_cr, 2.5)      # 이 차가 돌 수 있는 것보다 급하다 -> 천천히
            v_ahead = 99.0
            ahead = (road['S'] > s_car + 1.0) & (road['S'] < s_car + 30.0)
            if ahead.any():
                # 앞쪽 곡률마다 그 점에서 낼 수 있는 속도까지 A_PLAN 으로 줄일 수 있게 (반응 시간 동안 가는 거리는 뺀다)
                d = road['S'][ahead] - s_car
                vk = np.sqrt(A_LAT / np.maximum(np.abs(road['kappa'][ahead]), 1e-3))
                v_ahead = float(np.min(np.sqrt(vk ** 2 + 2 * A_PLAN * np.maximum(d - 2.0 - v * REACT, 0))))
                v_cr = min(v_cr, v_ahead)
            de = road['data_end']
            if SEE_CARS:
                # 앞 차가 있는 곳까지는 도로가 이어진다 (차는 도로 위에만 있다)
                for t in self.tracker.tracks:
                    rel = t['s'] - self.tracker.odo
                    if t['hits'] >= 5 and abs(t['q']) < hw and rel > de:
                        de = max(de, min(rel + t['L'], 45.0))
            v_see = math.sqrt(2 * A_SEE * max(de - 2.0 - v * REACT, 0.0)) + 1.0      # 보이는 곳 안에서 설 수 있게
            v_cr = min(v_cr, v_see)
            aff['cruise_speed'] = v_cr
            self.caps = dict(pp=round(v_pp, 2), ahead=round(v_ahead, 2), see=round(v_see, 2))
            near15 = (road['S'] > s_car - 2.0) & (road['S'] < s_car + 15.0)
            self.sharp = bool(near15.any() and np.abs(road['kappa'][near15]).max() > 1.0 / 15.0)
            if lead is not None:          # 비켜갈 길이 없어서 내 길을 막는 차 = 앞차
                aff['lead_gap'] = lead['s'] - self.tracker.odo - FRONT_FROM_CAM
                aff['lead_speed'] = lead['vel'] * (0.8 if lead['bike'] else 1.0)   # 오토바이는 더 느려질 수 있다
            aff['hazard_speed'] = self.emergency_brake(road, s_car, path, v)
            self.debug = dict(q=round(q_car, 2), qt=round(qt, 2), free=s_free, ntr=len(self.tracker.tracks),
                              de=round(road['data_end'], 1), w=round(self.roads.width_est, 2))
        else:
            steer, aff['cruise_speed'] = self.no_road_steer()
            self.path = None
            self.wheel_out = None
            self.debug = dict(noroad=self.roads.lost, steer=round(steer, 1))
            if NOROAD_AEB:
                # 도로를 놓쳐도 바로 앞 차에는 박지 않게 속도를 줄인다
                for d in self.dets:
                    gap = d['X'] - FRONT_FROM_CAM
                    if gap < 8.0 and d['Y0'] < CAR_HALF_W + 0.3 and d['Y1'] > -CAR_HALF_W - 0.3:
                        v_obj = 0.8 if d['bike'] else 1.3
                        v_lim = 0.0 if gap < 1.5 else (v_obj if gap < 4.5 else min(2.0, v_obj + 0.4 * (gap - 4.5)))
                        aff['cruise_speed'] = min(aff['cruise_speed'], v_lim)
        if self.roads.lost > 10:
            aff['cruise_speed'] = min(aff['cruise_speed'], 3.0)
        if EDGE_GUARD and self.roads.bev is not None:
            steer = self.edge_guard(self.roads.bev, steer, v)
        # 차 바로 앞 땅이 거의 풀이면 길 밖으로 나가는 중 -> 제일 가까운 도로로 돌아간다
        front = lab[-10:, 130:190]
        self.off_road = self.off_road + dt if (front == 2).mean() > 0.6 else 0.0
        if RECOVERY and self.off_road > 0.2:
            steer, v_back = self.no_road_steer()
            aff['cruise_speed'] = min(aff['cruise_speed'], v_back)
            aff['d_center'] = None
        # 바퀴가 도로 끝 밖에 있던 시간 
        out = (self.wheel_out is not None and self.wheel_out > -0.05) or self.off_road > 0.2
        self.out_t = self.out_t + dt if out else 0.0
        self.affordances = aff
        # ---- 행동 고르기: 상태 기계  ----
        self.lim, v_des = self.behavior.step(aff, v, self.sharp)
        # 5초 동안 서 있으면 실격이라서, 신호 기다리는 게 아니면 조금씩 움직인다
        self.stopped = self.stopped + dt if speed_kmh < 1.0 else 0.0
        if self.stopped > 3.0 and v_des < 1.0 and self.lim not in ('decelerate_to_stop', 'stop'):
            v_des = 1.2
        # 앞차 때문에 서 있는데 내 차가 도로 끝을 넘었으면 천천히 움직여서 도로 안으로 들어간다
        d = aff['d_center']
        if (d is not None and self.lim == 'follow_leader' and abs(d) + CAR_HALF_W > hw - 0.1
                and aff['lead_gap'] is not None and aff['lead_gap'] > (1.0 if CREEP2 else 3.0)):
            # CREEP2: 앞차보다 느리게 움직이면서 앞차 차선으로 들어간다
            v_des = max(v_des, min(1.2, 0.8 * aff['lead_speed']) if CREEP2 else 1.2)
        if (OFFROAD_GO and self.off_road > 0.2 and self.lim not in ('decelerate_to_stop', 'stop')
                and (aff['hazard_speed'] is None or aff['hazard_speed'] > 0.5)):
            # 풀 위에 5초 있으면 실격 -> 앞차 때문에 서야 해도 풀 위에서는 천천히 도로로 돌아간다
            v_des = max(v_des, 1.5)
        if EDGE_BACK and self.out_t > 0.3 and self.lim not in ('decelerate_to_stop', 'stop'):
            # 바퀴가 도로 밖이면 서 있지 말고 도로 안으로 들어간다 
            gap = aff['lead_gap']
            touching = ((aff['hazard_speed'] is not None and aff['hazard_speed'] <= 0.0)
                        or (gap is not None and gap <= 1.5))
            if not touching:
                v_des = max(v_des, 1.2 if gap is not None and gap < 6.0 else EDGE_BACK_V)
            elif self.out_t > 1.5:
                v_des = max(v_des, 0.8)      # 앞차에 거의 붙어 있어도 실격(5초)보다는 조금씩 움직이는 게 낫다
        if TC and self.lim != 'emergency_stop':
            # 지금 옆 가속도 = v^2 / 도는 반지름 (자전거 모델)
            wheel = max(abs(steer), abs(steering_deg)) / 30.0 * MAX_WHEEL
            a_lat = v * v * math.tan(wheel) / WHEELBASE
            use = a_lat / TC_ALAT
            band = (15.0 - (15.0 - TC_DV) * min(use, 1.0)) / 3.6     # m/s 
            v_des = min(max(v_des, v - band), v + band)
        self.last_steer = steer
        self.delta = steer / 30.0 * MAX_WHEEL      # 실제로 보낸 조향 
        self.v_des = v_des
        return [steer, float(np.clip(v_des * 3.6, 0.0, 100.0))]

    def emergency_brake(self, road, s_car, path, v_now=0.0):
        """긴급 제동: 이번 프레임에 찾은 차가 내 길 앞을 막고 있으면
        그 앞에서 설 수 있는 속도로 줄인다"""
        limit = None
        for d in self.dets:
            gap = d['X'] - FRONT_FROM_CAM                    # 내 앞 범퍼에서 그 차 뒤까지
            if gap > 25.0:
                continue
            u0, _, u1, _ = d['box']
            if (u0 <= 1 and u1 < 150) or (u1 >= W - 1 and u0 > 170):
                continue                                     # 화면 옆에 걸친 차 = 옆을 지나가는 중
            s0, q0 = to_frenet(road, d['X'], d['Y0'])
            s1, q1 = to_frenet(road, d['X'], d['Y1'])
            ds = 0.5 * (s0 + s1) - s_car
            # 그 거리에서 내 길이 어디쯤 있나
            q_path = float(np.interp(max(ds, 0.0), np.arange(len(path)), path))
            lo, hi = min(q0, q1), max(q0, q1)
            qc = 0.5 * (lo + hi)
            if AEB_LANE and not d['bike'] and abs(qc) > 0.5:
                # 자동차는 차선을 안 바꾸고 차선 가운데로 달린다 -> 그 차선 가운데 + 차 폭으로 본다
                lane_c = math.copysign(self.roads.width_est / 4, qc)
                lo, hi = lane_c - d['W'] / 2 - 0.15, lane_c + d['W'] / 2 + 0.15
            if lo - 0.25 < q_path + CAR_HALF_W and hi + 0.25 > q_path - CAR_HALF_W:
                v_obj = 3.0 if d['bike'] else CAR_SPEED
                v = v_obj * 0.8 + math.sqrt(2 * A_BRAKE * max(gap - 1.5 - v_now * REACT, 0.0))
                if gap < 1.0:
                    v = 0.0
                limit = v if limit is None else min(limit, v)
        return limit

    def no_road_steer(self):
        """도로를 잃었을 때: 지도에서 제일 가까운 도로 쪽으로 천천히 돌아간다.
        도로가 안 보이면 하던 방향으로 계속 돌아서 다시 찾는다"""
        bev = self.roads.bev
        if bev is None:
            return self.last_steer, 1.5
        # 차(4)도 도로로 센다 (차는 도로 위에만 있다)
        ix, iy = np.nonzero((bev == 1) | (bev == 4)) if NOROAD_AEB else np.nonzero(bev == 1)
        X = BX0 + ix * 0.25
        Y = BY0 + iy * 0.25
        near = (X > 0.0) & (X < 14.0) & (np.abs(Y) < 12.0)
        if near.sum() < 20:
            steer = self.last_steer if abs(self.last_steer) > 5 else 30.0
            return steer, 1.5
        # 화면 끝에서 도로가 잘려 있으면 그쪽으로 핸들을 끝까지 꺾는다 (급커브 바깥에 있을 때)
        # 너무 오래 꺾어도 못 돌아오면 그만두고 아래 방법으로
        left_cut, right_cut = self.road_cut_at_view_edge(bev)
        lock = (-30.0 if left_cut >= 2 and right_cut == 0 else 30.0 if right_cut >= 2 and left_cut == 0 else None)
        self.lock_t = self.lock_t + self.dt if lock is not None else 0.0
        if lock is not None and self.lock_t < LOCK_TIME:
            return lock, NOROAD_V
        # 가까이 보이는 도로 칸들의 가운데로 간다
        steer, _ = steer_to(max(float(X[near].mean()), 3.0), float(Y[near].mean()))
        return steer, NOROAD_V

    @staticmethod
    def edge_guard(bev, steer, v=0.0):
        """도로 끝 지키기: 내 차 바로 앞 양옆으로 풀까지 몇 m 남았는지 지도에서 바로 재서,
        풀이 차 옆면보다 안쪽으로 들어오면 반대쪽으로 핸들을 꺾는다"""
        iy0 = int(round((0.0 - BY0) / BDY))
        yl = yr = 99.0
        for ix in range(int((2.5 - BX0) / 0.25), int((5.0 - BX0) / 0.25)):
            row = bev[ix]
            right = row[iy0:]
            k = int(np.argmax((right != 1) & (right != 4)))
            if right[k] == 2:
                yr = min(yr, (k - 0.5) * BDY)
            left = row[iy0::-1]
            k = int(np.argmax((left != 1) & (left != 4)))
            if left[k] == 2:
                yl = min(yl, (k - 0.5) * BDY)
        need = CAR_HALF_W + EDGE_GUARD_MARGIN
        gain = EDGE_GUARD_GAIN * min(1.0, 4.0 / max(v, 0.5))     # 빠를 때는 살살
        if yr < need and yl > need + 0.3:
            steer = min(steer, float(np.clip(-gain * (need - yr), -30.0, 0.0)))   # 왼쪽으로
        elif yl < need and yr > need + 0.3:
            steer = max(steer, float(np.clip(gain * (need - yl), 0.0, 30.0)))    # 오른쪽으로
        return steer

    @staticmethod
    def road_cut_at_view_edge(bev, x_max=10.0):
        """가까운 곳(10m 안) 가로줄마다 보이는 범위의 제일 왼쪽/오른쪽 칸이 도로인지 센다.
        반환 (왼쪽에서 잘린 줄 수, 오른쪽에서 잘린 줄 수)"""
        left = right = 0
        for ix in range(int((2.3 - BX0) / 0.25), int((x_max - BX0) / 0.25), 2):
            seen = np.flatnonzero(bev[ix] != 3)
            if len(seen) < 4:
                continue
            if EDGE_GUARD:
                # 화면 끝에 차가 걸려 있어도 그쪽으로 도로가 이어진다
                left += bev[ix, seen[0]] in (1, 4)
                right += bev[ix, seen[-1]] in (1, 4)
            else:
                left += bev[ix, seen[0]] == 1
                right += bev[ix, seen[-1]] == 1
        return int(left), int(right)
