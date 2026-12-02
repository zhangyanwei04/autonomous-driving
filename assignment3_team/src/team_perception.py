"""팀원이 만든 인식 모델을 우리 주행 코드에 붙인다 (perception 폴더 + models 폴더의 .onnx)

모델 3개: 차선 분할, 차량·신호등 검출 (YOLO), 차선 메모리 (도로 모양)
이 파일은 모델 결과를 우리 코드가 쓰는 모양으로 바꿔 준다.
  도로 중앙선   -> road.py 의 도로 dict
  차량 박스     -> detector.py 의 검출 dict (거리, 옆 위치)
  신호등 박스   -> 신호 dict (빨강/초록, 거리)
좌표: 모델은 차 가운데 기준 (x 오른쪽, y 앞), 우리 코드는 카메라 기준 (X 앞, Y 오른쪽).
      카메라는 차 가운데보다 1.2m 앞에 있다.
정지선은 모델에 없어서 원래 코드(road.py)로 찾는다.
"""
import math
import os
import numpy as np
from .camera import W, H, FOCAL, CAM_H, PITCH, HORIZON, BX0, BDX, BY0, BDY, BNX, BNY, BEV_IDX
from .road import make_road, to_frenet, from_frenet, USE_MEMORY
from .detector import NUM_CLASSES, nms

CAM_FROM_HULL = 1.2       # 카메라는 차 가운데보다 1.2m 앞
# 몇 프레임마다 모델을 돌릴지. 모델은 10~25Hz 로 넣게 만들어져 있어서 2 (= 25Hz)
EVERY = int(os.environ.get('A3_PERC_EVERY', '2'))
NAME_TO_CLS = {'delivery_motorcycle': 1, 'sport_motorcycle': 2, 'sedan': 3, 'suv': 4,
               'cargo_truck': 5, 'tour_bus': 6, 'container_trailer': 7}
SIGNAL_W, SIGNAL_H, SIGNAL_Z = 1.4, 1.0, 2.97   # 신호 판 크기와 높이 (m, detector.py 와 같다)
EXTEND = 20.0             # 모델 도로는 차 앞 30m 까지라서 그 뒤는 마지막 방향으로 곧게 늘인다 (m)
NEAR_BLIND = 6.0          # 카메라는 차 바로 앞과 옆을 못 본다. 이 거리 안의 '안 보이는 칸'은 도로가 이어진다고 본다 (m)
KAPPA_FROM = 3.0          # 차 옆과 뒤는 모델 곡률이 흔들려서 앞 3m 의 곡률로 채운다 (m)
KAPPA_SIGMA = 2.0         # 곡률을 이 길이(m) 정도로 부드럽게 한다


def seen_distance(road, s_car, bev):
    """도로 가운데를 따라가면서 도로가 어디까지 보이는지 (m).
    보이는 칸에서 풀이 나오거나, 가깝지 않은 곳에서 화면 밖으로 나가면 거기까지"""
    s = s_car + np.arange(3.0, 50.0, 0.5)
    s = s[s <= road['S'][-1]]
    if len(s) == 0:
        return 0.0
    X, Y = from_frenet(road, s, 0.0)
    ix = np.round((X - BX0) / BDX).astype(int)
    iy = np.round((Y - BY0) / BDY).astype(int)
    ok = (ix >= 0) & (ix < BNX) & (iy >= 0) & (iy < BNY)
    seen = np.zeros(len(s), bool)                 # 카메라에 보이는 칸인가
    lab = np.full(len(s), 3, np.uint8)
    seen[ok] = BEV_IDX[ix[ok], iy[ok]] >= 0
    lab[ok] = bev[ix[ok], iy[ok]]
    stop = (seen & (lab == 2)) | (~seen & (X >= NEAR_BLIND))
    k = int(np.argmax(stop)) if stop.any() else len(s)
    return float(s[k - 1] - s_car) if k > 0 else 2.0


def smooth_kappa(road, s_car):
    """차 옆과 뒤의 흔들리는 곡률은 앞 3m 의 값으로 바꾸고, 가우시안으로 부드럽게 한다"""
    S, k = road['S'], road['kappa'].copy()
    k[S < s_car + KAPPA_FROM] = np.interp(s_car + KAPPA_FROM, S, k)
    n = int(round(3 * KAPPA_SIGMA / 0.5))
    g = np.exp(-0.5 * (np.arange(-n, n + 1) * 0.5 / KAPPA_SIGMA) ** 2)
    g /= g.sum()
    road['kappa'] = np.convolve(np.pad(k, n, mode='edge'), g, mode='valid')


class TeamPerception:
    def __init__(self):
        from perception import Perception                 # 팀원 코드 (고치지 않는다)
        from perception.models import relative_motion
        self.perc = Perception()
        self.perc.reset()
        self.motion = relative_motion
        self.n = 0
        self.centre = None        # 마지막 중앙선 (차 가운데 기준 x 오른쪽, y 앞)
        self.hw = 4.3             # 도로 반폭 (m)
        self.dets = []
        self.light = None
        self.prev = None          # 지난 프레임 (속도 km/h, 조향 도, 시간)
        self.kappa = None         # 모델을 돌린 프레임에서 다듬은 곡률
        self.fresh = False        # 이번 프레임에 모델을 돌렸나

    def update(self, rgb, lab, speed_kmh, steering_deg, t, v, dt, roads, detector):
        """반환: (도로 dict 또는 None, 이번에 새로 찾은 차들, 지금 쓸 차들, 신호)"""
        new = []
        self.fresh = self.n % EVERY == 0 or self.centre is None
        if self.fresh:
            out = self.perc(rgb, speed_kmh, steering_deg, t)
            self.centre = np.asarray(out['road']['lines'][1], float)
            self.hw = float(np.clip(out['road']['hw'], 3.0, 5.5))
            new = self.vehicles(out['boxes'], detector)
            self.dets = new
            self.light = self.signal(out['boxes'])
        elif self.prev is not None:
            # 모델을 안 돌린 프레임: 지난 결과를 내 차가 움직인 만큼 옮겨서 쓴다
            cx, cy, th = self.motion(self.prev[0], speed_kmh, self.prev[1], steering_deg, t - self.prev[2])
            d = self.centre - np.array([cx, cy])
            c, s = math.cos(th), math.sin(th)
            self.centre = np.stack([d[:, 0] * c - d[:, 1] * s, d[:, 0] * s + d[:, 1] * c], 1)
            self.dets = [dict(e, X=e['X'] - cy) for e in self.dets]
            if self.light:
                self.light = dict(self.light, X=self.light['X'] - cy)
        self.n += 1
        self.prev = (speed_kmh, steering_deg, t)
        road = self.road(roads, lab, v, steering_deg, dt)
        return road, new, self.dets, self.light

    def road(self, roads, lab, v, steering_deg, dt):
        """중앙선 -> 우리 도로 dict. 위에서 본 지도(풀, 도로)는 원래 코드로 만든다 (도로 끝 지키기 등에 쓴다)"""
        bev = roads.make_bev(lab)
        roads.bev = bev
        if USE_MEMORY:
            roads.memory.move(v, steering_deg, dt)
            roads.bev = roads.memory.fuse(bev)
        P = np.stack([self.centre[:, 1] - CAM_FROM_HULL, self.centre[:, 0]], 1)   # 카메라 기준 (앞 X, 오른쪽 Y)
        step = P[-1] - P[-2]
        step = step / (np.hypot(*step) + 1e-9) * 0.5
        extra = P[-1] + step * np.arange(1, int(EXTEND / 0.5) + 1)[:, None]
        road = make_road(np.vstack([P, extra]), 0.0)
        s_car, _ = to_frenet(road, 0.0, 0.0)
        if self.fresh or self.kappa is None or len(self.kappa) != len(road['S']):
            smooth_kappa(road, s_car)
            self.kappa = road['kappa'].copy()
        else:
            # 옮겨 쓰는 프레임: 점들이 통째로 움직였을 뿐이라 같은 S 에서 곡률도 같다.
            # 다시 다듬으면 차 근처의 흔들리는 곡률을 다른 곳에서 집어서 속도 제한이 프레임마다 달라진다
            road['kappa'] = self.kappa.copy()
        road['data_end'] = seen_distance(road, s_car, bev)
        roads.road = road
        roads.width_est = 2.0 * self.hw
        roads.lost = 0
        return road

    @staticmethod
    def vehicles(boxes, detector):
        """차량 박스 -> 검출 dict. 거리와 옆 위치는 원래 코드(detector.localize)로 잰다"""
        dets = []
        for b in boxes:
            k = NAME_TO_CLS.get(b['name'])
            if k is None:
                continue
            u0, v0, u1, v1 = (float(c) for c in b['xyxy'])
            if v1 <= HORIZON + 1.0:
                continue                              # 바닥이 지평선 위 -> 땅에 닿은 곳을 못 잰다
            score = float(b['confidence'])
            probs = np.zeros(NUM_CLASSES, np.float32)
            probs[0] = 1.0 - score
            probs[k] = score
            c0 = int(np.clip(math.floor(u0), 0, W - 1))
            c1 = int(np.clip(math.ceil(u1), c0 + 1, W))
            cols = np.arange(c0, c1)
            bots = np.full(len(cols), int(np.clip(math.ceil(v1) - 1, 0, H - 1)))   # 박스 바닥 = 바퀴가 땅에 닿은 줄
            det = dict(box=(u0, v0, u1, v1), raw_box=(u0, v0, u1, v1), probs=probs, cls=k, score=score,
                       cols=cols, bots=bots)
            detector.localize(det)
            dets.append(det)
        return nms(dets, 0.5)                         # 같은 차에 다른 차종 박스가 겹치면 하나만

    @staticmethod
    def signal(boxes):
        """신호등 박스 중 점수가 제일 높은 것 -> dict(state, X, Y, box). 거리는 판 크기와 높이로 잰다"""
        best = None
        for b in boxes:
            if b['name'] not in ('traffic_light_red', 'traffic_light_green'):
                continue
            u0, v0, u1, v1 = (float(c) for c in b['xyxy'])
            x_w = FOCAL * SIGNAL_W / max(u1 - u0, 1.0)
            x_h = FOCAL * SIGNAL_H / max(v1 - v0, 1.0)
            ang = -(PITCH + math.atan((0.5 * (v0 + v1) - 90.0) / FOCAL))   # 수평보다 위로 몇 rad
            x_a = (SIGNAL_Z - CAM_H) / math.tan(ang) if ang > 0.01 else 80.0
            x = float(np.median([x_w, x_h, x_a]))
            cand = dict(state='red' if b['name'].endswith('red') else 'green', X=x,
                        Y=(0.5 * (u0 + u1) - 160.0) * x / FOCAL, box=(u0, v0, u1, v1), score=float(b['confidence']))
            if best is None or cand['score'] > best['score']:
                best = cand
        return best
