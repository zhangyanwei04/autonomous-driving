"""시뮬레이터 감싸기 (과제 1, 2 의 sdc_wrapper.py 와 같은 역할). 학습/평가에서만 쓰고, 채점 때는 안 쓴다
- 시뮬레이터 정답 정보로 화면 속 차 박스(정답 박스) 계산
- 정답 정보로 운전하는 자동 운전 (학습 데이터 모을 때만 쓴다)
"""
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
A3 = os.path.dirname(HERE)
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.join(A3, 'env'))
sys.path.insert(0, A3)
os.environ.setdefault('SDL_VIDEODRIVER', 'dummy')
os.environ.setdefault('SDL_AUDIODRIVER', 'dummy')

import numpy as np
from assignment3_sim import FinalDrivingEnv, rectangle   # noqa: E402
from src import detector as D                             # noqa: E402
from src.segment import build_lut                         # noqa: E402

_LUTS = {}


def labels(rgb, weather):
    """그림 -> 라벨 (LAB_TOP 줄부터). 0 기타 1 도로 2 풀 3 차선"""
    if weather not in _LUTS:
        _LUTS[weather] = build_lut(weather)
    part = rgb[D.LAB_TOP:]
    idx = ((part[:, :, 0] >> 2).astype(np.int32) << 12) | ((part[:, :, 1] >> 2).astype(np.int32) << 6) \
        | (part[:, :, 2] >> 2).astype(np.int32)
    return _LUTS[weather][idx]


def camera_pose(env):
    x, y = env.car.hull.position
    a = float(env.car.hull.angle)
    f = np.array([-math.sin(a), math.cos(a)])
    r = np.array([math.cos(a), math.sin(a)])
    return np.array([x, y]) + 1.2 * f, f, r


def containment(p, g):
    """후보 박스 p 가 정답 박스 g 안에 얼마나 들어가 있나 (겹친 넓이 / p 넓이)"""
    iw = min(p[2], g[2]) - max(p[0], g[0])
    ih = min(p[3], g[3]) - max(p[1], g[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    return iw * ih / max((p[2] - p[0]) * (p[3] - p[1]), 1e-6)


def gt_objects(env, max_dist=130.0):
    """화면 앞쪽 차들의 정답: 차종, 2D 박스(LAB_TOP 아래로 자름), 뒤쪽 거리, 옆 위치, 보이는 비율"""
    eye, f, r = camera_pose(env)
    objs = []
    for o in env.scenario['obstacles']:
        c = np.array(rectangle(o['x'], o['y'], o['angle'], o['width'], o['length'])) - eye
        X = c @ f
        Y = c @ r
        if X.max() < 0.5 or X.min() > max_dist or np.abs(Y).min() > 60:
            continue
        cls = D.VEHICLE_TYPE_TO_CLASS[o['vehicle_type']]
        box = None
        full = X.min() > 0.6           # 차 전체가 카메라 앞에 있나
        us, vs = [], []
        for z in (0.0, o['height']):
            for xx, yy in zip(np.maximum(X, 0.6), Y):
                u, v = D.project(xx, yy, z)
                us.append(u)
                vs.append(v)
        u0, u1 = max(min(us), 0.0), min(max(us), float(D.W))
        v0, v1 = max(min(vs), float(D.LAB_TOP)), min(max(vs), float(D.H))
        if u1 - u0 > 1 and v1 - v0 > 1:
            box = (u0, v0, u1, v1)
        objs.append(dict(cls=cls, box=box, X=float(X.min()), Y=float(Y.mean()), full=full,
                         width=float(o['width']), length=float(o['length'])))
    # 가려짐 계산: 가까운 차부터 칠하고, 안 가려진 비율 = 보이는 비율
    owner = np.zeros((D.H - D.LAB_TOP, D.W), bool)
    for o in sorted(objs, key=lambda t: t['X']):
        if o['box'] is None:
            o['vis'] = 0.0
            continue
        u0, v0, u1, v1 = [int(round(t)) for t in o['box']]
        reg = owner[v0 - D.LAB_TOP:v1 - D.LAB_TOP, u0:u1]
        o['vis'] = float((~reg).mean()) if reg.size else 0.0
        reg[:] = True
    return objs


class Autopilot:
    """정답(도로 중심선, 장애물 위치)을 보고 운전. 학습 데이터 모을 때만 쓴다"""

    def __init__(self, env, rng, speed=6.5):
        self.env = env
        self.rng = rng
        self.speed = speed
        self.side = 1.0
        self.jitter = 0.0
        self.next_jitter = 0

    def _point(self, s):
        m = self.env.metrics
        L = float(m.starts[-1] + m.lengths[-1])
        s = s % L
        j = int(np.searchsorted(m.starts, s, side='right') - 1)
        frac = (s - m.starts[j]) / m.lengths[j]
        p = m.points[j] + frac * m.vectors[j]
        t = m.vectors[j] / m.lengths[j]
        return p, t, np.array([t[1], -t[0]])

    def act(self, step):
        env = self.env
        m = env.metrics
        pos = np.asarray(env.car.hull.position)
        a = float(env.car.hull.angle)
        f = np.array([-math.sin(a), math.cos(a)])
        r = np.array([math.cos(a), math.sin(a)])
        s, _, _ = m.project(pos)
        hw = env.half_width
        L = float(m.starts[-1] + m.lengths[-1])
        if step >= self.next_jitter:
            self.jitter = float(self.rng.uniform(-0.5, 0.5))
            self.next_jitter = step + int(self.rng.integers(100, 400))
        # 앞 25m 안에 내 차선을 막는 차가 있으면 반대 차선으로
        target = self.side * hw / 2
        for o in env.scenario['obstacles']:
            so, _, _ = m.project(np.array([o['x'], o['y']]))
            ds = (so - s) % L
            if 0 < ds < 25:
                p, t, rn = self._point(so)
                lat = float((np.array([o['x'], o['y']]) - p) @ rn)
                if abs(lat - target) < o['width'] / 2 + 1.6:
                    self.side = -self.side
                    target = self.side * hw / 2
                    break
        p, t, rn = self._point(s + 7.0)
        tgt = p + rn * (target + self.jitter)
        d = tgt - (pos - 1.6 * f)                  # 뒷바퀴 축 기준
        xt, yt = float(d @ f), float(d @ r)
        kappa = 2 * yt / max(xt * xt + yt * yt, 1e-3)
        steer = math.degrees(math.atan(3.24 * kappa)) / math.degrees(0.4) * 30.0
        return [float(np.clip(steer, -30, 30)), self.speed * 3.6]


def make_env(seed, max_steps=15000):
    env = FinalDrivingEnv(max_steps=max_steps)
    rgb, info = env.reset(seed=seed)
    return env, rgb, info

