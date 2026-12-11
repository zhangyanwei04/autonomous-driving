"""물체 검출 (Lecture 7 Object Detection 을 따라서 만든 것)

2단계 검출기 (R-CNN 방식):
  1단계  후보 영역 만들기: 도로/풀/흰선 색이 아닌 픽셀 덩어리를 찾는다.
         땅에 납작하게 붙은 것(출발선 무늬 등)은 높이가 없어서 버린다.
  2단계  후보마다 잘라서 32x32 로 바꾸고 (RoIAlign 처럼), 작은 CNN 으로
         (1) 차종 분류 (2) 박스 위치 보정 을 한다.
  3단계  겹치는 박스는 NMS 로 하나만 남긴다 (IoU 사용).
  4단계  3D 위치: 땅 평면 + 차종 크기로 거리를 계산한다 (Z = f * W / w).
신호등은 색으로 찾고 크기로 거리를 계산한다.

CNN 은 scripts/train.py 로 학습해서 models/날짜_시간.pth 에 저장한다 (제일 최근 것을 쓴다).
채점 서버에 torch 를 깔지 않아도 되게, .pth 를 numpy 로 직접 읽고 계산도 numpy 로 한다.
가중치 파일이 없으면 색으로만 분류한다.
"""
import collections
import math
import os
import pickle
import zipfile
import numpy as np
from .camera import W, H, FOCAL, CAM_H, PITCH, LAB_TOP, GROUND_X, GROUND_K, ground_x_at, project  # noqa: F401
from .segment import WEATHERS, WEATHER_NAMES, saturate

# ---------- 차종 (0번은 배경) ----------
# 이름, 폭, 길이, 높이 (기준 크기 x 1.05), 오토바이인지
CLASSES = [
    ('background', 0.0, 0.0, 0.0, False),
    ('delivery_bike', 0.79, 2.0, 1.42, True),
    ('sport_bike', 0.84, 2.21, 1.21, True),
    ('sedan', 1.89, 4.62, 1.52, False),
    ('suv', 2.05, 4.83, 1.89, False),
    ('cargo_truck', 2.47, 7.14, 3.26, False),
    ('tour_bus', 2.63, 9.45, 3.36, False),
    ('container', 2.63, 12.6, 3.99, False),
]
NUM_CLASSES = len(CLASSES)
VEHICLE_TYPE_TO_CLASS = {'delivery_motorcycle': 1, 'sport_motorcycle': 2, 'sedan': 3, 'suv': 4,
                         'cargo_truck': 5, 'tour_bus': 6, 'container_trailer': 7}
# 색으로만 분류할 때 쓰는 차 몸통 색
CLASS_COLORS = [None, (60, 170, 110), (220, 60, 45), (65, 125, 195), (205, 210, 220),
                (225, 160, 55), (60, 155, 185), (185, 85, 55)]

# 오토바이는 바퀴가 몸통 가운데 한 줄에 있어서, 땅에 닿은 점 = 몸통 가운데
BIKE_CENTER = os.environ.get('A3_BIKE_CENTER', '1') == '1'
FAST_CONV = os.environ.get('A3_FAST_CONV', '1') == '1'        # 같은 합성곱을 im2col + 행렬 곱으로 (결과 같음, 더 빠름)
NIGHT_SIZE = os.environ.get('A3_NIGHT_SIZE', '1') == '1'      # 밤에 땅 거리가 크기 거리보다 많이 멀면 크기 거리 쓰기
NIGHT_RATIO = float(os.environ.get('A3_NIGHT_RATIO', '1.3'))
CROP = 32          # CNN 입력 크기
CONTEXT = 0.12     # 박스 주변도 조금 같이 자른다
NUM_GEO = 6 + 4    # 박스 모양/거리 특징 6개 + 날씨 4개
MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'models')


def latest_model():
    """models/ 에서 제일 최근 .pth (파일 이름이 시간이라서 이름순 = 시간순)"""
    names = sorted(n for n in os.listdir(MODELS_DIR) if n.endswith('.pth')) if os.path.isdir(MODELS_DIR) else []
    return os.path.join(MODELS_DIR, names[-1]) if names else ''


# =====================================================================
# .pth 읽기 (torch 없이)
# .pth 는 사실 zip 파일이다: data.pkl (텐서 모양) + data/0, data/1 ... (숫자)
# pickle 을 풀 때 torch 대신 numpy 배열이 되게 바꾼다
# =====================================================================
_DTYPES = {'FloatStorage': np.float32, 'DoubleStorage': np.float64, 'HalfStorage': np.float16,
           'LongStorage': np.int64, 'IntStorage': np.int32, 'ByteStorage': np.uint8, 'BoolStorage': np.bool_}


def _rebuild_tensor(storage, offset, size, stride, *args):
    itemsize = storage.dtype.itemsize
    if len(size) == 0:
        return storage[offset].copy()
    return np.lib.stride_tricks.as_strided(storage[offset:], shape=tuple(size),
                                           strides=tuple(s * itemsize for s in stride)).copy()


def load_pth(path):
    """torch.save 로 저장한 .pth 를 numpy 로 읽는다 (텐서는 numpy 배열이 된다)"""
    with zipfile.ZipFile(path) as zf:
        pkl = [n for n in zf.namelist() if n.endswith('data.pkl')][0]
        prefix = pkl[:-len('data.pkl')]

        class Unpickler(pickle.Unpickler):
            def find_class(self, module, name):
                if module == 'torch._utils' and name == '_rebuild_tensor_v2':
                    return _rebuild_tensor
                if module == 'torch' and name in _DTYPES:
                    return name                       # 저장 종류 이름만 기억
                if module == 'collections' and name == 'OrderedDict':
                    return collections.OrderedDict
                raise pickle.UnpicklingError(f'모르는 객체: {module}.{name}')

            def persistent_load(self, pid):
                _, storage_type, key, _, numel = pid  # ('storage', 종류, 번호, 장치, 개수)
                raw = zf.read(f'{prefix}data/{key}')
                return np.frombuffer(raw, dtype=_DTYPES[storage_type], count=numel)

        with zf.open(pkl) as f:
            return dict(Unpickler(f).load())


# =====================================================================
# 박스 도구: IoU, NMS
# =====================================================================
def iou(a, b):
    """박스 (u0, v0, u1, v1) 두 개의 IoU = 겹친 넓이 / 합친 넓이"""
    iw = min(a[2], b[2]) - max(a[0], b[0])
    ih = min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (area_a + area_b - inter)


def nms(dets, thr=0.5):
    """점수 높은 것부터 남기고, 그것과 많이 겹치는(IoU > thr) 박스는 지운다"""
    dets = sorted(dets, key=lambda d: -d['score'])
    keep = []
    for d in dets:
        if all(iou(d['box'], k['box']) <= thr for k in keep):
            keep.append(d)
    return keep


def box_deltas(p, g):
    """박스 보정 목표값 (dx, dy, dw, dh): 후보 박스 p 를 정답 박스 g 로 바꾸는 양"""
    pw, ph = p[2] - p[0], p[3] - p[1]
    gw, gh = g[2] - g[0], g[3] - g[1]
    pcx, pcy = p[0] + pw / 2, p[1] + ph / 2
    gcx, gcy = g[0] + gw / 2, g[1] + gh / 2
    return np.array([(gcx - pcx) / pw, (gcy - pcy) / ph, math.log(gw / pw), math.log(gh / ph)], np.float32)


def apply_deltas(p, d):
    """박스 보정 값 d 를 후보 박스 p 에 적용"""
    pw, ph = p[2] - p[0], p[3] - p[1]
    cx = p[0] + pw / 2 + d[0] * pw
    cy = p[1] + ph / 2 + d[1] * ph
    w = pw * math.exp(float(np.clip(d[2], -1.0, 1.0)))
    h = ph * math.exp(float(np.clip(d[3], -1.0, 1.0)))
    return (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)


# =====================================================================
# 1단계: 후보 영역 만들기
# =====================================================================
def make_proposals(lab):
    """lab: LAB_TOP 줄부터의 라벨 (0 기타, 1 도로, 2 풀, 3 흰선)
    반환: 후보 리스트 dict(box, area, cols, bots)
    덩어리 바로 밑이 도로인 것만 남긴다 (도로 위에 서 있는 물체)"""
    nrow = lab.shape[0]
    other = lab == 0
    # 밤에는 밝은 회색 차가 흰 차선과 색이 같다.
    # 차선은 폭이 0.3m 라서, 흰색이 0.6m 보다 넓게 이어지면 물체 후보로 본다
    mark = lab == 3
    edge = np.diff(np.pad(mark, ((0, 0), (1, 1))).astype(np.int8), axis=1)
    rs, cs = np.nonzero(edge == 1)
    _, ce = np.nonzero(edge == -1)
    if len(rs):
        thr = np.maximum(3.0, 0.6 / GROUND_K[np.minimum(rs + LAB_TOP, H - 1)])
        for r, a, b in zip(rs[ce - cs > thr], cs[ce - cs > thr], ce[ce - cs > thr]):
            other[r, a:b] = True
    core = np.zeros_like(other)
    # 잡음 줄이기: 위아래좌우 4칸 중 3칸 이상이 '기타'인 픽셀만 남긴다
    nb = (other[:-2, 1:-1].astype(np.int8) + other[2:, 1:-1] + other[1:-1, :-2] + other[1:-1, 2:])
    core[1:-1, 1:-1] = other[1:-1, 1:-1] & (nb >= 3)
    # 열마다 세로로 이어진 구간 찾기
    pad = np.zeros((1, core.shape[1]), bool)
    starts = core & ~np.vstack([pad, core[:-1]])
    ends = core & ~np.vstack([core[1:], pad])
    cs, rs = np.nonzero(starts.T)
    _, re_ = np.nonzero(ends.T)
    runs = list(zip(cs.tolist(), rs.tolist(), re_.tolist()))
    if not runs:
        return []
    # 옆 열과 세로로 겹치는 구간끼리 묶기 (union-find)
    parent = list(range(len(runs)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    by_col = {}
    for i, (c, a, b) in enumerate(runs):
        by_col.setdefault(c, []).append(i)
    for c, ids in by_col.items():
        # 같은 열에서 위아래로 조금 떨어진 조각도 같은 물체로 본다
        for i, j in zip(ids[:-1], ids[1:]):
            if runs[j][1] - runs[i][2] <= 4:
                parent[find(i)] = find(j)
        for dc in (1, 2):
            nxt = by_col.get(c + dc)
            if not nxt:
                continue
            for i in ids:
                for j in nxt:
                    if runs[i][1] <= runs[j][2] + 1 and runs[j][1] <= runs[i][2] + 1:
                        parent[find(i)] = find(j)
    blobs = {}
    for i in range(len(runs)):
        blobs.setdefault(find(i), []).append(runs[i])

    props = []
    for items in blobs.values():
        bottom = {}
        top = {}
        for c, a, b in items:
            bottom[c] = max(bottom.get(c, -1), b)
            top[c] = min(top.get(c, 999), a)
        cols = np.array(sorted(bottom))
        if len(cols) < 3:
            continue
        bots = np.array([bottom[c] for c in cols])
        tops = np.array([top[c] for c in cols])
        # 바퀴 사이로 보이는 도로 때문에 들쭉날쭉한 바닥 줄을 메운다
        x_near = GROUND_X[min(int(bots.max()) + LAB_TOP, H - 1)]
        k = int(np.clip(0.95 * FOCAL / max(x_near, 1.0), 1, 40))
        padded = np.pad(bots, k, mode='edge')
        closed = np.lib.stride_tricks.sliding_window_view(padded, 2 * k + 1).max(1)
        # 바닥 줄이 크게 튀는 곳에서 자른다 (가까운 차와 먼 차가 붙어 보일 때)
        cut = [0]
        for k in range(1, len(cols)):
            jump = abs(int(closed[k]) - int(closed[k - 1]))
            if cols[k] - cols[k - 1] > 2 or jump > max(3, 0.18 * (closed[k] + closed[k - 1]) / 2 - 2):
                cut.append(k)
        cut.append(len(cols))
        for a, b in zip(cut[:-1], cut[1:]):
            if b - a < 3:
                continue
            cc, bb, tt = cols[a:b], bots[a:b], tops[a:b]
            # 바닥 바로 밑이 도로여야 한다 = 도로 위에 서 있는 물체
            below = np.minimum(bb + 2, nrow - 1)
            under = lab[below, cc]
            on_road = ((under == 1) | (under == 3)) | (bb + 2 >= nrow)
            if on_road.mean() < 0.5:
                continue
            area = int((bb - tt + 1).sum())
            if area < 10:
                continue
            v0 = int(tt.min()) + LAB_TOP
            v1 = int(bb.max()) + LAB_TOP + 1
            # 납작한 것 거르기: 진짜 차는 땅에서 높이 솟아 있다
            x_bot = GROUND_X[v1 - 1]
            x_top = GROUND_X[v0] if v0 >= LAB_TOP + 1 else 1e3
            if v0 > LAB_TOP + 1 and x_top < 1.5 * x_bot + 0.5:
                continue
            # 땅에 닿은 열 (바퀴 등)
            touch = bb >= closed[a:b] - max(1, int(0.08 * (closed[a:b].max() + LAB_TOP - 90)))
            if touch.sum() < 2:
                touch = bb >= bb.max() - 1
            props.append(dict(box=(float(cc[0]), float(v0), float(cc[-1] + 1), float(v1)),
                              area=area, cols=cc[touch], bots=bb[touch] + LAB_TOP))
    return props


# =====================================================================
# 2단계: 자르기 (RoIAlign) + 작은 CNN
# =====================================================================
def roi_align(img, boxes, size=CROP, context=CONTEXT):
    """img (H, W, 3), boxes (N, 4) -> (N, 32, 32, 3). 양선형 보간으로 뽑는다"""
    boxes = np.asarray(boxes, np.float32).reshape(-1, 4)
    n = len(boxes)
    if n == 0:
        return np.zeros((0, size, size, 3), np.float32)
    bw = boxes[:, 2] - boxes[:, 0]
    bh = boxes[:, 3] - boxes[:, 1]
    u0 = boxes[:, 0] - context * bw
    v0 = boxes[:, 1] - context * bh
    sw = bw * (1 + 2 * context) / size
    sh = bh * (1 + 2 * context) / size
    g = np.arange(size, dtype=np.float32) + 0.5
    us = u0[:, None] + g[None, :] * sw[:, None] - 0.5      # 픽셀 가운데 좌표로
    vs = v0[:, None] + g[None, :] * sh[:, None] - 0.5
    us = np.clip(us, 0, img.shape[1] - 1.001)
    vs = np.clip(vs, 0, img.shape[0] - 1.001)
    ui = np.floor(us).astype(np.int32)
    vi = np.floor(vs).astype(np.int32)
    fu = (us - ui)[:, None, :, None]
    fv = (vs - vi)[:, :, None, None]
    a = img[vi[:, :, None], ui[:, None, :]]
    b = img[vi[:, :, None], ui[:, None, :] + 1]
    c = img[vi[:, :, None] + 1, ui[:, None, :]]
    d = img[vi[:, :, None] + 1, ui[:, None, :] + 1]
    return (a * (1 - fu) + b * fu) * (1 - fv) + (c * (1 - fu) + d * fu) * fv


def normalize_crops(crops):
    """밝기만 맞춘다 (밤/낮 차이 줄이기)"""
    m = crops.mean(axis=(1, 2, 3), keepdims=True)
    s = crops.std(axis=(1, 2, 3), keepdims=True)
    x = (crops - m) / (s + 8.0)
    return x.transpose(0, 3, 1, 2).astype(np.float32)        # (N, 3, 32, 32)


def geo_features(box, weather):
    """박스 크기/위치 특징 + 날씨 one-hot"""
    u0, v0, u1, v1 = box
    w = max(u1 - u0, 1.0)
    h = max(v1 - v0, 1.0)
    xb = min(ground_x_at(v1), 80.0)
    f = [math.log(w / 20.0), math.log(h / 20.0), math.log(max(xb, 1.0) / 15.0),
         math.log(h / w), 1.0 if v1 >= H - 1 else 0.0, 1.0 if v0 <= LAB_TOP + 1 else 0.0]
    oh = [1.0 if weather == n else 0.0 for n in WEATHER_NAMES]
    return np.array(f + oh, np.float32)


def conv3x3(x, w, b):
    """3x3 합성곱 (padding 1). x (N, C, H, W), w (O, C, 3, 3)"""
    xp = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)))
    win = np.lib.stride_tricks.sliding_window_view(xp, (3, 3), axis=(2, 3))   # (N, C, H, W, 3, 3)
    out = np.tensordot(win, w, axes=([1, 4, 5], [1, 2, 3]))                   # (N, H, W, O)
    return out.transpose(0, 3, 1, 2) + b[None, :, None, None]


def maxpool2(x):
    """2x2 최대 풀링"""
    n, c, h, w = x.shape
    return x.reshape(n, c, h // 2, 2, w // 2, 2).max(axis=(3, 5))


def conv3x3_last(x, w2, b):
    """같은 3x3 합성곱을 빠르게: x 는 (N, H, W, C) (채널을 맨 뒤에 둔다).
    9 칸을 옆으로 이어 붙여 (N*H*W, 9C) 행렬을 만들고 행렬 곱 한 번으로 계산한다 (im2col).
    w2 = 가중치를 (9C, O) 로 펴 둔 것"""
    n, h, w, c = x.shape
    xp = np.pad(x, ((0, 0), (1, 1), (1, 1), (0, 0)))
    cols = np.concatenate([xp[:, i:i + h, j:j + w, :] for i in range(3) for j in range(3)], axis=3)
    out = cols.reshape(n * h * w, 9 * c) @ w2 + b
    return out.reshape(n, h, w, -1)


def maxpool2_last(x):
    """2x2 최대 풀링 (채널이 맨 뒤)"""
    n, h, w, c = x.shape
    return x.reshape(n, h // 2, 2, w // 2, 2, c).max(axis=(2, 4))


class TinyCNN:
    """conv(3->16) pool conv(16->32) pool conv(32->64) pool -> FC -> 분류 / 박스 보정
    torch 로 학습한 가중치를 numpy 로 계산한다"""

    def __init__(self, path):
        payload = load_pth(path)
        weights = payload.get('state_dict', payload)      # 과제 2 형식이면 그 안의 state_dict
        self.p = {k: np.array(v, np.float32) for k, v in weights.items()}
        for v in self.p.values():
            # 학습하다 0 에 아주 가까워진 가중치 (1e-38 아래 '비정규 수') 는 CPU 가 아주 느리게 계산한다
            # 결과에는 전혀 영향이 없으니 0 으로 바꾼다
            v[np.abs(v) < 1e-20] = 0.0
        self.path = path
        # 빠른 계산용: 합성곱 가중치 (O, C, 3, 3) -> (3, 3, C, O) -> (9C, O)
        self.w2 = {k: np.ascontiguousarray(self.p[k + '.weight'].transpose(2, 3, 1, 0).reshape(-1, self.p[k + '.weight'].shape[0]))
                   for k in ('c1', 'c2', 'c3')}

    def forward(self, x, geo):
        p = self.p
        if FAST_CONV:
            x = np.ascontiguousarray(x.transpose(0, 2, 3, 1))           # (N, C, H, W) -> (N, H, W, C)
            for k in ('c1', 'c2', 'c3'):
                x = maxpool2_last(np.maximum(conv3x3_last(x, self.w2[k], p[k + '.bias']), 0))
            x = x.transpose(0, 3, 1, 2)                                 # 학습 때와 같은 순서로 펴기
        else:
            x = maxpool2(np.maximum(conv3x3(x, p['c1.weight'], p['c1.bias']), 0))
            x = maxpool2(np.maximum(conv3x3(x, p['c2.weight'], p['c2.bias']), 0))
            x = maxpool2(np.maximum(conv3x3(x, p['c3.weight'], p['c3.bias']), 0))
        f = np.concatenate([x.reshape(len(x), -1), geo], 1)
        f = np.maximum(f @ p['fc.weight'].T + p['fc.bias'], 0)
        logits = f @ p['cls.weight'].T + p['cls.bias']
        deltas = f @ p['box.weight'].T + p['box.bias']
        e = np.exp(logits - logits.max(1, keepdims=True))
        return e / e.sum(1, keepdims=True), deltas


# =====================================================================
# 검출기 전체
# =====================================================================
class ObjectDetector:
    def __init__(self, weights=None):
        if weights is None:
            weights = latest_model()
        self.cnn = TinyCNN(weights) if weights and os.path.exists(weights) else None
        self.weather = 'clear'
        self.chroma = None

    def set_weather(self, name):
        self.weather = name
        w = WEATHERS[name]
        ch = []
        for col in CLASS_COLORS[1:]:
            c = saturate(col, w['sat']) * np.array(w['amb'])
            ch.append(c / (c.sum() + 1e-6))
        self.chroma = np.array(ch)

    # ----- 색으로만 분류 (CNN 가중치가 없을 때) -----
    def color_classify(self, rgb, p):
        u0, v0, u1, v1 = [int(round(t)) for t in p['box']]
        patch = rgb[v0:v1, u0:u1].reshape(-1, 3).astype(np.float32)
        tot = patch.sum(1)
        good = patch[(tot > 0.6 * np.percentile(tot, 90))]
        m = np.median(good if len(good) >= 4 else patch, axis=0)
        chroma = m / (m.sum() + 1e-6)
        dist = np.abs(self.chroma - chroma).sum(1)
        width_m = (u1 - u0) * ground_x_at(v1) / FOCAL
        if width_m < 1.3:
            dist[2:] += 1.0
        else:
            dist[:2] += 1.0
        if width_m < 2.0:
            dist[4:] += 1.0
        probs = np.zeros(NUM_CLASSES, np.float32)
        probs[1 + int(np.argmin(dist))] = 1.0
        return probs

    def detect(self, rgb, lab, use_cnn=True):
        """rgb 전체 그림, lab 은 LAB_TOP 줄부터. 반환: 검출 리스트"""
        props = make_proposals(lab)
        if not props:
            return []
        boxes = np.array([p['box'] for p in props], np.float32)
        if self.cnn is not None and use_cnn:
            img = rgb.astype(np.float32)
            crops = normalize_crops(roi_align(img, boxes))
            geo = np.stack([geo_features(p['box'], self.weather) for p in props])
            probs, deltas = self.cnn.forward(crops, geo)
        else:
            probs = np.stack([self.color_classify(rgb, p) for p in props])
            deltas = np.zeros((len(props), 4), np.float32)
        dets = []
        for p, pr, dl in zip(props, probs, deltas):
            score = 1.0 - float(pr[0])            # 배경이 아닐 확률
            if score < 0.5:
                continue
            box = apply_deltas(p['box'], dl)
            box = (max(box[0], 0.0), max(box[1], float(LAB_TOP)), min(box[2], float(W)), min(box[3], float(H)))
            cls = int(np.argmax(pr[1:])) + 1
            det = dict(box=box, raw_box=p['box'], probs=pr, cls=cls, score=score, cols=p['cols'], bots=p['bots'])
            self.localize(det)
            dets.append(det)
        return nms(dets, 0.5)

    # ----- 4단계: 3D 위치 (땅 평면 + 차종 크기) -----
    def localize(self, det):
        u0, v0, u1, v1 = det['box']
        _, cw, cl, ch, bike = CLASSES[det['cls']]
        x_ground = ground_x_at(v1)                     # 박스 바닥이 땅에 닿는 곳 = 뒤 범퍼 근처
        w_px = max(u1 - u0, 1.0)
        x_size = FOCAL * cw / w_px                     # Z = f * W / w (크기로 거리)
        night_fix = False
        if v1 >= H - 1.5:
            x = min(x_ground, x_size)                  # 바닥이 화면 밖이면 땅 거리는 못 믿는다
        elif NIGHT_SIZE and self.weather == 'night' and x_ground > NIGHT_RATIO * x_size:
            # 밤에는 차 아래쪽(바퀴, 그림자)이 어두워서 도로 색으로 나눠질 때가 있다
            # -> 박스 바닥이 실제보다 위라서 땅 거리가 너무 멀게 나온다 -> 크기로 잰 거리를 쓴다
            x = x_size
            night_fix = True
        else:
            x = x_ground
        det['X'] = float(x)                            # 차 뒤 끝까지 앞 거리 (m)
        # 옆 위치: 열마다 땅에 닿은 점을 땅 위로 내려서 왼쪽/오른쪽 끝을 잰다
        bots = np.minimum(det['bots'], H - 1)
        gy = (det['cols'] + 0.5 - 160.0) * GROUND_K[bots]
        if night_fix:
            gy = (det['cols'] + 0.5 - 160.0) * x / FOCAL     # 바닥 점을 못 믿으니 고친 거리로 잰다
        y0, y1 = float(gy.min()), float(gy.max())
        # 보이는 쪽 바퀴만 닿았을 수 있다 -> 차 폭만큼 카메라에서 먼 쪽으로 넓힌다
        if bike and BIKE_CENTER:
            # 오토바이: 제일 가까운 바닥 점 = 몸통 가운데 -> 양쪽으로 폭의 반씩
            yc = float(gy[int(np.argmax(bots))])
            y0, y1 = yc - cw / 2, yc + cw / 2
        elif y0 > 0:          # 오른쪽 차: 왼쪽 옆면이 보임 -> 오른쪽으로
            y1 = max(y1, y0 + cw)
        elif y1 < 0:          # 왼쪽 차: 오른쪽 옆면이 보임 -> 왼쪽으로
            y0 = min(y0, y1 - cw)
        else:                 # 바로 앞: 뒷면이 보임 -> 양쪽으로
            yc = 0.5 * (y0 + y1)
            y0, y1 = min(y0, yc - cw / 2), max(y1, yc + cw / 2)
        det['Y0'] = y0                                 # 왼쪽 끝 (m)
        det['Y1'] = y1                                 # 오른쪽 끝 (m)
        det['Yc'] = 0.5 * (y0 + y1)
        det['L'] = cl
        det['W'] = cw
        det['bike'] = bike


# =====================================================================
# 신호등 찾기 (스스로 빛나는 빨강/초록 판이라서 날씨와 상관없이 색이 같다)
# =====================================================================
SIGNAL_W, SIGNAL_H = 1.4, 1.0      # 신호 판 크기 (m)
SIGNAL_Z = 2.97                    # 판 가운데 높이 (m)


def detect_signal(rgb):
    """지평선 위쪽에서 아주 진한 빨강/초록 덩어리를 찾는다. 반환 dict(state, X, Y, box) 또는 None"""
    top = rgb[:LAB_TOP].astype(np.int16)
    r, g, b = top[:, :, 0], top[:, :, 1], top[:, :, 2]
    red = (r >= 170) & (g <= 75) & (b <= 75) & (r - g >= 130)
    green = (g >= 170) & (r <= 90) & (b <= 120) & (g - r >= 110)
    best = None
    for state, m in (('red', red), ('green', green)):
        if m.sum() < 2:
            continue
        vs, us = np.nonzero(m)
        # 제일 큰 덩어리 하나만 (가까운 픽셀끼리 묶기)
        order = np.argsort(us)
        us, vs = us[order], vs[order]
        groups = np.split(np.arange(len(us)), np.flatnonzero(np.diff(us) > 2) + 1)
        for gidx in groups:
            if len(gidx) < 2:
                continue
            gu, gv = us[gidx], vs[gidx]
            box = (float(gu.min()), float(gv.min()), float(gu.max() + 1), float(gv.max() + 1))
            w_px = box[2] - box[0]
            h_px = box[3] - box[1]
            # 크기로 거리: 폭 1.4m, 높이 1.0m
            x_w = FOCAL * SIGNAL_W / w_px
            x_h = FOCAL * SIGNAL_H / h_px
            # 높이(2.97m)를 아니까 올려다보는 각도로도 거리를 계산한다
            vc = 0.5 * (box[1] + box[3])
            ang = -(PITCH + math.atan((vc - 90.0) / FOCAL))   # 수평보다 위로 몇 rad
            x_a = (SIGNAL_Z - CAM_H) / math.tan(ang) if ang > 0.01 else 80.0
            x = float(np.median([x_w, x_h, x_a]))
            uc = 0.5 * (box[0] + box[2])
            y = (uc - 160.0) * x / FOCAL
            cand = dict(state=state, X=x, Y=y, box=box, n=len(gidx))
            if best is None or cand['n'] > best['n']:
                best = cand
    return best
