"""색으로 픽셀 나누기 (색표로 간단하게 한 semantic segmentation)
라벨: 0 = 기타 (차, 기둥, 신호등 ...)  1 = 도로  2 = 풀  3 = 흰 선 (차선, 정지선)
날씨마다 색이 정해진 식으로 바뀌어서, 날씨마다 색표(LUT)를 만든다.
"""
import numpy as np
from .camera import LAB_TOP

# 날씨별 조명 값
WEATHERS = {
    'clear':  dict(amb=(1.0, 1.0, 1.0), sat=1.0, lamp=None),
    'cloudy': dict(amb=(0.80, 0.82, 0.86), sat=0.55, lamp=None),
    'sunset': dict(amb=(1.05, 0.78, 0.58), sat=0.9, lamp=None),
    'night':  dict(amb=(0.11, 0.13, 0.20), sat=0.6, lamp=(1.30, 1.12, 0.82)),
}
WEATHER_NAMES = list(WEATHERS)
GRAY = np.array([0.299, 0.587, 0.114])


def saturate(color, sat):
    """채도 바꾸기"""
    color = np.asarray(color, float)
    g = color @ GRAY
    return g + (color - g) * sat


def weather_colors(name):
    """(풀색, [도로색들], [흰선색들]). 밤에는 가로등 밝기마다 여러 개"""
    w = WEATHERS[name]
    amb = np.array(w['amb'])
    grass = saturate((102, 204, 102), w['sat']) * amb
    road0 = saturate((102, 102, 102), w['sat'])
    mark0 = saturate((250, 250, 250), w['sat'])
    if w['lamp'] is None:
        lights = [amb]
    else:
        lamp = np.array(w['lamp'])
        lights = [np.minimum(amb + g * lamp, 1.35) for g in np.linspace(0, 1.5, 48)]
    road = [np.clip(road0 * l, 0, 255) for l in lights]
    mark = [np.clip(mark0 * l, 0, 255) for l in lights]
    return np.clip(grass, 0, 255), road, mark


def build_lut(name):
    """색(6비트씩) -> 라벨 표. 제일 가까운 기준색이 충분히 가까우면 그 라벨, 아니면 0(기타)"""
    grass, road, mark = weather_colors(name)
    samples = np.array([grass] + road + mark, np.float32)
    labels = np.array([2] + [1] * len(road) + [3] * len(mark), np.uint8)
    tol = 9.0 + 0.06 * np.linalg.norm(samples, axis=1)
    q = np.arange(64 ** 3)
    r = ((q >> 12) & 63) * 4 + 1.5
    g = ((q >> 6) & 63) * 4 + 1.5
    b = (q & 63) * 4 + 1.5
    colors = np.stack([r, g, b], 1).astype(np.float32)
    lut = np.zeros(len(q), np.uint8)
    for s in range(0, len(q), 32768):
        c = colors[s:s + 32768]
        d = np.sqrt(((c[:, None, :] - samples[None, :, :]) ** 2).sum(2))
        k = d.argmin(1)
        ok = d[np.arange(len(c)), k] <= tol[k]
        lut[s:s + 32768] = np.where(ok, labels[k], 0)
    return lut


class ColorSegmenter:
    def __init__(self):
        # 달리는 중에 멈추지 않게 처음에 네 날씨 표를 다 만들어 둔다
        self.luts = {name: build_lut(name) for name in WEATHER_NAMES}
        self.grass = {name: weather_colors(name)[0].astype(np.int16) for name in WEATHER_NAMES}
        self.votes = {name: 0 for name in WEATHER_NAMES}
        self.weather = None
        self.frames = 0

    def update_weather(self, rgb):
        """처음 몇십 프레임 동안 풀 색을 보고 날씨를 맞춘다 (풀 색은 날씨마다 정해져 있다)"""
        if self.frames >= 40 and self.weather is not None:
            return self.weather
        self.frames += 1
        part = rgb[LAB_TOP::2, ::2].astype(np.int16)
        best, best_n = None, -1
        for name in WEATHER_NAMES:
            n = int((np.abs(part - self.grass[name]).max(axis=2) <= 6).sum())
            if n > best_n:
                best, best_n = name, n
        self.votes[best] += 1
        self.weather = max(self.votes, key=self.votes.get)
        return self.weather

    def label(self, rgb):
        part = rgb[LAB_TOP:]
        idx = ((part[:, :, 0] >> 2).astype(np.int32) << 12) | ((part[:, :, 1] >> 2).astype(np.int32) << 6) \
            | (part[:, :, 2] >> 2).astype(np.int32)
        return self.luts[self.weather][idx]
