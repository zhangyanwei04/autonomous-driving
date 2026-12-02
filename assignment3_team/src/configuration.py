"""configs/config.yaml 읽기, 모델 파일 고르기 (과제 1, 2 와 같은 방식)
scripts/ 에서만 쓴다 (달릴 때는 detector.py 가 직접 제일 최근 모델을 찾는다)"""
import glob
import os

A3 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CONFIG = os.path.join(A3, 'configs', 'config.yaml')


def load_config(path=None):
    """설정 파일 읽기. path 가 없으면 configs/config.yaml"""
    import yaml
    if path is None:
        path = DEFAULT_CONFIG
    elif not os.path.isabs(path) and not os.path.exists(path):
        path = os.path.join(A3, path)          # assignment3/ 기준 경로로도 찾는다
    with open(path, encoding='utf-8') as f:
        return yaml.safe_load(f)


def parse_seeds(text):
    """'100:132' -> 100~131,  '1,2,5' -> [1, 2, 5]"""
    text = str(text)
    if ':' in text:
        lo, hi = text.split(':')
        return list(range(int(lo), int(hi)))
    return [int(s) for s in text.split(',') if s.strip()]


def model_path(name='latest'):
    """'latest' -> models/ 에서 이름(=시간)이 제일 늦은 .pth"""
    if name and name != 'latest':
        return name if os.path.isabs(name) else os.path.join(A3, name)
    found = sorted(glob.glob(os.path.join(A3, 'models', '*.pth')))
    return found[-1] if found else None
