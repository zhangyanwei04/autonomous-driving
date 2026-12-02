r"""학습 데이터 모으기 (R-CNN 방식으로 라벨 붙이기)
- 시뮬레이터 정답으로 운전하면서 몇 프레임마다
  1) 우리 1단계 후보 박스를 만들고
  2) 정답 박스와 IoU 를 재서 많이 겹치면 그 차종, 거의 안 겹치면 배경
  3) 정답 박스를 조금 흔든 것도 양성으로, 아무것도 없는 곳 박스는 배경으로 추가
- 32x32 로 자른 그림, 박스 특징, 라벨, 박스 보정 정답(dx, dy, dw, dh) 을 저장
  (과제 1, 2 처럼 data/collected/시간/ 폴더마다 00000.npz + episode.json)
사용법 (assignment3/ 에서, 과제 1 가상환경 Python 으로):  ..\assignment1\.venv\Scripts\python.exe scripts/collect.py configs/config.yaml [--seeds 100:132] [--jobs 8]
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
A3 = os.path.dirname(HERE)
sys.path.insert(0, A3)


def collect_seed(args):
    seed, every, max_steps, out_dir = args
    import numpy as np
    from src import sdc_wrapper as ST
    from src import detector as D
    rng = np.random.default_rng(seed)
    env, rgb, info = ST.make_env(seed, max_steps)
    weather = env.scenario['weather']
    ap = ST.Autopilot(env, rng, speed=float(rng.uniform(5.5, 8.0)))
    crops, geos, labels, regs, hasreg = [], [], [], [], []
    stats = dict(pos=0, neg=0, jit=0, rnd=0, skip=0)

    def add(box, label, gt_box=None):
        img = rgb.astype(np.float32)
        c = D.roi_align(img, np.array([box], np.float32))[0]
        crops.append(np.clip(np.round(c), 0, 255).astype(np.uint8))
        geos.append(D.geo_features(box, weather))
        labels.append(label)
        if gt_box is not None:
            regs.append(D.box_deltas(box, gt_box))
            hasreg.append(True)
        else:
            regs.append(np.zeros(4, np.float32))
            hasreg.append(False)

    for step in range(max_steps):
        cmd = ap.act(step)
        rgb, _, te, tr, info = env.step(cmd)
        if te or tr:
            break
        if step % every:
            continue
        lab = ST.labels(rgb, weather)
        props = D.make_proposals(lab)
        gts = ST.gt_objects(env)
        boxed = [g for g in gts if g['box'] is not None]
        for p in props:
            ious = [D.iou(p['box'], g['box']) for g in boxed]
            conts = [ST.containment(p['box'], g['box']) for g in boxed]
            k = int(np.argmax(ious)) if ious else -1
            kc = int(np.argmax(conts)) if conts else -1
            best = ious[k] if ious else 0.0
            cont = conts[kc] if conts else 0.0
            if best >= 0.5 and boxed[k]['full'] and boxed[k]['vis'] >= 0.3:
                add(p['box'], boxed[k]['cls'], boxed[k]['box'])          # 양성 + 박스 보정 정답
                stats['pos'] += 1
            elif cont >= 0.7 and boxed[kc]['vis'] >= 0.15:
                add(p['box'], boxed[kc]['cls'])                         # 차의 일부분 -> 차종만 (박스 보정은 안 배움)
                stats['pos'] += 1
            elif cont < 0.25:
                add(p['box'], 0)                                       # 차랑 거의 안 겹침 -> 배경
                stats['neg'] += 1
            else:
                stats['skip'] += 1
        # 정답 박스 흔들어서 양성 추가
        for g in boxed:
            u0, v0, u1, v1 = g['box']
            if not g['full'] or g['vis'] < 0.6 or v1 - v0 < 6 or u1 - u0 < 4:
                continue
            w, h = u1 - u0, v1 - v0
            for _ in range(1):
                du, dv = rng.uniform(-0.08, 0.08) * w, rng.uniform(-0.08, 0.08) * h
                sw, sh = np.exp(rng.uniform(-0.08, 0.08, 2))
                cx, cy = (u0 + u1) / 2 + du, (v0 + v1) / 2 + dv
                jb = (cx - w * sw / 2, max(cy - h * sh / 2, D.LAB_TOP), cx + w * sw / 2, min(cy + h * sh / 2, D.H))
                if jb[2] - jb[0] > 2 and jb[3] - jb[1] > 2 and D.iou(jb, g['box']) >= 0.6:
                    add(jb, g['cls'], g['box'])
                    stats['jit'] += 1
        # 아무것도 없는 곳 (배경) 하나
        X = float(rng.uniform(4.0, 40.0))
        cls = int(rng.integers(1, D.NUM_CLASSES))
        _, cw, cl, ch, _ = D.CLASSES[cls]
        u_c = float(rng.uniform(10, D.W - 10))
        ub, vb = D.project(X, 0.0, 0.0)
        _, vt = D.project(X, 0.0, ch)
        wpx = D.FOCAL * cw / X
        rb = (u_c - wpx / 2, max(vt, D.LAB_TOP), u_c + wpx / 2, min(vb, D.H))
        if rb[3] - rb[1] > 3 and rb[2] - rb[0] > 2 and all(ST.containment(rb, g['box']) < 0.05 for g in boxed):
            add(rb, 0)
            stats['rnd'] += 1
    env.close()
    if labels:
        save_episode(out_dir, dict(seed=seed, weather=weather, samples=len(labels), stats=stats,
                                   progress=round(info['progress'], 1)),
                     crops=np.stack(crops), geo=np.stack(geos), label=np.array(labels, np.int64),
                     reg=np.stack(regs), hasreg=np.array(hasreg))
    return seed, weather, len(labels), stats, round(info['progress'], 1)


def save_episode(out_dir, meta, **arrays):
    """과제 1, 2 형식: data/collected/YYYYMMDD_HHMMSS_ffffff/ 안에 00000.npz + episode.json"""
    import json
    import time
    from datetime import datetime
    import numpy as np
    while True:
        folder = os.path.join(out_dir, datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
        if not os.path.exists(folder):
            break
        time.sleep(0.001)
    os.makedirs(folder)
    np.savez_compressed(os.path.join(folder, '00000.npz'), **arrays)
    with open(os.path.join(folder, 'episode.json'), 'w', encoding='utf-8') as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    return folder


def main():
    from src.configuration import load_config, parse_seeds, DEFAULT_CONFIG
    ap = argparse.ArgumentParser(description='학습 데이터 모으기')
    ap.add_argument('config', nargs='?', default=DEFAULT_CONFIG, help='설정 파일 (기본 configs/config.yaml)')
    ap.add_argument('--seeds', default=None, help="'100:132' 또는 '1,2,3'")
    ap.add_argument('--every', type=int, default=None, help='몇 프레임마다 저장할지')
    ap.add_argument('--steps', type=int, default=None, help='맵 하나 최대 프레임 수')
    ap.add_argument('--jobs', type=int, default=None, help='동시에 돌릴 시뮬레이터 수 (메모리 16GB 면 8개쯤)')
    a = ap.parse_args()
    cfg = load_config(a.config)['collect']
    every = a.every if a.every is not None else cfg['every']
    steps = a.steps if a.steps is not None else cfg['max_steps']
    n_jobs = a.jobs if a.jobs is not None else cfg['jobs']
    out_dir = os.path.join(A3, cfg['data_dir'])
    os.makedirs(out_dir, exist_ok=True)
    import multiprocessing as mp
    jobs = [(s, every, steps, out_dir) for s in parse_seeds(a.seeds if a.seeds is not None else cfg['seeds'])]
    with mp.get_context('spawn').Pool(min(n_jobs, len(jobs))) as pool:
        for seed, weather, n, stats, prog in pool.imap_unordered(collect_seed, jobs):
            print(f'seed {seed} {weather:7s} samples {n:5d} {stats} progress {prog}', flush=True)


if __name__ == '__main__':
    main()
