r"""성능 평가 (오프라인 평가). 기본값은 configs/config.yaml 의 evaluate
--task detection : 검출 평가 (L7 Performance Evaluation)
    - IoU >= 0.5 이면 맞힌 것 (TP), 아니면 틀린 것 (FP), 못 찾은 정답은 FN
    - 점수 순서로 정렬해서 precision / recall -> 11점 평균 정밀도 (AP)
    - 색 분류와 CNN 을 같은 프레임에서 비교하고, 맞힌 차는 거리 오차도 잰다
--task road : 도로 인식 평가 (L6) - 중앙선까지 거리 d, 도로와 각도 psi 를 정답과 비교
사용법 (assignment3/ 에서, 과제 1 가상환경 Python 으로):  ..\assignment1\.venv\Scripts\python.exe scripts/evaluate.py configs/config.yaml [--task road] [--seeds 200:208]
학습에 안 쓴 seed 로 해야 한다. 결과는 output/evaluate/ 에도 저장
"""
import argparse
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
A3 = os.path.dirname(HERE)
sys.path.insert(0, A3)


# =====================================================================
# 검출 평가 (L7)
# =====================================================================
def eval_detection(args):
    seed, every, max_steps, weights = args
    from src import sdc_wrapper as ST
    from src import detector as D
    rng = np.random.default_rng(seed)
    env, rgb, info = ST.make_env(seed, max_steps)
    weather = env.scenario['weather']
    ap = ST.Autopilot(env, rng, speed=6.5)
    dets = {'color': D.ObjectDetector(weights='none'), 'cnn': D.ObjectDetector(weights=weights)}
    for d in dets.values():
        d.set_weather(weather)
    rows = {k: [] for k in dets}       # (frame, score, cls, tp_vehicle, tp_class, gt_cls, dX, dY)
    ngt = np.zeros(D.NUM_CLASSES, int)
    frame = 0
    for step in range(max_steps):
        rgb, _, te, tr, info = env.step(ap.act(step))
        if te or tr:
            break
        if step % every:
            continue
        frame += 1
        lab = ST.labels(rgb, weather)
        gts = ST.gt_objects(env)
        req = [g for g in gts if g['box'] is not None and g['full'] and g['vis'] >= 0.5
               and g['box'][3] - g['box'][1] >= 5 and g['X'] <= 45]
        others = [g for g in gts if g['box'] is not None and g not in req]
        for g in req:
            ngt[g['cls']] += 1
        for name, det in dets.items():
            out = det.detect(rgb, lab)
            used = set()
            for d in sorted(out, key=lambda e: -e['score']):
                ious = [D.iou(d['box'], g['box']) if i not in used else 0.0 for i, g in enumerate(req)]
                k = int(np.argmax(ious)) if ious else -1
                if ious and ious[k] >= 0.5:
                    used.add(k)
                    g = req[k]
                    rows[name].append((frame, d['score'], d['cls'], 1, int(d['cls'] == g['cls']), g['cls'],
                                       d['X'] - g['X'], d['Yc'] - g['Y']))
                elif any(D.iou(d['box'], g['box']) >= 0.3 or ST.containment(d['box'], g['box']) >= 0.7
                         for g in others + req):
                    continue                    # 일부만 보이는 차 등 -> 안 셈
                else:
                    rows[name].append((frame, d['score'], d['cls'], 0, 0, 0, 0.0, 0.0))
    env.close()
    return seed, weather, rows, ngt


def average_precision(scores, tp, n_gt):
    """11점 보간 AP (슬라이드 식): R 마다 그 이상 recall 에서의 최대 precision 평균"""
    if n_gt == 0:
        return float('nan')
    if len(scores) == 0:
        return 0.0
    order = np.argsort(-np.asarray(scores), kind='stable')
    tp = np.asarray(tp)[order]
    ctp = np.cumsum(tp)
    cfp = np.cumsum(1 - tp)
    rec = ctp / n_gt
    prec = ctp / np.maximum(ctp + cfp, 1e-9)
    ap = 0.0
    for r in np.linspace(0, 1, 11):
        p = prec[rec >= r]
        ap += (p.max() if len(p) else 0.0) / 11
    return float(ap)


def report_detection(res, seeds):
    from src import detector as D
    ngt = sum(r[3] for r in res)
    lines, summary = [], {}
    for name in ('color', 'cnn'):
        allrows = [row for r in res for row in r[2][name]]
        arr = np.array(allrows, dtype=float).reshape(-1, 8)
        n_req = int(ngt.sum())
        ap_veh = average_precision(arr[:, 1], arr[:, 3], n_req)
        aps = []
        for c in range(1, D.NUM_CLASSES):
            m = arr[:, 2] == c
            aps.append(average_precision(arr[m, 1], arr[m, 4], int(ngt[c])))
        tp = arr[:, 3] == 1
        prec = tp.sum() / max(len(arr), 1)
        rec = tp.sum() / max(n_req, 1)
        dx = np.abs(arr[tp, 6])
        dy = np.abs(arr[tp, 7])
        cls_acc = arr[tp, 4].mean() if tp.any() else 0
        line = (name, ap_veh, np.nanmean(aps), aps, prec, rec, cls_acc,
                np.median(dx) if tp.any() else 0, np.mean(dx) if tp.any() else 0, np.median(dy) if tp.any() else 0)
        lines.append(line)
        summary[name] = dict(vehicle_AP=round(float(ap_veh), 4), mAP=round(float(np.nanmean(aps)), 4),
                             per_class_AP={c[0]: round(float(v), 4) for c, v in zip(D.CLASSES[1:], aps)},
                             precision=round(float(prec), 4), recall=round(float(rec), 4),
                             class_acc=round(float(cls_acc), 4), dX_median=round(float(line[7]), 3),
                             dX_mean=round(float(line[8]), 3), dY_median=round(float(line[9]), 3))
    print(f"seeds {seeds[0]}..{seeds[-1]}, 정답 차 수 (class별): {ngt[1:].tolist()}")
    print(f"{'method':6s} {'veh AP':>7s} {'mAP':>6s} {'prec':>6s} {'recall':>6s} {'cls acc':>7s} "
          f"{'dX med':>7s} {'dX mean':>7s} {'dY med':>6s}   per-class AP ({', '.join(c[0][:5] for c in D.CLASSES[1:])})")
    for name, apv, mapv, aps, p, r, ca, dxm, dxa, dym in lines:
        print(f"{name:6s} {apv:7.3f} {mapv:6.3f} {p:6.3f} {r:6.3f} {ca:7.3f} {dxm:7.2f} {dxa:7.2f} {dym:6.2f}   "
              + ' '.join(f'{v:.2f}' for v in aps))
    weathers = {}
    for r in res:
        weathers.setdefault(r[1], []).append(r[0])
    print('weather -> seeds', weathers)
    summary.update(n_gt=ngt[1:].tolist(), weather_seeds=weathers)
    return summary


# =====================================================================
# 도로 인식 평가 (L6)
# =====================================================================
def eval_road(args):
    seed, every, steps, _ = args
    from src import sdc_wrapper as ST
    from src.segment import ColorSegmenter
    from src.road import RoadTracker, to_frenet
    env, rgb, info = ST.make_env(seed, steps)
    ap = ST.Autopilot(env, np.random.default_rng(seed), speed=7.0)
    seg = ColorSegmenter()
    rt = RoadTracker()
    errs_d, errs_psi, lost = [], [], 0
    for step in range(steps):
        veh = env.vehicle_state()
        seg.update_weather(rgb)
        lab = seg.label(rgb)
        road = rt.update(lab, veh['speed_kmh'] / 3.6, veh['steering_deg'], 0.02)
        if step % every == 0 and step > 50:
            m = env.metrics
            a = float(env.car.hull.angle)
            f = np.array([-math.sin(a), math.cos(a)])
            cam = np.asarray(env.car.hull.position) + 1.2 * f
            _, _, idx = m.project(cam)
            t = m.vectors[idx] / m.lengths[idx]
            rn = np.array([t[1], -t[0]])
            gt_d = float((cam - m.points[idx]) @ rn)
            gt_psi = -math.atan2(float(f[0] * t[1] - f[1] * t[0]), float(f @ t))   # 도로 방향 - 내 방향 (오른쪽 +)
            if road is None:
                lost += 1
            else:
                _, d = to_frenet(road, 0.0, 0.0)
                k = int(np.argmin(road['X'] ** 2 + road['Y'] ** 2))
                psi = math.atan2(road['ty'][k], road['tx'][k])
                errs_d.append(d - gt_d)
                errs_psi.append(psi - gt_psi)
        rgb, _, te, tr, info = env.step(ap.act(step))
        if te or tr:
            break
    env.close()
    e = np.abs(np.array(errs_d)) if errs_d else np.zeros(1)
    p = np.degrees(np.abs(np.array(errs_psi))) if errs_psi else np.zeros(1)
    return dict(seed=seed, weather=env.scenario['weather'], n=len(errs_d), lost=lost,
                d_mae=round(float(e.mean()), 3), d_p90=round(float(np.percentile(e, 90)), 2),
                d_over1m=round(float((e > 1.0).mean()), 3), psi_mae_deg=round(float(p.mean()), 2),
                psi_p90_deg=round(float(np.percentile(p, 90)), 2),
                bias=round(float(np.mean(errs_d)) if errs_d else 0.0, 2))


def report_road(res, seeds):
    for r in res:
        print(json.dumps(r, ensure_ascii=False))
    summary = dict(d_mae=round(float(np.mean([r['d_mae'] for r in res])), 3),
                   psi_mae_deg=round(float(np.mean([r['psi_mae_deg'] for r in res])), 2),
                   d_over1m=round(float(np.mean([r['d_over1m'] for r in res])), 3), seeds=res)
    print('mean d MAE %.3f m, mean psi MAE %.2f deg, frames with |d err|>1m %.3f' % (
        summary['d_mae'], summary['psi_mae_deg'], summary['d_over1m']))
    return summary


def main():
    from src.configuration import load_config, parse_seeds, model_path, DEFAULT_CONFIG
    ap = argparse.ArgumentParser(description='성능 평가')
    ap.add_argument('config', nargs='?', default=DEFAULT_CONFIG, help='설정 파일 (기본 configs/config.yaml)')
    ap.add_argument('--task', choices=['detection', 'road'], default=None)
    ap.add_argument('--model', default=None, help="'latest' 또는 models/XXXX.pth")
    ap.add_argument('--seeds', default=None)
    ap.add_argument('--every', type=int, default=None, help='몇 프레임마다 잴지')
    ap.add_argument('--steps', type=int, default=None)
    ap.add_argument('--jobs', type=int, default=None)
    a = ap.parse_args()
    cfg = load_config(a.config)['evaluate']
    for name, key in (('task', 'task'), ('model', 'model_path'), ('seeds', 'seeds'), ('every', 'every'),
                      ('steps', 'max_steps'), ('jobs', 'jobs')):
        if getattr(a, name) is None:
            setattr(a, name, cfg[key])
    seeds = parse_seeds(a.seeds)
    weights = model_path(a.model)
    if a.task == 'detection':
        print('model:', weights)
    run, report = (eval_detection, report_detection) if a.task == 'detection' else (eval_road, report_road)
    jobs = [(s, a.every, a.steps, weights) for s in seeds]
    if a.jobs > 1:
        import multiprocessing as mp
        with mp.get_context('spawn').Pool(min(a.jobs, len(jobs))) as pool:
            res = pool.map(run, jobs)
    else:
        res = [run(j) for j in jobs]
    summary = report(res, seeds)
    out_dir = os.path.join(A3, 'output', 'evaluate')
    os.makedirs(out_dir, exist_ok=True)
    summary.update(task=a.task, model=os.path.basename(weights) if weights else None)
    with open(os.path.join(out_dir, f'{a.task}.json'), 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
