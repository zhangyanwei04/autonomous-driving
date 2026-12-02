r"""학습한 모델로 여러 맵(seed)을 달려 보기 (과제 1, 2 의 infer.py 와 같은 역할)
시뮬레이터를 직접 불러서 프레임마다 기다리며 돌린다 (여러 맵을 빠르게 테스트).
사용법 (assignment3/ 에서, 과제 1 가상환경 Python 으로):
    ..\assignment1\.venv\Scripts\python.exe scripts/infer.py configs/config.yaml                 # config 의 infer 설정대로
    ..\assignment1\.venv\Scripts\python.exe scripts/infer.py configs/config.yaml --seeds 1,2,3   # 맵 고르기
    ..\assignment1\.venv\Scripts\python.exe scripts/infer.py configs/config.yaml --video         # 영상도 저장
결과: output/infer/results.json (맵마다 시간, 진행률, 충돌, 신호 위반)
      실격하면 그 직전 화면을 output/infer/fail_seed번호.png 로 저장
* 진짜 채점은 시뮬레이터가 기다려 주지 않아서 결과가 조금 다를 수 있다 (실시간 확인은 launch.py)
"""
import argparse
import json
import os
import sys
import time

# 채점 때처럼 numpy 계산 스레드를 1개로 정한다 (run_controller.py 와 같다). 그래야 결과가 매번 같다
for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_name, '1')

HERE = os.path.dirname(os.path.abspath(__file__))
A3 = os.path.dirname(HERE)
sys.path.insert(0, A3)


def run_one(args):
    seed, steps, video, use_cnn, out_dir, weights = args
    from src import sdc_wrapper as ST
    import numpy as np
    from src import driving as DRV
    clock = {'t': 0.0}
    DRV._now = lambda: clock['t']     # 시뮬레이터 시간으로 dt 계산
    env, rgb, info = ST.make_env(seed, steps)
    drv = DRV.Driver(use_cnn=use_cnn, weights=weights)
    writer = None
    lim_count = {}
    events = []
    ring = []                 # 최근 12초 화면 (0.5초마다) -> 실격하면 그림으로 저장
    off_frames = 0
    t0 = time.time()
    step = 0
    for step in range(steps):
        veh = env.vehicle_state()
        clock['t'] = step * 0.02
        cmd = drv.step(rgb, veh['speed_kmh'], veh['steering_deg'], info)
        lim_count[drv.lim] = lim_count.get(drv.lim, 0) + 1
        if step % 25 == 0:
            ring.append(rgb.copy())          # 카메라 화면 그대로
            ring = ring[-24:]
        if video and step % 2 == 0:
            import cv2
            if writer is None:
                writer = cv2.VideoWriter(os.path.join(out_dir, f'seed{seed}.mp4'), cv2.VideoWriter_fourcc(*'mp4v'),
                                         25, (rgb.shape[1], rgb.shape[0]))
            writer.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        prev = (info['collision_count'], info['traffic_violations'])
        rgb, _, te, tr, info = env.step(cmd)
        off_frames += bool(info.get('lane_departure'))
        if (info['collision_count'], info['traffic_violations']) != prev:
            events.append(dict(t=round(step * 0.02, 1), col=info['collision_count'], red=info['traffic_violations'],
                               prog=round(info['progress'], 1), lim=drv.lim, dbg=drv.debug))
        if te or tr:
            break
    if writer is not None:
        writer.release()
    if info.get('termination_reason') in ('grass_timeout', 'stop_timeout') and len(ring) >= 12:
        import cv2
        pick = ring[-22:-10:2]            # 끝나기 11초 전 ~ 5초 전 (이때 길에서 나간다)
        rows = [np.hstack(pick[i:i + 2]) for i in range(0, len(pick) - 1, 2)]
        cv2.imwrite(os.path.join(out_dir, f'fail_seed{seed}.png'), cv2.cvtColor(np.vstack(rows), cv2.COLOR_RGB2BGR))
    env.close()
    n = max(1, step + 1)
    return dict(seed=seed, weather=env.scenario['weather'], hw=round(env.half_width, 2), time=round(n * 0.02, 1),
                progress=round(info['progress'], 1), lane=round(info['lane_reward'], 1),
                collisions=info['collision_count'], red=info['traffic_violations'],
                finished=bool(info.get('lap_finished')), reason=info.get('termination_reason'),
                off_road_s=round(off_frames * 0.02, 1),
                limits={k: round(c / n, 2) for k, c in sorted(lim_count.items(), key=lambda kv: -kv[1])},
                events=events, wall=round(time.time() - t0, 1))


def main():
    from src.configuration import load_config, parse_seeds, model_path, DEFAULT_CONFIG
    ap = argparse.ArgumentParser(description='여러 맵 테스트')
    ap.add_argument('config', nargs='?', default=DEFAULT_CONFIG, help='설정 파일 (기본 configs/config.yaml)')
    ap.add_argument('--model', default=None, help="'latest' 또는 models/XXXX.pth")
    ap.add_argument('--seeds', default=None, help="'1:13' (1~12) 또는 '1,2,3'")
    ap.add_argument('--steps', type=int, default=None, help='맵 하나 최대 프레임 수 (50 = 1초)')
    ap.add_argument('--jobs', type=int, default=None, help='동시에 돌릴 시뮬레이터 수')
    ap.add_argument('--video', action='store_true', help='output/infer/seed번호.mp4 저장')
    ap.add_argument('--color', action='store_true', help='CNN 대신 색으로만 분류')
    ap.add_argument('--tag', default='', help='결과 파일 이름 뒤에 붙일 글자')
    a = ap.parse_args()
    cfg = load_config(a.config)['infer']
    seeds = parse_seeds(a.seeds if a.seeds is not None else cfg['seeds'])
    steps = a.steps if a.steps is not None else cfg['max_steps']
    n_jobs = a.jobs if a.jobs is not None else cfg['jobs']
    weights = model_path(a.model if a.model is not None else cfg['model_path'])
    print('model:', weights, flush=True)
    out_dir = os.path.join(A3, 'output', 'infer')
    os.makedirs(out_dir, exist_ok=True)
    jobs = [(s, steps, a.video, not a.color, out_dir, weights) for s in seeds]
    if n_jobs > 1:
        import multiprocessing as mp
        with mp.get_context('spawn').Pool(min(n_jobs, len(jobs))) as pool:
            results = pool.map(run_one, jobs)
    else:
        results = [run_one(j) for j in jobs]
    done = 0
    for r in results:
        done += r['finished']
        print(json.dumps({k: v for k, v in r.items() if k != 'events'}, ensure_ascii=False))
        for e in r['events']:
            print('    event', json.dumps(e, ensure_ascii=False))
    fin = [r for r in results if r['finished']]
    print(f"finished {done}/{len(results)}  mean time(finished) "
          f"{(sum(r['time'] for r in fin) / len(fin)) if fin else 0:.1f}s  collisions {sum(r['collisions'] for r in results)}"
          f"  red {sum(r['red'] for r in results)}  mean progress {sum(r['progress'] for r in results) / len(results):.1f}")
    with open(os.path.join(out_dir, f'results{a.tag}.json'), 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
