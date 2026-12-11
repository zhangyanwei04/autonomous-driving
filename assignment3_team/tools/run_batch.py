"""여러 맵을 한 번에 돌려서 완주, 시간, 충돌을 모은다 (결과는 results/태그_l지연.json).
서버에서는 명령이 조금 늦게 먹는다. 그걸 흉내 낸다:
  시뮬레이터를 한 프레임(20 ms)씩 돌리고, 내 코드는 lag 프레임마다 한 번 부르고,
  그 명령은 lag 프레임 뒤에 먹게 한다 (lag = 지연 / 20 ms, 80 ms 면 4)
사용: python run_batch.py --a3 <과제 폴더> --seeds 1-20 --lat 80 --jobs 8 --tag 이름 [--env 이름=값 ...]
"""
import argparse
import json
import math
import os
import sys
import time

# 계산 스레드는 1개 (numpy 는 run_controller.py 와 같게. 팀원 모델도 1개로 해서 여러 맵을 같이 돌려도 서로 안 느려지게.
# 이 방식은 계산이 끝날 때까지 시뮬레이터가 기다리므로 계산 시간은 결과에 안 들어간다)
for _n in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'PERC_ORT_THREADS'):
    os.environ.setdefault(_n, '1')
os.environ.setdefault('PERC_ORT_PROVIDER', 'CPUExecutionProvider')

import multiprocessing as mp

HERE = os.path.dirname(os.path.abspath(__file__))


def init_worker(a3):
    # 맵마다 새 프로세스에서 그 과제 폴더의 코드를 불러온다
    sys.dont_write_bytecode = True
    sys.path.insert(0, os.path.join(a3, 'env'))
    sys.path.insert(0, a3)


def run_one(args):
    seed, lat, max_steps = args
    import numpy as np
    from src import sdc_wrapper as ST
    from src import driving as DRV
    clock = {'t': 0.0}
    DRV._now = lambda: clock['t']          # 내 코드가 보는 시간 = 시뮬레이터 시간
    env, rgb, info = ST.make_env(seed, max_steps)
    weather = env.scenario['weather']
    drv = DRV.Driver()
    lag = max(1, int(math.ceil(lat / 20.0 - 1e-9))) if lat else 0     # 몇 프레임 늦게 먹나
    cmd_active = [0.0, 0.0]
    pending = None
    next_free = 0
    events = []
    prev_coll = prev_red = 0
    speeds = []
    t_ctrl = []
    w0 = time.time()
    step = 0
    te = tr = False
    for step in range(max_steps):
        veh = env.vehicle_state()
        clock['t'] = step * 0.02
        if pending is not None and pending[0] <= step:
            cmd_active = pending[1]          # lag 프레임 전에 낸 명령이 이제 먹는다
            pending = None
        if step >= next_free:
            # 계산이 끝난 뒤라서 지금 그림으로 다시 계산한다
            c0 = time.perf_counter()
            cmd = drv.step(rgb, veh['speed_kmh'], veh['steering_deg'], info)
            t_ctrl.append(time.perf_counter() - c0)
            if lag == 0:
                cmd_active = cmd
                next_free = step + 1
            else:
                pending = (step + lag, cmd)
                next_free = step + lag
        rgb, _, te, tr, info = env.step(cmd_active)
        speeds.append(veh['speed_kmh'])
        if info['collision_count'] > prev_coll:
            events.append(('coll', round(step * 0.02, 2), drv.lim, round(veh['speed_kmh'], 1)))
            prev_coll = info['collision_count']
        if info['traffic_violations'] > prev_red:
            events.append(('red', round(step * 0.02, 2), drv.lim, round(veh['speed_kmh'], 1)))
            prev_red = info['traffic_violations']
        if te or tr:
            break
    env.close()
    tc = np.array(t_ctrl) if t_ctrl else np.zeros(1)
    return dict(seed=seed, weather=weather, time=round((step + 1) * 0.02, 2), lap_time=info.get('lap_time'),
                progress=round(info['progress'], 1), lane=round(info['lane_reward'], 1),
                collisions=int(info['collision_count']), red=int(info['traffic_violations']),
                finished=bool(info['lap_finished']), reason=info['termination_reason'],
                vmean=round(float(np.mean(speeds)), 1), events=events,
                ctrl_ms=round(1000 * float(tc.mean()), 1), ctrl_ms_p90=round(1000 * float(np.percentile(tc, 90)), 1),
                wall=round(time.time() - w0, 1))


def parse_seeds(s):
    out = []
    for part in s.split(','):
        if '-' in part:
            a, b = part.split('-')
            out += list(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return out


def summary(tag, lat, res, wall=None):
    fin = [r for r in res if r['finished']]
    times = sorted(r['time'] for r in fin)
    med = times[len(times) // 2] if len(times) % 2 else (0.5 * (times[len(times) // 2 - 1] + times[len(times) // 2]) if times else float('nan'))
    clean = sum(1 for r in fin if r['collisions'] == 0 and r['red'] == 0)
    s = (f"[{tag}] lat {lat:g} finished {len(fin)}/{len(res)} median {med:.2f} min {min(times) if times else float('nan'):.2f} "
         f"collisions {sum(r['collisions'] for r in res)} clean {clean} red {sum(r['red'] for r in res)}")
    if wall is not None:
        s += f" wall {wall:.0f}s"
    return s


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--a3', required=True)
    ap.add_argument('--seeds', default='1-20')
    ap.add_argument('--lat', type=float, default=80.0)
    ap.add_argument('--jobs', type=int, default=8)
    ap.add_argument('--tag', default='run')
    ap.add_argument('--max_steps', type=int, default=15000)
    ap.add_argument('--env', action='append', default=[])
    args = ap.parse_args()
    for kv in args.env:
        k, v = kv.split('=', 1)
        os.environ[k] = v
    a3 = os.path.abspath(args.a3)
    seeds = parse_seeds(args.seeds)
    os.makedirs(os.path.join(HERE, 'results'), exist_ok=True)
    out = os.path.join(HERE, 'results', f'{args.tag}_l{int(args.lat)}.json')
    t0 = time.time()
    res = []
    ctx = mp.get_context('spawn')
    with ctx.Pool(args.jobs, initializer=init_worker, initargs=(a3,), maxtasksperchild=1) as pool:
        for r in pool.imap_unordered(run_one, [(s, args.lat, args.max_steps) for s in seeds]):
            res.append(r)
            ev = ' '.join(f"{e[0]}@{e[1]}({e[2]},{e[3]})" for e in r['events'])
            print(f"seed {r['seed']:4d} {r['weather']:6s} {'FIN' if r['finished'] else 'dnf'} {r['time']:7.2f}s "
                  f"prog {r['progress']:5.1f} lane {r['lane']:5.1f} coll {r['collisions']} red {r['red']} "
                  f"v {r['vmean']:5.1f} ctrl {r['ctrl_ms']}ms {r['reason']} wall {r['wall']}s {ev}", flush=True)
            res.sort(key=lambda x: x['seed'])
            with open(out, 'w', encoding='utf-8') as f:
                json.dump(dict(tag=args.tag, lat=args.lat, a3=a3, env=args.env, results=res), f, indent=1)
    print(summary(args.tag, args.lat, res, time.time() - t0), flush=True)
