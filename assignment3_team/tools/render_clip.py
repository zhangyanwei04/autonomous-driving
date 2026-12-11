"""run_batch.py 와 같은 방식(명령이 늦게 먹는 것 흉내)으로 돌리면서 영상을 찍는다.
화면: 왼쪽 = 위에서 본 시뮬레이터 (빨간 차가 내 차), 오른쪽 = 차 카메라, 아래 = 시간, 속도, 행동 상태, 충돌 수
같은 맵, 같은 지연이면 run_batch.py 결과와 똑같이 달린다.
사용: python render_clip.py jobs.json --jobs 4
jobs.json 은 목록이고, 하나에 a3 (과제 폴더), seed, lat (지연 ms), t0, t1 (찍을 구간 초), out (mp4),
label (화면 글자), keys (캡처할 시간들), gif ([시작, 끝]), log (프레임별 기록 csv), env (환경 변수),
t_end (여기서 멈춤. 없으면 t1. 영상은 앞부분만 찍고 기록은 끝까지 남길 때 쓴다)
"""
import json
import math
import os
import shutil
import subprocess
import sys
import time

for _n in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'PERC_ORT_THREADS'):
    os.environ.setdefault(_n, '1')
os.environ.setdefault('PERC_ORT_PROVIDER', 'CPUExecutionProvider')

import multiprocessing as mp

HERE = os.path.dirname(os.path.abspath(__file__))
FF = shutil.which('ffmpeg') or 'ffmpeg'       # mp4 만들 때 쓴다 (H.264)
FONT = r"C:\Windows\Fonts\malgun.ttf"
FONT_B = r"C:\Windows\Fonts\malgunbd.ttf"
CW, CH = 1240, 400


def render_one(job):
    a3 = os.path.join(HERE, job['a3']) if not os.path.isabs(job['a3']) else job['a3']
    for k, v in (job.get('env') or {}).items():
        os.environ[k] = str(v)
    sys.dont_write_bytecode = True
    sys.path.insert(0, os.path.join(a3, 'env'))
    sys.path.insert(0, a3)
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    from src import sdc_wrapper as ST
    from src import driving as DRV
    font = ImageFont.truetype(FONT, 20)
    font_b = ImageFont.truetype(FONT_B, 20)
    clock = {'t': 0.0}
    DRV._now = lambda: clock['t']
    seed, lat = job['seed'], job.get('lat', 80)
    t0, t1 = job.get('t0', 0.0), job.get('t1', 1e9)
    t_end = job.get('t_end', t1)
    env, rgb, info = ST.make_env(seed, 15000)
    drv = DRV.Driver()
    lag = max(1, int(math.ceil(lat / 20.0 - 1e-9))) if lat else 0
    cmd_active = [0.0, 0.0]
    pending = None
    next_free = 0
    out = job['out']
    os.makedirs(os.path.dirname(out), exist_ok=True)
    ff = None
    keys = sorted(job.get('keys') or [])
    key_imgs = []
    gif_frames = []
    rows = []
    n_frames = 0
    w0 = time.time()
    step = 0
    for step in range(15000):
        veh = env.vehicle_state()
        t = step * 0.02
        clock['t'] = t
        if pending is not None and pending[0] <= step:
            cmd_active = pending[1]
            pending = None
        if step >= next_free:
            cmd = drv.step(rgb, veh['speed_kmh'], veh['steering_deg'], info)
            if lag == 0:
                cmd_active = cmd
                next_free = step + 1
            else:
                pending = (step + lag, cmd)
                next_free = step + lag
        if job.get('log'):
            # 예전 버전(V12) 코드에는 없는 값도 있어서 없으면 빈칸으로 둔다
            caps = getattr(drv, 'caps', None) or {}
            light = getattr(drv, 'light', None) or {}
            aff = getattr(drv, 'affordances', None) or {}
            rows.append((round(t, 2), round(veh['speed_kmh'], 1), round(veh['steering_deg'], 1), round(cmd_active[0], 1),
                         round(cmd_active[1], 1), getattr(drv, 'lim', None), round(info['progress'], 2),
                         info['collision_count'], int(bool(info['lane_departure'])),
                         round(info.get('off_road_seconds', 0.0), 2),
                         round(getattr(drv, 'out_t', 0.0) or 0.0, 2), round(getattr(drv, 'off_road', 0.0) or 0.0, 2),
                         getattr(getattr(drv, 'roads', None), 'lost', None),
                         caps.get('pp'), caps.get('ahead'), caps.get('see'),
                         getattr(drv, 'sig_state', None), light.get('state'),
                         None if light.get('X') is None else round(light['X'], 1),
                         None if aff.get('stop_dist') is None else round(aff['stop_dist'], 2),
                         info['traffic_violations']))
        if t0 <= t <= t1 and step % 2 == 0:
            top = env.render()
            cam = Image.fromarray(rgb).resize((640, 360), Image.BILINEAR)
            canvas = Image.new('RGB', (CW, CH), (0, 0, 0))
            canvas.paste(Image.fromarray(top), (0, 0))
            canvas.paste(cam, (600, 0))
            d = ImageDraw.Draw(canvas)
            d.text((10, 366), job.get('label', ''), font=font_b, fill=(255, 255, 255))
            hud = f"{t:6.1f} s    {veh['speed_kmh']:5.1f} km/h    행동: {drv.lim or '-'}    충돌 {info['collision_count']}"
            if info['lane_departure']:
                hud += '    도로 밖'
            d.text((612, 366), hud, font=font, fill=(255, 255, 255))
            if job.get('gif') and job['gif'][0] <= t <= job['gif'][1] and step % 10 == 0:
                gif_frames.append(canvas.resize((620, 200), Image.BILINEAR))
            frame = np.asarray(canvas)
            if ff is None:
                ff = subprocess.Popen([FF, '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
                                       '-s', f'{CW}x{CH}', '-r', '25', '-i', '-', '-c:v', 'libx264',
                                       '-pix_fmt', 'yuv420p', '-crf', '24', '-preset', 'medium', out],
                                      stdin=subprocess.PIPE)
            ff.stdin.write(frame.tobytes())
            n_frames += 1
            while keys and t >= keys[0] - 1e-6:
                p = out[:-4] + f'_{keys[0]:.1f}s.png'
                canvas.save(p)
                key_imgs.append(p)
                keys.pop(0)
        rgb, _, te, tr, info = env.step(cmd_active)
        if te or tr or t > t_end:
            break
    env.close()
    if ff is not None:
        ff.stdin.close()
        ff.wait()
    if gif_frames:
        # 0.2초마다 한 장 (5 fps), 실제 속도로 재생
        gif_frames[0].save(out[:-4] + '.gif', save_all=True, append_images=gif_frames[1:], duration=200, loop=0,
                           optimize=True)
    if job.get('log'):
        import csv
        with open(job['log'], 'w', newline='', encoding='utf-8') as f:
            w = csv.writer(f)
            w.writerow(['t', 'v', 'steer', 'cmd_steer', 'cmd_v', 'lim', 'progress', 'coll', 'offroad', 'off_s',
                        'out_t', 'grass_t', 'lost', 'cap_pp', 'cap_ahead', 'cap_see', 'sig', 'light', 'light_x',
                        'stop_dist', 'red'])
            w.writerows(rows)
    return dict(out=out, seed=seed, end=round((step + 1) * 0.02, 2), finished=bool(info['lap_finished']),
                reason=info['termination_reason'], collisions=int(info['collision_count']),
                frames=n_frames, keys=key_imgs, wall=round(time.time() - w0, 1))


def render_safe(job):
    """하나가 에러 나도 나머지는 계속 찍는다"""
    try:
        return render_one(job)
    except Exception as e:
        return dict(out=job.get('out'), error=repr(e))


if __name__ == '__main__':
    jobs = json.load(open(sys.argv[1], encoding='utf-8'))
    n = int(sys.argv[sys.argv.index('--jobs') + 1]) if '--jobs' in sys.argv else 4
    ctx = mp.get_context('spawn')
    with ctx.Pool(n, maxtasksperchild=1) as pool:
        for r in pool.imap_unordered(render_safe, jobs):
            print(json.dumps(r, ensure_ascii=False), flush=True)
