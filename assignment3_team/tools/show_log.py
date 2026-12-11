"""render_clip.py 가 남긴 프레임별 기록(csv)을 0.5초마다 보기.
사용: python show_log.py logs/x.csv 시작초 끝초
v 속도, st 핸들, cmd 보낸 명령(핸들, 속도), 행동 상태, coll 충돌 수, off 도로 밖, out_t 바퀴가 밖에 있던 시간,
grass_t 앞이 풀인 시간, lost 도로를 놓친 프레임 수, caps 속도 제한 (커브, 앞쪽 커브, 보이는 거리)
"""
import csv
import sys

rows = list(csv.DictReader(open(sys.argv[1], encoding='utf-8')))
t0, t1 = float(sys.argv[2]), float(sys.argv[3])
for r in rows:
    t = float(r['t'])
    if t0 <= t <= t1 and int(round(t * 50)) % 25 == 0:
        print(f"{r['t']:>6} v {r['v']:>5} st {r['steer']:>6} cmd {r['cmd_steer']:>6} {r['cmd_v']:>5} {r['lim']:<18} "
              f"coll {r['coll']} off {r['offroad']} {r['off_s']:>5} out_t {r['out_t']:>5} grass_t {r['grass_t']:>5} "
              f"lost {r['lost']:>3} caps {r['cap_pp']} {r['cap_ahead']} {r['cap_see']}")
