"""결과 json 여러 개를 맵별로 나란히 보기.
사용: python compare.py results/a_l80.json results/b_l80.json ...
칸: 완주 시간 (못 하면 DNF 진행률), c 충돌 수, r 빨간불 위반 수, 한 번 계산하는 데 걸린 시간
"""
import json
import sys

runs = []
for p in sys.argv[1:]:
    d = json.load(open(p, encoding='utf-8'))
    runs.append((d['tag'] + '_l' + str(int(d['lat'])), {r['seed']: r for r in d['results']}))

seeds = sorted(set().union(*[set(m) for _, m in runs]))
head = f"{'seed':>4} {'weather':7}" + ''.join(f" | {t:>24}" for t, _ in runs)
print(head)
print('-' * len(head))


def cell(r):
    if r is None:
        return f"{'-':>24}"
    t = f"{r['time']:.1f}" if r['finished'] else f"DNF {r['progress']:.0f}%"
    return f"{t:>10} c{r['collisions']} r{r['red']} {r['ctrl_ms']:5.0f}ms"


for s in seeds:
    w = next((m[s]['weather'] for _, m in runs if s in m), '')
    print(f"{s:>4} {w:7}" + ''.join(f" | {cell(m.get(s)):>24}" for _, m in runs))

print()
for t, m in runs:
    rs = list(m.values())
    fin = [r for r in rs if r['finished']]
    ts = sorted(r['time'] for r in fin)
    med = (ts[len(ts) // 2] if len(ts) % 2 else 0.5 * (ts[len(ts) // 2 - 1] + ts[len(ts) // 2])) if ts else float('nan')
    clean = sum(1 for r in fin if r['collisions'] == 0 and r['red'] == 0)
    print(f"{t:>14}: maps {len(rs)} finished {len(fin)} median {med:.1f} min {min(ts) if ts else float('nan'):.1f} "
          f"collisions {sum(r['collisions'] for r in rs)} clean {clean} red {sum(r['red'] for r in rs)} "
          f"reasons {sorted(set(r['reason'] for r in rs if not r['finished']))}")

# 모두 완주한 맵끼리만 평균 비교
if len(runs) >= 2:
    both = [s for s in seeds if all(s in m and m[s]['finished'] for _, m in runs)]
    print(f"\nfinished by all ({len(both)} maps):")
    for t, m in runs:
        ts = [m[s]['time'] for s in both]
        if ts:
            print(f"{t:>14}: mean {sum(ts) / len(ts):.1f} s, collisions {sum(m[s]['collisions'] for s in both)}")
