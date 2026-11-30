r"""2단계 CNN 학습 (차종 분류 + 박스 보정), PyTorch (과제 1, 2 의 train.py 와 같은 역할)
loss = 분류 cross-entropy + 박스 보정 smooth L1 (L7 Fast R-CNN 과 같은 방식)
- 개수가 적은 차종에 가중치를 조금 더 준다
- 좌우 뒤집기로 데이터 늘리기
- 맵 단위로 검증 데이터를 나눈다 (같은 맵이 학습/검증에 같이 안 들어가게)
- 저장 (과제 2 와 같은 형식): models/날짜_시간.pth + .network.py + .training.json
  달릴 때는 src/detector.py 가 torch 없이 제일 최근 .pth 를 읽는다
사용법 (assignment3/ 에서, 과제 1 가상환경 Python 으로):  ..\assignment1\.venv\Scripts\python.exe scripts/train.py configs/config.yaml [--epochs 12]
"""
import argparse
import glob
import hashlib
import json
import os
import sys
from datetime import datetime

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
A3 = os.path.dirname(HERE)
sys.path.insert(0, A3)
from src import detector as D                  # noqa: E402
from src import network as N                   # noqa: E402
from src.configuration import load_config, DEFAULT_CONFIG      # noqa: E402

NETWORK_SOURCE = os.path.join(A3, 'src', 'network.py')


def find_episodes(data_dir):
    """data/collected/시간/ 폴더들 -> [(seed, 폴더)]  (seed 순서로)"""
    eps = []
    for meta_file in glob.glob(os.path.join(data_dir, '*', 'episode.json')):
        folder = os.path.dirname(meta_file)
        if not os.path.exists(os.path.join(folder, '00000.npz')):
            continue
        with open(meta_file, encoding='utf-8') as f:
            meta = json.load(f)
        eps.append((int(meta['seed']), folder))
    return sorted(eps)


def load(folders):
    parts = [np.load(os.path.join(f, '00000.npz')) for f in folders]
    crops = np.concatenate([p['crops'] for p in parts])
    geo = np.concatenate([p['geo'] for p in parts]).astype(np.float32)
    label = np.concatenate([p['label'] for p in parts])
    reg = np.concatenate([p['reg'] for p in parts]).astype(np.float32)
    hasreg = np.concatenate([p['hasreg'] for p in parts])
    x = D.normalize_crops(crops.astype(np.float32))
    return x, geo, label, reg, hasreg


def save(net, path, record):
    """과제 2 랑 같은 형식으로 저장: .pth (가중치 + 구조 코드 해시 + 기록) / .network.py / .training.json"""
    with open(NETWORK_SOURCE, 'rb') as f:
        source = f.read()
    with open(path[:-4] + '.network.py', 'wb') as f:
        f.write(source)
    payload = dict(format_version=1,
                   network_sha256=hashlib.sha256(source).hexdigest(),
                   state_dict={k: v.detach().cpu() for k, v in net.state_dict().items()},
                   metadata=dict(val_acc=record['val_acc'][-1] if record['val_acc'] else None,
                                 epochs=len(record['losses'])))
    tmp = path + '.tmp'
    torch.save(payload, tmp)
    os.replace(tmp, path)                              # 다 쓴 다음에 이름 바꾸기 (중간에 끊겨도 파일이 안 깨짐)
    with open(path[:-4] + '.training.json', 'w', encoding='utf-8') as f:
        json.dump(record, f, ensure_ascii=False, indent=2)


def main():
    ap = argparse.ArgumentParser(description='CNN 학습')
    ap.add_argument('config', nargs='?', default=DEFAULT_CONFIG, help='설정 파일 (기본 configs/config.yaml)')
    ap.add_argument('--epochs', type=int, default=None)
    ap.add_argument('--batch-size', type=int, default=None)
    ap.add_argument('--lr', type=float, default=None)
    ap.add_argument('--val', type=int, default=None, help='검증에 쓸 맵 개수 (seed 큰 쪽부터)')
    a = ap.parse_args()
    cfg = load_config(a.config)['train']
    for name, key in (('epochs', 'epochs'), ('batch_size', 'batch_size'), ('lr', 'learning_rate'), ('val', 'val_episodes')):
        if getattr(a, name) is None:
            setattr(a, name, cfg[key])
    assert N.NUM_GEO == D.NUM_GEO and N.NUM_CLASSES == D.NUM_CLASSES, 'network.py 랑 detector.py 숫자가 다름'
    torch.manual_seed(0)
    np.random.seed(0)

    eps = find_episodes(os.path.join(A3, cfg['data_dir']))
    if len(eps) <= a.val:
        raise SystemExit(f'데이터가 너무 적다: episode {len(eps)}개 (먼저 scripts/collect.py 실행)')
    tr_eps, va_eps = eps[:-a.val], eps[-a.val:]
    xt, gt, lt, rt, ht = load([f for _, f in tr_eps])
    xv, gv, lv, rv, hv = load([f for _, f in va_eps])
    counts = np.bincount(lt, minlength=D.NUM_CLASSES).astype(np.float32)
    print('train', len(lt), 'val', len(lv), 'class counts', counts.astype(int).tolist(), flush=True)
    wcls = torch.tensor(np.clip((counts.sum() / (counts + 1) / D.NUM_CLASSES) ** 0.5, 0.3, 3.0))

    net = N.Net()
    opt = torch.optim.Adam(net.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    Xt, Gt, Lt, Rt, Ht = map(torch.tensor, (xt, gt, lt, rt, ht))
    Xv, Gv, Lv, Rv, Hv = map(torch.tensor, (xv, gv, lv, rv, hv))

    os.makedirs(os.path.join(A3, 'models'), exist_ok=True)
    path = os.path.join(A3, 'models', datetime.now().strftime('%Y%m%d_%H%M%S') + '.pth')
    record = dict(losses=[], val_acc=[], vehicle_type_acc=[], vehicle_bg_acc=[], box_err=[],
                  settings=dict(epochs=a.epochs, batch_size=a.batch_size, learning_rate=a.lr,
                                class_weight=[round(float(w), 3) for w in wcls]),
                  train_seeds=[s for s, _ in tr_eps], val_seeds=[s for s, _ in va_eps],
                  data_files=[os.path.relpath(os.path.join(f, '00000.npz'), A3).replace('\\', '/') for _, f in eps])
    n = len(Lt)
    for ep in range(a.epochs):
        net.train()
        perm = torch.randperm(n)
        tot = 0.0
        for i in range(0, n, a.batch_size):
            b = perm[i:i + a.batch_size]
            x, g, l, r, h = Xt[b], Gt[b], Lt[b], Rt[b].clone(), Ht[b]
            flip = torch.rand(len(b)) < 0.5            # 좌우 뒤집기
            x = torch.where(flip[:, None, None, None], x.flip(3), x)
            r[flip, 0] = -r[flip, 0]
            logits, box = net(x, g)
            loss = F.cross_entropy(logits, l, weight=wcls)
            if h.any():
                loss = loss + 2.0 * F.smooth_l1_loss(box[h], r[h], beta=0.1)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(b)
        sched.step()
        net.eval()
        with torch.no_grad():
            logits, box = net(Xv, Gv)
            pred = logits.argmax(1)
            acc = float((pred == Lv).float().mean())
            veh = Lv > 0
            veh_acc = float((pred[veh] == Lv[veh]).float().mean())
            bg_ok = float(((pred > 0) == veh).float().mean())
            reg_err = float((box[Hv] - Rv[Hv]).abs().mean()) if Hv.any() else 0.0
        record['losses'].append(round(tot / n, 5))
        record['val_acc'].append(round(acc, 5))
        record['vehicle_type_acc'].append(round(veh_acc, 5))
        record['vehicle_bg_acc'].append(round(bg_ok, 5))
        record['box_err'].append(round(reg_err, 5))
        print(f'epoch {ep + 1:2d} loss {tot / n:.3f}  val acc {acc:.3f}  vehicle-type acc {veh_acc:.3f}  '
              f'vehicle/bg acc {bg_ok:.3f}  box err {reg_err:.3f}', flush=True)
        save(net, path, record)                        # 매 epoch 저장 (중간에 끊겨도 남게)

    # 혼동 행렬 (검증)
    conf = np.zeros((D.NUM_CLASSES, D.NUM_CLASSES), int)
    for t_, p_ in zip(Lv.numpy(), pred.numpy()):
        conf[t_, p_] += 1
    print('confusion (row = 정답, col = 예측):')
    print('          ' + ' '.join(f'{c[0][:6]:>7s}' for c in D.CLASSES))
    for i, c in enumerate(D.CLASSES):
        print(f'{c[0][:9]:>9s} ' + ' '.join(f'{v:7d}' for v in conf[i]))
    record['confusion'] = conf.tolist()
    save(net, path, record)
    print(f'Saved: {path}\nSubmit with: {path[:-4]}.network.py')


if __name__ == '__main__':
    main()
