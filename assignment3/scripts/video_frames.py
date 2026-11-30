r"""테스트 영상에서 몇 장 뽑아서 한 그림으로 붙이기 (디버깅용)
사용법: ..\assignment1\.venv\Scripts\python.exe scripts/video_frames.py output/infer/seed9.mp4 시작초 끝초 장수 저장할그림.png
"""
import sys
import cv2
import numpy as np

path, t0, t1, n, out = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
cap = cv2.VideoCapture(path)
imgs = []
for k in range(n):
    t = t0 + (t1 - t0) * k / max(1, n - 1)
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * 25))
    ok, im = cap.read()
    if ok:
        imgs.append(im)
if len(imgs) % 2:
    imgs.append(np.zeros_like(imgs[0]))
rows = [np.hstack(imgs[i:i + 2]) for i in range(0, len(imgs), 2)]
cv2.imwrite(out, np.vstack(rows))
