"""차 검출 2단계 CNN (PyTorch 학습용). 과제 1, 2 의 network.py 랑 같은 역할
주행할 때는 torch 없이 src/detector.py 의 TinyCNN(numpy) 이 같은 계산을 한다
입력: 32x32 로 잘라서 바꾼 후보 그림 (밝기만 맞춘 것) + 박스 모양/거리/날씨 특징 10개
출력: 차종 점수 8개 (0번 = 배경) + 박스 보정값 4개 (dx, dy, dw, dh)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

NUM_GEO = 10        # 박스 특징 6개 + 날씨 one-hot 4개 (src/detector.py 의 NUM_GEO 랑 같아야 함)
NUM_CLASSES = 8     # 배경 + 차종 7개


class Net(nn.Module):
    """numpy 쪽 TinyCNN 이랑 구조가 똑같아야 한다"""

    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv2d(3, 16, 3, padding=1)
        self.c2 = nn.Conv2d(16, 32, 3, padding=1)
        self.c3 = nn.Conv2d(32, 64, 3, padding=1)
        self.fc = nn.Linear(64 * 4 * 4 + NUM_GEO, 128)
        self.cls = nn.Linear(128, NUM_CLASSES)     # 분류 head (softmax)
        self.box = nn.Linear(128, 4)               # 박스 보정 head (box regressor)

    def forward(self, x, geo):
        x = F.max_pool2d(F.relu(self.c1(x)), 2)
        x = F.max_pool2d(F.relu(self.c2(x)), 2)
        x = F.max_pool2d(F.relu(self.c3(x)), 2)
        f = F.relu(self.fc(torch.cat([x.flatten(1), geo], 1)))
        return self.cls(f), self.box(f)
