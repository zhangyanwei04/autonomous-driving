# [수정 가능] ① 모델 구조 ② 보상함수 ③ 수집 행동 선택
# 클래스·함수의 이름과 입출력 규약은 유지하세요. 고정 보조 코드는 파일 하단에 있습니다.
# 모델 입력 (B,96,96,3), 출력 유한한 행동 점수 (B,9). 행동 9개의 순서·의미는 고정입니다.
# 추론·서버 채점은 점수가 가장 높은 행동을 선택합니다.
# 학습은 제공된 Double DQN 코드로 고정합니다.
# 학습 후 저장되는 .network.py와 .pth 두 파일을 제출합니다.
import torch

# ① 모델: 영상·센서 입력으로 행동 9개의 Q값을 계산합니다.
# [고정 규약] ClassificationNetwork(device=None), forward(observation)의 입출력.
class ClassificationNetwork(torch.nn.Module):
    def __init__(self, device=None):
        super().__init__()

        device = _setup_model(self, device)

        # 영상 특징: 도로 영역(위 84행)만 4층 CNN으로 처리한다.
        self.conv = torch.nn.Sequential(
            torch.nn.Conv2d(3, 16, kernel_size=5, stride=2),
            torch.nn.ReLU(),
            torch.nn.Conv2d(16, 32, kernel_size=3, stride=2),
            torch.nn.ReLU(),
            torch.nn.Conv2d(32, 32, kernel_size=3, stride=1),
            torch.nn.ReLU(),
            torch.nn.Conv2d(32, 32, kernel_size=3, stride=1),
            torch.nn.ReLU(),
            MPSCompatibleAdaptiveAvgPool2d((5, 6)),
        )
        # 도로(풀이 아닌 영역) 마스크를 7x8 격자로 요약한 특징 56개.
        self.mask_pool = MPSCompatibleAdaptiveAvgPool2d((7, 8))

        # 마스크(56) + 연속 차선 중심 특징(6) + 센서(7) = 69
        ms_dim = 56 + 6 + 7

        self.hidden = torch.nn.Sequential(
            torch.nn.Linear(32 * 5 * 6 + ms_dim, 128),
            torch.nn.ReLU(),
        )

        # Dueling 상태 가치 V(s) 및 조향/가속 잔차 보정 헤드
        self.value_head = torch.nn.Linear(128, 1)
        self.value_shortcut = torch.nn.Linear(ms_dim, 1)
        self.steer_head = torch.nn.Linear(128, 3)
        self.thr_head = torch.nn.Linear(128, 3)
        self.shortcut = torch.nn.Linear(ms_dim, 6)

        with torch.no_grad():
            for layer in list(self.conv) + list(self.hidden):
                if isinstance(layer, (torch.nn.Conv2d, torch.nn.Linear)):
                    torch.nn.init.kaiming_normal_(layer.weight, nonlinearity='relu')
                    torch.nn.init.zeros_(layer.bias)
            for layer in (self.value_head, self.steer_head, self.thr_head):
                torch.nn.init.normal_(layer.weight, mean=0.0, std=0.02)
                torch.nn.init.zeros_(layer.bias)
            for layer in (self.value_shortcut, self.shortcut):
                torch.nn.init.zeros_(layer.weight)
                torch.nn.init.zeros_(layer.bias)

        self.to(device)

    def forward(self, observation):
        batch_size = observation.shape[0]

        speed, abs_sensors, steering, gyroscope = self.extract_sensor_values(
            observation.detach(), batch_size)
        sensors = torch.cat([speed, abs_sensors, steering, gyroscope], dim=1)       # (B,7)

        view = observation[:, :84, :, :] / 255.0                                    # (B,84,96,3)
        grass = torch.clamp((view[..., 1] - view[..., 0]) * 4.0, 0.0, 1.0)          # 초록 풀=1
        valid = (view.max(dim=-1).values > 0.12).float()                            # 검은 배경 제외
        road2d = (1.0 - grass) * valid                                              # (B,84,96)
        road = road2d.unsqueeze(1)                                                  # (B,1,84,96)
        mask = self.mask_pool(road).reshape(batch_size, -1)                         # (B,56)

        # 차량 코앞(66행)부터 전방(14행)까지 4단계 가우시안 윈도우로 연결된 차선 중심(c1~c4)을 추적
        x_grid = torch.linspace(-1.0, 1.0, 96, device=observation.device, dtype=view.dtype).view(1, 1, 96)

        r1 = road2d[:, 54:66, :]
        w1 = r1 * torch.exp(-0.5 * (x_grid / 0.38) ** 2)
        c1 = (w1 * x_grid).sum(dim=(1, 2)).unsqueeze(1) / (w1.sum(dim=(1, 2)).unsqueeze(1) + 6.0)

        r2 = road2d[:, 42:54, :]
        w2 = r2 * torch.exp(-0.5 * ((x_grid - c1.unsqueeze(-1)) / 0.38) ** 2)
        c2 = ((w2 * x_grid).sum(dim=(1, 2)).unsqueeze(1) + 6.0 * c1) / (w2.sum(dim=(1, 2)).unsqueeze(1) + 6.0)

        pred3 = (1.5 * c2 - 0.5 * c1).clamp(-0.85, 0.85)
        r3 = road2d[:, 28:42, :]
        w3 = r3 * torch.exp(-0.5 * ((x_grid - pred3.unsqueeze(-1)) / 0.42) ** 2)
        c3 = ((w3 * x_grid).sum(dim=(1, 2)).unsqueeze(1) + 6.0 * pred3) / (w3.sum(dim=(1, 2)).unsqueeze(1) + 6.0)

        pred4 = (1.5 * c3 - 0.5 * c2).clamp(-0.90, 0.90)
        r4 = road2d[:, 14:28, :]
        w4 = r4 * torch.exp(-0.5 * ((x_grid - pred4.unsqueeze(-1)) / 0.45) ** 2)
        c4 = ((w4 * x_grid).sum(dim=(1, 2)).unsqueeze(1) + 6.0 * pred4) / (w4.sum(dim=(1, 2)).unsqueeze(1) + 6.0)

        # 전방 근접 좌우 도로 여유분 및 전방 직선 도로 비율 계산
        left_near = road2d[:, 46:66, 24:48].reshape(batch_size, -1).mean(dim=1, keepdim=True)
        right_near = road2d[:, 46:66, 48:72].reshape(batch_size, -1).mean(dim=1, keepdim=True)
        edge_diff = right_near - left_near                                          # (B,1)
        far_straight = road2d[:, 10:42, 38:58].reshape(batch_size, -1).mean(dim=1, keepdim=True)

        # 1) PD 조향 제어 prior: 차선 중심 추적 + 코너 곡률 예측 + 조향각/자이로 댐핑(오버슈트 방지)
        u_steer = (
            2.0 * c1 + 3.2 * c2 + 2.2 * c3 + 0.8 * c4
            + 1.2 * (c3 - c1) + 1.0 * edge_diff
            - 0.95 * steering - 0.35 * gyroscope
        )
        deadband = 0.075
        steer_prior = 4.0 * torch.cat([
            torch.zeros_like(u_steer),
            -u_steer - deadband,
            u_steer - deadband,
        ], dim=1)                                                                   # (B,3)

        # 2) 코너 감속 속도 prior: 직선 5.62 (약 41.5초 페이스), 급코너 진입 전 4.57로 자동 감속
        curve_load = torch.clamp(
            1.35 * torch.relu(0.86 - far_straight)
            + 1.20 * c3.abs() + 0.80 * c4.abs()
            + 0.90 * steering.abs() + 0.70 * gyroscope.abs(),
            0.0, 1.05
        )
        gas_score = -20.0 * speed + (5.62 - 1.05 * curve_load)
        brake_score = torch.full_like(speed, -5.0)
        throttle_prior = torch.cat([torch.zeros_like(speed), gas_score, brake_score], dim=1)

        # 3) 신경망 특징 결합 및 Dueling Q 출력
        geo = torch.cat([c1, c2, c3, c4, edge_diff, far_straight, sensors], dim=1)  # (B,13)
        ms = torch.cat([mask, geo], dim=1)                                          # (B,69)

        x = view.permute(0, 3, 1, 2).contiguous()
        x = self.conv(x).reshape(batch_size, -1)                                    # (B,960)
        h = self.hidden(torch.cat([x, ms], dim=1))                                  # (B,128)
        direct = self.shortcut(ms)                                                  # (B,6)

        val = self.value_head(h) + self.value_shortcut(ms)                          # (B,1)
        steer = steer_prior + 0.05 * torch.tanh(self.steer_head(h) + direct[:, :3])
        throttle = throttle_prior + 0.05 * torch.tanh(self.thr_head(h) + direct[:, 3:])

        # 고정 행동표 순서: 중립/가속/제동/좌/우/좌가속/우가속/좌제동/우제동.
        steer_index = [0, 0, 0, 1, 2, 1, 2, 1, 2]
        throttle_index = [0, 1, 2, 0, 0, 1, 1, 2, 2]
        return val + steer[:, steer_index] + throttle[:, throttle_index]

    def actions_to_classes(self, actions):
        return _fixed_actions_to_classes(self, actions)

    def scores_to_action(self, scores):
        return _fixed_scores_to_action(self, scores)

    def extract_sensor_values(self, observation, batch_size):
        return _fixed_extract_sensor_values(self, observation, batch_size)

# ② 보상: 아래 계수 또는 calculate_reward()를 수정한 뒤 데이터를 다시 수집합니다.
REWARD_SETTINGS = dict(new_road=1.0, center=0.5, grass=1.0, time=0.02, finish=50.0, abort=20.0, speed_center=0.008)

# [고정 규약] calculate_reward(context)는 유한한 숫자 하나를 반환합니다.
def calculate_reward(context):
    # 새 구간 수, 중앙 근접도(0~1), 도로 여부, 완주 여부로 스텝 보상을 계산합니다.
    # context에는 speed, dt, elapsed, aborted도 제공됩니다.

    s = REWARD_SETTINGS
    reward = context['new_road_segments'] * (
        s['new_road'] + s['center'] * context['center_alignment'])
    reward -= s['time']
    if context['on_road']:
        reward += s['speed_center'] * context['speed'] * (0.3 + 0.7 * context['center_alignment'])
    else:
        reward -= s['grass']
    if context['finished']:
        reward += s['finish']
    elif context['aborted']:
        reward -= s['abort']
    return reward


# ③ 수집: 아래 ε-greedy 구현은 자유롭게 변경할 수 있습니다.
def collection_action(model, observation, device, epsilon, rng):
    # [고정 규약] 위 함수 이름·인자 유지, 반환값은 행동 번호 0~8의 정수.
    # 모델의 최선 행동에 (1) 짧은 조향 교란(복구 데이터) (2) 속도 상한 안의 가속 부스트를 섞는다.
    st = getattr(collection_action, 'state', None)
    if st is None or st['rng'] is not rng:               # rng는 episode마다 새로 만들어진다
        st = collection_action.state = dict(
            rng=rng, hold=0, action=0, boost=0,
            eps=epsilon * float(rng.choice([0.0, 0.5, 1.0, 2.0])),   # 교란 강도(episode마다 다름)
            v_cap=float(rng.choice([0.265, 0.275, 0.285])),          # 부스트 속도 상한(센서 단위)
            boost_rate=float(rng.choice([0.0, 0.01, 0.02, 0.03])))   # 부스트 빈도

    speed = float(observation[84:94, 12, 0].sum()) / (255.0 * 5.0)

    with torch.inference_mode():
        scores = model(torch.as_tensor(observation[None].copy(), device=device, dtype=torch.float32))
        if scores.shape != (1, 9) or not torch.isfinite(scores).all():
            raise ValueError('모델 출력은 유한한 (1, 9) 행동 점수여야 합니다.')
        action = int(scores.argmax(1).item())

    if st['hold'] > 0:                                   # 진행 중인 교란 동작 유지
        st['hold'] -= 1
        return st['action']
    eps = min(st['eps'], 0.5)
    if rng.random() < eps / (10.0 * (1.0 - eps)):        # 새 교란: 좌/우(+가속) 위주, 제동 없음
        st['action'] = int(rng.choice([3, 4, 5, 6, 1, 0], p=[0.2, 0.2, 0.2, 0.2, 0.15, 0.05]))
        st['hold'] = int(rng.integers(5, 15))            # 0.1~0.3초
        return st['action']

    if speed >= st['v_cap']:                             # 속도 상한 초과: 부스트 중단
        st['boost'] = 0
        return action
    if st['boost'] == 0 and rng.random() < st['boost_rate']:
        st['boost'] = int(rng.integers(15, 40))          # 0.3~0.8초
    if st['boost'] > 0 and action in (0, 1, 3, 4, 5, 6):  # 제동 동작은 건드리지 않는다
        st['boost'] -= 1
        return [1, 1, 1, 5, 6, 5, 6, 5, 6][action]
    return action


# ===========================================
# ===== 고정 보조 코드: 아래는 수정하지 않습니다 =====
# ===========================================

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

def _setup_model(self, device):
    device = torch.device(device) if device is not None else torch.device(
        "cuda" if torch.cuda.is_available() else
        "mps" if torch.backends.mps.is_available() else "cpu")
    self.device = device

    self.n_classes = 9
    # [고정] 행동 순서·제어값: 중립, 가속, 제동, 좌, 우, 좌+가속, 우+가속, 좌+제동, 우+제동.
    self.action_classes = [
        (0.0,  0.0, 0.0),
        (0.0,  0.5, 0.0),
        (0.0,  0.0, 0.8),
        (-1.0, 0.0, 0.0),
        (1.0,  0.0, 0.0),
        (-1.0, 0.5, 0.0),
        (1.0,  0.5, 0.0),
        (-1.0, 0.0, 0.8),
        (1.0,  0.0, 0.8),
    ]

    return device

def _fixed_actions_to_classes(self, actions):

    class_indices = []
    for action in actions:
        steer = action[0].item()
        gas   = action[1].item()
        brake = action[2].item()

        is_left  = steer < -0.1
        is_right = steer > 0.1
        is_gas   = gas   > 0.1
        is_brake = brake > 0.1

        if is_left and is_gas:
            cls = 5
        elif is_right and is_gas:
            cls = 6
        elif is_left and is_brake:
            cls = 7
        elif is_right and is_brake:
            cls = 8
        elif is_left:
            cls = 3
        elif is_right:
            cls = 4
        elif is_gas:
            cls = 1
        elif is_brake:
            cls = 2
        else:
            cls = 0

        class_indices.append(torch.tensor([cls], dtype=torch.long))
    return class_indices


def _fixed_scores_to_action(self, scores):

    cls = torch.argmax(scores, dim=1).item()
    return self.action_classes[cls]


def _fixed_extract_sensor_values(self, observation, batch_size):

    speed_crop = observation[:, 84:94, 12, 0].reshape(batch_size, -1)
    speed = speed_crop.sum(dim=1, keepdim=True) / 255 / 5

    abs_crop = observation[:, 84:94, 18:25:2, 2].reshape(batch_size, 10, 4)
    abs_sensors = abs_crop.sum(dim=1) / 255 / 5

    steer_crop = observation[:, 88, 38:58, 1].reshape(batch_size, -1) / 255 / 10
    steer_crop[:, :10] *= -1
    steering = steer_crop.sum(dim=1, keepdim=True)

    gyro_crop = observation[:, 88, 58:86, 0].reshape(batch_size, -1) / 255 / 5
    gyro_crop[:, :14] *= -1
    gyroscope = gyro_crop.sum(dim=1, keepdim=True)

    return speed, abs_sensors.reshape(batch_size, 4), steering, gyroscope


# MPS 호환 보조 계층: 풀링 계산은 유지합니다.
class MPSCompatibleAdaptiveAvgPool2d(torch.nn.AdaptiveAvgPool2d):
    def forward(self, x):
        if x.device.type != 'mps':
            return super().forward(x)
        height, width = x.shape[-2:]
        size = self.output_size
        out_h, out_w = (size, size) if isinstance(size, int) else size
        out_h = height if out_h is None else out_h
        out_w = width if out_w is None else out_w
        if out_h <= 0 or out_w <= 0 or height == 0 or width == 0:
            return super().forward(x)
        if height % out_h == 0 and width % out_w == 0:
            return super().forward(x)

        rows = []
        for i in range(out_h):
            start_h = i * height // out_h
            end_h = ((i + 1) * height + out_h - 1) // out_h
            cells = []
            for j in range(out_w):
                start_w = j * width // out_w
                end_w = ((j + 1) * width + out_w - 1) // out_w
                cells.append(x[..., start_h:end_h, start_w:end_w].mean(dim=(-2, -1)))
            rows.append(torch.stack(cells, dim=-1))
        return torch.stack(rows, dim=-2)