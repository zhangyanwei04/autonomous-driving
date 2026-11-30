"""카메라·차량 상태 수신과 제어 출력 예시. 모델·학습·파일 구성은 자유입니다."""
import base64
import json
import sys
import threading
import numpy as np


# =====================
# ======= TODO ========
# =====================
from src.driving import Driver   # 우리가 만든 자율주행 코드 (src 폴더)

_driver = Driver()   # 시작할 때 한 번만 만든다


def control(rgb, speed_kmh, steering_deg, debug_metrics=None):
    """전방 카메라와 현재 차량 상태 → [목표 조향각, 목표 속도].

    입력: rgb uint8 (180, 320, 3), 현재 속도 km/h, 현재 조향각 도(음수=좌, 양수=우, ±30도=최대 조향)
    debug_metrics: 로컬 전용 지표 dict. 채점 서버에서는 None입니다.
        progress: 주행 진행률(%), lane_reward: 차선 유지율(%),
        collision_count: 충돌 횟수, traffic_violations: 신호 위반 횟수.
        디버깅에만 사용하고, 주행 판단은 RGB와 차량 상태로 구현하세요.
    출력: [목표 조향각 -30~30도, 목표 속도 0~100km/h] (입력과 같은 단위)

    앞바퀴는 바로 꺾이지 않고 최대 조향까지 약 0.3초가 걸립니다.
    원하는 모델과 제어 로직을 작성하세요. 아래는 시속 15km로 직진만 하는 통신 예시입니다.
    느린 추론 중에도 차량은 마지막 명령으로 계속 움직입니다.
    """
    # 디버깅 예시 (필요할 때 주석 해제, stdout에는 제어값만 출력):
    # if debug_metrics is not None:
    #     print(
    #         f"speed_kmh={speed_kmh:.2f}, steering_deg={steering_deg:.2f}, "
    #         f"debug_metrics={debug_metrics}",
    #         file=sys.stderr,
    #     )
    # 한 프레임 처리: 카메라 + 속도 + 조향 -> [목표 조향각(도), 목표 속도(km/h)]
    command = _driver.step(rgb, speed_kmh, steering_deg, debug_metrics)
    return command


# ==============================
# ===== 카메라 수신·제어 출력 예시 =====
# ==============================
# 이 코드도 수정할 수 있습니다. 아래 JSON 입출력 규약만 유지하세요.
# 입력 한 줄: {"rgb": Base64, "step": n, "time": 초, "speed_kmh": 속도, "steering_deg": 조향각}
# 로컬 입력에만 progress, lane_reward, collision_count, traffic_violations가 추가됩니다.
# 수신 스레드는 추론 중에도 영상을 읽고, 오래된 영상을 최신 영상으로 교체합니다.
condition = threading.Condition()
latest = None
finished = False


def receive():
    global latest, finished
    try:
        for line in sys.stdin:
            packet = json.loads(line)
            rgb = np.frombuffer(base64.b64decode(packet['rgb']), dtype=np.uint8).reshape(180, 320, 3).copy()
            metric_names = ('progress', 'lane_reward', 'collision_count', 'traffic_violations')
            debug_metrics = ({name: packet[name] for name in metric_names}
                             if all(name in packet for name in metric_names) else None)
            with condition:
                latest = (rgb, float(packet['speed_kmh']), float(packet['steering_deg']), debug_metrics)
                condition.notify()
    finally:
        with condition:
            finished = True
            condition.notify()


def main():
    global latest
    threading.Thread(target=receive, daemon=True).start()
    while True:
        with condition:
            condition.wait_for(lambda: latest is not None or finished)
            if latest is None:
                return
            observation = latest
            latest = None
        command = control(*observation)
        # stdout은 제어값 전용입니다. 로그는 print(..., file=sys.stderr)를 사용하세요.
        print(json.dumps([float(command[0]), float(command[1])], allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
