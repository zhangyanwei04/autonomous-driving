"""행동 계획 (Lecture 8 의 behavior planning, p16, p53-59)
지금 어떤 행동을 할지 유한 상태 기계(FSM)로 정한다.
  SignalFSM  : 신호등 앞에서 감속하고, 멈춘 뒤 출발한다 (L8 p55 예시와 같은 흐름)
  BehaviorFSM: 그냥 달리기 / 비켜가기 / 앞차 따라가기 / 정지 / 긴급 정지 중 하나를 고르고 목표 속도를 낸다
"""
import math
import os
from .camera import FRONT_FROM_CAM
from .planner import V_CRUISE

SIGNAL_RANGE = 70.0    # 이것보다 먼 신호등은 무시 (m)
THETA2 = 0.12          # 차 따라가기 식 계수
FOLLOW_MIN_GAP = 7.0   # 앞차와 이만큼 떨어지면 앞차 속도로 간다 (m)
FOLLOW_RANGE = 35.0    # 이 거리 안에 내 길을 막는 차가 있으면 따라가기 상태 (m)
FOLLOW_STOP_GAP = 4.0  # 이 거리면 완전히 선다 (m)
MATCH_LEAD = os.environ.get('A3_MATCH_LEAD', '1') == '1'
CURVE_GAP = os.environ.get('A3_CURVE_GAP', '0') == '1'   # 급커브에서 앞차 간격 더 두기 (끔)
CURVE_GAP_EXTRA = 5.0                                     # 더 두는 간격 (m)
# 정지선 앞에서 설 때 감속도 (m/s^2). 어차피 서서 기다려야 하니까 일찍, 부드럽게 줄여도 손해가 적다
A_STOP = float(os.environ.get('A3_A_STOP', '10.0'))
# 반응 시간 (초): 그림을 받고 계산해서 명령이 실제로 먹기까지 걸리는 시간 (실시간에서 약 0.05~0.1초)
# 그동안은 지금 속도로 간다고 보고, 남은 거리에서 v * REACT 를 뺀다
REACT = float(os.environ.get('A3_REACT', '0.1'))
# 정지선 앞에 다 선 뒤에 조금이라도 다시 가면, 명령이 늦게 먹어서 선을 넘을 때가 있었다
# 그래서 다 섰으면 속도를 0 으로 두고, 정지선보다 조금 앞에 서게 한다
STOP_HOLD = os.environ.get('A3_STOP_HOLD', '1') == '1'
STOP_MARGIN = float(os.environ.get('A3_STOP_MARGIN', '0.5'))   # 정지선보다 이만큼 앞에 선다 (m)


def follow_speed(gap, lead_vel=0.0):
    """L3 의 차 따라가기 식: v = vmax (1 - exp(-θ2 (간격 - 최소 간격)))
    MATCH_LEAD: 최소 간격에서 0 대신 앞차 속도로 간다.
    서 버리면 옆으로 빠져나갈 수 없어서, 같이 움직이면서 비켜간다.
    최소 간격보다 가까우면 FOLLOW_STOP_GAP 까지 줄이면서 선다"""
    if not MATCH_LEAD:
        return max(0.0, V_CRUISE * (1.0 - math.exp(-THETA2 * gap + THETA2 * FOLLOW_MIN_GAP)))
    vl = min(max(lead_vel, 0.0), V_CRUISE)
    if gap >= FOLLOW_MIN_GAP:
        return vl + (V_CRUISE - vl) * (1.0 - math.exp(-THETA2 * (gap - FOLLOW_MIN_GAP)))
    return vl * max(gap - FOLLOW_STOP_GAP, 0.0) / (FOLLOW_MIN_GAP - FOLLOW_STOP_GAP)


class SignalFSM:
    """신호등 상태 기계 (L8 p55)
    규칙: 처음엔 빨간불, 차 앞이 정지선 15m 안에 들어오면 3초 뒤 초록불.
    상태
      no_signal    : 앞에 신호등이 없다 -> 그냥 달린다
      approach     : 빨간불을 봤는데 정지선은 아직 못 찾았다 -> 신호등 18m 앞에 선다고 보고 감속
      stop_at_line : 정지선을 찾았다 -> 정지선 앞에 서도록 감속하고, 서서 기다린다
      go           : 초록불을 봤거나 정지선 15m 안에 들어온 뒤 3.4초 지났다 -> 출발
      passed       : 신호등을 지나갔다"""

    def __init__(self):
        self.state = 'no_signal'
        self.passed = False
        self.reset_line()
        self.red_t = -99.0
        self.green_t = -99.0
        self.green_n = 0
        self.light_x = None
        self.light_odo = 0.0
        self.light_t = -99.0
        self.rearm_n = 0

    def reset_line(self):
        self.line_s = None
        self.line_odo = 0.0
        self.line_n = 0
        self.near_t = None
        self.go = False

    def update(self, t, odo, light, line_s):
        """반환: (서야 하는 남은 거리 또는 None, 상태)"""
        stop, state = self.transition(t, odo, light, line_s)
        self.state = state
        return stop, state

    def transition(self, t, odo, light, line_s):
        if light is not None and light['X'] > SIGNAL_RANGE:
            light = None          # 너무 먼 신호등은 무시 (다른 도로의 신호등일 수 있다)
        if self.passed:
            # 지나갔다고 봤는데 앞에 빨간불이 계속 보이면 잘못 본 것 -> 다시 지킨다
            red_ahead = light is not None and light['state'] == 'red' and light['X'] > 20.0
            self.rearm_n = self.rearm_n + 1 if red_ahead else 0
            if self.rearm_n < 5:
                return None, 'passed'
            self.__init__()
        if light is not None:
            if light['state'] == 'red':
                self.red_t = t
                self.green_n = 0
            else:
                self.green_n += 1
                if self.green_n >= 2:
                    self.green_t = t
            self.light_x, self.light_odo, self.light_t = light['X'], odo, t
        light_now = None if self.light_x is None else self.light_x - (odo - self.light_odo)
        if light_now is not None and t - self.light_t > 8.0:
            light_now = None                         # 너무 오래전에 본 신호등은 잊는다
        # 정지선은 신호등보다 12~18m 앞에 있다 -> 신호등 거리와 맞는 흰 띠만 정지선으로 믿는다
        if line_s is not None and light_now is not None and 4.0 <= light_now - line_s <= 30.0:
            self.line_n += 1
            if self.line_n >= 3:                     # 3번은 봐야 믿는다
                self.line_s, self.line_odo = line_s, odo
        line_now = None if self.line_s is None else self.line_s - (odo - self.line_odo)
        # 지나갔는지
        if light_now is not None and light_now < 3.0:
            self.passed = True
            return None, 'passed'
        if line_now is not None and line_now < -3.0:
            if self.light_t > t - 12.0:
                self.passed = True
                return None, 'passed'
            self.reset_line()                         # 신호등 없이 본 선이면 무시
            line_now = None
        if line_now is not None and line_now - FRONT_FROM_CAM <= 14.5 and self.near_t is None:
            self.near_t = t                          # 이때부터 3초 뒤 초록불
        green = self.green_t > self.red_t and t - self.green_t < 1.0
        if green or self.go or (self.near_t is not None and t - self.near_t > 3.4):
            self.go = True                           # 한 번 초록이면 다시 빨강 안 됨
            return None, 'go'
        if line_now is not None:
            return line_now - FRONT_FROM_CAM - 0.8, 'stop_at_line'
        if light_now is not None and self.red_t > t - 3.0:
            # 정지선은 신호등보다 12~18m 앞. 안전하게 18m 앞이라고 본다
            return light_now - 18.0 - FRONT_FROM_CAM - 0.8, 'approach'
        return None, 'no_signal'


class BehaviorFSM:
    """행동 상태 기계 (L8 p53-59, L3 CAL 의 세로 제어 상태)
    상태: track_speed        그냥 달리기
          change_lane        옆 차선으로 비켜가기
          follow_leader      앞차 따라가기
          decelerate_to_stop 빨간불: 정지선 앞에서 감속
          stop               빨간불: 정지선 앞에 서 있다
          emergency_stop     긴급 정지
    입력: 인식 결과 (affordance) - 막힌 길, 앞차 간격과 속도, 정지선까지 거리, 위험한 차
    전이: 매 프레임 켜져 있는 상태들 중 목표 속도가 가장 낮은 상태로 간다.
          속도가 같으면 긴급 정지 > 빨간불 > 따라가기 > 비켜가기 > 그냥 달리기 순서
    출력: 상태와 목표 속도 (m/s)"""
    PRIORITY = {'emergency_stop': 0, 'decelerate_to_stop': 1, 'stop': 1, 'follow_leader': 2,
                'change_lane': 3, 'track_speed': 4}

    def __init__(self):
        self.state = 'track_speed'

    def step(self, aff, v, sharp=False):
        cands = [('track_speed', aff['cruise_speed'])]
        if aff['pass_speed'] is not None:
            cands.append(('change_lane', min(aff['pass_speed'], aff['cruise_speed'])))
        if aff['lead_gap'] is not None and aff['lead_gap'] < FOLLOW_RANGE:
            gap = aff['lead_gap'] - v * REACT
            if CURVE_GAP and sharp:
                gap -= CURVE_GAP_EXTRA            # 급커브에서는 앞차와 더 떨어진다
            cands.append(('follow_leader', min(follow_speed(gap, aff['lead_speed']), aff['cruise_speed'])))
        if aff['red_light']:
            stop_dist = max(aff['stop_dist'], 0.0)
            name = 'stop' if v < 0.3 and stop_dist < 1.0 else 'decelerate_to_stop'
            if STOP_HOLD and name == 'stop':
                cands.append((name, 0.0))
            else:
                cands.append((name, math.sqrt(2 * A_STOP * max(stop_dist - STOP_MARGIN - v * REACT, 0.0))))
        if aff['hazard_speed'] is not None:
            cands.append(('emergency_stop', aff['hazard_speed']))
        self.state, speed = min(cands, key=lambda c: (round(c[1], 3), self.PRIORITY[c[0]]))
        return self.state, speed
