"""과제 3 자율주행 코드 모음 (과제 1, 2 처럼 src/ 에 모음)

달릴 때 쓰는 것 (controller.py -> driving.Driver)
camera.py         카메라 숫자, 좌표 바꾸기 (IPM)
segment.py        색으로 픽셀 나누기 (도로/풀/흰선/기타)
road.py           위에서 본 지도로 도로 중앙선, 도로 폭, 정지선 찾기 (L6)
detector.py       차와 신호등 찾기 (L7), .pth 를 torch 없이 읽기
planner.py        다른 차 기억하기, 격자 그래프에서 A* 로 갈 길 찾기 (L8 motion planning)
behavior.py       상태 기계로 행동 고르기, 신호 지키기 (L8 behavior planning, L3 CAL)
team_perception.py 팀원이 만든 인식 모델(../perception, ../models/*.onnx)을 붙인다 (이 버전의 기본)
driving.py        위의 것들을 묶어서 [조향, 속도] 를 만든다 (L3 CAL, L5 Stanley 제어)

학습/평가할 때만 쓰는 것 (scripts/ 에서 부른다)
network.py        CNN 구조 (PyTorch)
configuration.py  configs/config.yaml 읽기, 최근 모델 고르기
sdc_wrapper.py    시뮬레이터 정답 정보(정답 박스, 정답 운전) 꺼내기
"""
