# AI and Autonomous Driving

AI and Autonomous Driving (Fall 2026) 수업의 과제 1–3을 정리했다. 폴더마다 README에 방법과 결과가 있다.

| 과제 | 주제 | 방법 | 결과 |
|---|---|---|---|
| [과제 1](assignment1) | Imitation learning | 사람 운전 데이터를 따라 하는 4층 CNN + Dropout | 서버 최고 랩타임 43.72초 |
| [과제 2](assignment2) | Reinforcement learning | 차선 추적과 PD 제어를 Q값의 바탕으로 쓴 Dueling Double DQN, 보상 함수와 탐색 방법 수정 | 서버 최고 랩타임 40.06초 |
| [과제 3](assignment3) | 앞 카메라만으로 달리는 자율주행 | 인식, 차량 추적, A* 경로 계획, 상태 기계, Stanley 제어 | 로컬 96개 맵 중앙값 113.4초 (서버 결과는 제출 후 추가) |

각 폴더에는 내가 바꾸거나 새로 만든 파일만 넣었다. 시뮬레이터, 수집한 데이터, 교수님이 준 나머지 코드는 넣지 않았다. 실행하려면 교수님이 준 과제 폴더에 해당 파일을 덮어쓰면 된다.
