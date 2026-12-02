"""controller.py 를 실행하기 전에 준비하는 파일 (launch.py 의 CONTROLLER 가 이 파일을 실행한다)

numpy 계산을 스레드 1개로 정한다. 우리 계산은 작은 행렬이 많아서 1개가 더 빨랐다.
numpy 를 import 하기 전에 정해야 해서 여기서 한다.
"""
import os
import runpy
import sys

for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(name, '1')

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
sys.argv[0] = os.path.join(HERE, 'controller.py')
runpy.run_path(sys.argv[0], run_name='__main__')
