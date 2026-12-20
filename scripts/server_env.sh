# 在项目根目录 source，不向共用环境安装包
export PY=/home/root123/lhf/FAST/.venv/alfworld/bin/python
export ALFWORLD_DATA=/home/root123/.cache/alfworld
export QWEN_DIR=/home/root123/lhf/FL_Multi_Agent/Qwen2.5_7b_Instruct
export PYTHONPATH="$PWD/src:$PWD/.venv/overlay:/home/root123/lhf/FAST/alfworld"
export HF_HUB_OFFLINE=1 PYTHONHASHSEED=0 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
