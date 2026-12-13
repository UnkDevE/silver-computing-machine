#/bin/sh

ulimit -n 2048
source ./.venv/bin/activate
# export ONEDNN_VERBOSE=all # for debugging convolutions
export PYTORCH_NO_CUDA_MEMORY_CACHING=1
export HIP_VISIBLE_DEVICES=0 
JAX_PLATFORM_NAME='cpu' PYTHON_GIL=0 python main.py $0 $1 
