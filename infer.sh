#!/bin/bash
# 使用训练时相同的 conda 环境运行推理
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate mini
python inference.py "$@"
