#!/bin/bash

# 设置环境
export PYTHONPATH=$PYTHONPATH:$(pwd)/src

# 创建虚拟环境（可选）
# python -m venv transformer_env
# source transformer_env/bin/activate

# 安装依赖
pip install -r requirements.txt

# 训练模型
python src/train.py

# 运行消融实验（可选）
# python src/ablation_study.py

echo "Training completed!"