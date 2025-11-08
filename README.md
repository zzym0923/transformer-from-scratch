# Transformer from Scratch

本项目实现了完整的Transformer架构，包括多头自注意力、位置编码、前馈网络等核心组件，并在小规模文本数据上进行训练验证。

## 项目结构
transformer-from-scratch/
├── src/ # 源代码
│ ├──ablation_study.py # 消融实验实现
│ ├── model.py # Transformer模型实现
│ ├── train.py # 训练脚本
│ ├── config.py # 配置类
│ ├── data_loader.py # 数据加载
│ └── utils.py # 工具函数
├── configs/ # 配置文件
├── scripts/ # 运行脚本
├── checkpoints/ # 模型保存
├── results/ # 模型实验结果
├── XIAORONGresults/ # 消融实验结果
└── data/ # 数据集

## 快速开始

### 环境配置

```bash
# 克隆项目
git clone <repository-url>
cd transformer-from-scratch

# 安装依赖
pip install -r requirements.txt

训练模型
# 使用默认配置训练
bash scripts/run.sh

# 或直接运行
python src/train.py

复现实验
# 设置随机种子确保可复现性
python src/train.py --seed 42

硬件要求
最低配置: 8GB RAM, NVIDIA GPU with 4GB VRAM
推荐配置: 16GB RAM, NVIDIA GPU with 8GB+ VRAM
测试环境: RTX 3080, 16GB RAM, Ubuntu 20.04

实现特性
核心组件
✅ Multi-Head Self-Attention
✅ Position-wise Feed Forward Networks
✅ Residual Connections + Layer Normalization
✅ Sinusoidal Positional Encoding
✅ Encoder & Decoder Architecture

训练特性

✅ AdamW Optimizer with Weight Decay
✅ Cosine Learning Rate Scheduling
✅ Gradient Clipping
✅ Mixed Precision Training
✅ Model Checkpointing
实验功能

✅ Training/Validation Loss Tracking
✅ Perplexity Calculation
✅ Training Curves Visualization
✅ Ablation Study Support

实验结果
训练完成后，结果将保存在 results/ 目录：
training_curves.png: 训练和验证的损失/困惑度曲线
模型检查点保存在 checkpoints/ 目录


扩展功能

计划实现的扩展功能：
相对位置编码
稀疏注意力机制
模型蒸馏
多GPU训练支持

参考文献
[1] Vaswani, A., et al. "Attention is all you need." NeurIPS 2017.


这个完整的实现包含了作业要求的所有核心组件，并且具有良好的代码结构和文档。您可以根据需要调整超参数或扩展功能。要运行代码，只需执行：

```bash
bash scripts/run.sh