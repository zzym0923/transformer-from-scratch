import torch
import os

class Config:
    def __init__(self):
        # 模型参数
        self.model_type = 'transformer_lm'
        self.d_model = 128
        self.num_heads = 4
        self.num_layers = 2
        self.d_ff = 512
        self.dropout = 0.1
        self.max_seq_len = 256
        
        # 训练参数
        self.batch_size = 16  # 减小batch_size以避免内存问题
        self.num_epochs = 20  # 减少epochs以加快训练
        self.learning_rate = 3e-4
        self.weight_decay = 0.01
        self.max_grad_norm = 1.0
        
        # 数据参数
        self.dataset_name = 'tiny_shakespeare'
        self.vocab_size = 10000
        self.pad_idx = 0  # 这个会在数据加载器中设置
        
        # 设备设置
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.use_amp = False  # 在CPU上关闭混合精度
        
        # 日志和保存
        self.log_interval = 10  # 更频繁地记录
        self.save_interval = 5
        self.seed = 42
        
        # 路径设置
        self.base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.data_dir = os.path.join(self.base_dir, 'data')
        self.checkpoint_dir = os.path.join(self.base_dir, 'checkpoints')
        self.result_dir = os.path.join(self.base_dir, 'results')
        
        # 创建目录
        os.makedirs(self.data_dir, exist_ok=True)
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        os.makedirs(self.result_dir, exist_ok=True)