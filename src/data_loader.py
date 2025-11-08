import torch
from torch.utils.data import Dataset, DataLoader
from datasets import load_dataset
from transformers import AutoTokenizer
import os

class TextDataset(Dataset):
    def __init__(self, texts, tokenizer, max_length=512):
        self.texts = texts
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = self.texts[idx]
        
        # 确保文本是字符串
        if not isinstance(text, str):
            text = str(text)
        
        # 分词 - 使用更简单的方法
        tokens = self.tokenizer.encode(
            text,
            max_length=self.max_length,
            truncation=True,
            padding=False  # 不在这里填充，稍后统一处理
        )
        
        # 转换为tensor
        tokens = torch.tensor(tokens, dtype=torch.long)
        
        # 对于语言建模，输入和标签相同但偏移一位
        # 输入: [token1, token2, ..., token_n-1]
        # 标签: [token2, token3, ..., token_n]
        if len(tokens) > 1:
            input_ids = tokens[:-1]
            labels = tokens[1:]
        else:
            # 如果序列太短，重复token
            input_ids = tokens
            labels = tokens
        
        return {
            'input_ids': input_ids,
            'labels': labels
        }

def collate_fn(batch, pad_token_id, max_length):
    """自定义批处理函数，确保所有序列长度相同"""
    input_ids = [item['input_ids'] for item in batch]
    labels = [item['labels'] for item in batch]
    
    # 找到批次中最长的序列
    max_len = min(max_length, max(len(seq) for seq in input_ids))
    
    # 填充所有序列到相同长度
    padded_input_ids = []
    padded_labels = []
    
    for i, (inp, lbl) in enumerate(zip(input_ids, labels)):
        # 确保输入和标签长度相同
        min_len = min(len(inp), len(lbl))
        inp = inp[:min_len]
        lbl = lbl[:min_len]
        
        # 填充
        if len(inp) < max_len:
            pad_len = max_len - len(inp)
            inp = torch.cat([inp, torch.full((pad_len,), pad_token_id)])
            lbl = torch.cat([lbl, torch.full((pad_len,), pad_token_id)])
        else:
            inp = inp[:max_len]
            lbl = lbl[:max_len]
        
        padded_input_ids.append(inp)
        padded_labels.append(lbl)
    
    return {
        'input_ids': torch.stack(padded_input_ids),
        'labels': torch.stack(padded_labels)
    }

def get_tiny_shakespeare_data():
    """加载Tiny Shakespeare数据集"""
    dataset = load_dataset('tiny_shakespeare', trust_remote_code=True)
    
    train_texts = dataset['train']['text']
    val_texts = dataset['validation']['text']
    
    return train_texts, val_texts

def get_tokenizer():
    """创建分词器并设置pad_token"""
    # 使用GPT2的分词器
    tokenizer = AutoTokenizer.from_pretrained('gpt2')
    
    # 确保有pad_token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    return tokenizer

def get_dataloaders(config):
    """获取数据加载器"""
    
    # 加载数据
    if config.dataset_name == 'tiny_shakespeare':
        train_texts, val_texts = get_tiny_shakespeare_data()
    else:
        raise ValueError(f"Unsupported dataset: {config.dataset_name}")
    
    # 初始化分词器
    tokenizer = get_tokenizer()
    
    # 创建数据集
    train_dataset = TextDataset(train_texts, tokenizer, config.max_seq_len)
    val_dataset = TextDataset(val_texts, tokenizer, config.max_seq_len)
    
    # 创建自定义collate函数
    from functools import partial
    collate = partial(collate_fn, 
                     pad_token_id=tokenizer.pad_token_id,
                     max_length=config.max_seq_len)
    
    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset, 
        batch_size=config.batch_size, 
        shuffle=True,
        num_workers=0,
        collate_fn=collate
    )
    
    val_loader = DataLoader(
        val_dataset, 
        batch_size=config.batch_size, 
        shuffle=False,
        num_workers=0,
        collate_fn=collate
    )
    
    return train_loader, val_loader, len(tokenizer)