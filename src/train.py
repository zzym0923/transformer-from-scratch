import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torch.optim as optim
from model import TransformerLM, Transformer
from data_loader import TextDataset, get_dataloaders
from config import Config
from utils import save_checkpoint, load_checkpoint, plot_training_curves
import os
import time
import math

class Trainer:
    def __init__(self, config, model, train_loader, val_loader=None):
        self.config = config
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        
        self.optimizer = optim.AdamW(
            model.parameters(), 
            lr=config.learning_rate,
            weight_decay=config.weight_decay
        )
        
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, 
            T_max=config.num_epochs
        )
        
        self.criterion = nn.CrossEntropyLoss(ignore_index=config.pad_idx)
        self.scaler = torch.cuda.amp.GradScaler() if config.use_amp else None
        
        self.train_losses = []
        self.val_losses = []
        self.train_ppls = []
        self.val_ppls = []
    
    def train_epoch(self, epoch):
        self.model.train()
        total_loss = 0
        total_tokens = 0
        
        for batch_idx, batch in enumerate(self.train_loader):
            src, tgt = batch['input_ids'], batch['labels']
            src, tgt = src.to(self.config.device), tgt.to(self.config.device)
            
            self.optimizer.zero_grad()
            
            if self.config.use_amp:
                with torch.cuda.amp.autocast():
                    output = self.model(src)
                    loss = self.criterion(
                        output.view(-1, output.size(-1)), 
                        tgt.view(-1)
                    )
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                output = self.model(src)
                loss = self.criterion(
                    output.view(-1, output.size(-1)), 
                    tgt.view(-1)
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm)
                self.optimizer.step()
            
            total_loss += loss.item() * src.size(0)
            total_tokens += src.size(0)
            
            if batch_idx % self.config.log_interval == 0:
                current_loss = loss.item()
                ppl = math.exp(current_loss)
                print(f'Epoch: {epoch:03d} | Batch: {batch_idx:03d} | '
                      f'Loss: {current_loss:.4f} | PPL: {ppl:.4f}')
        
        avg_loss = total_loss / total_tokens
        avg_ppl = math.exp(avg_loss)
        
        self.train_losses.append(avg_loss)
        self.train_ppls.append(avg_ppl)
        
        return avg_loss, avg_ppl
    
    def validate(self, epoch):
        if self.val_loader is None:
            return None, None
            
        self.model.eval()
        total_loss = 0
        total_tokens = 0
        
        with torch.no_grad():
            for batch in self.val_loader:
                src, tgt = batch['input_ids'], batch['labels']
                src, tgt = src.to(self.config.device), tgt.to(self.config.device)
                
                output = self.model(src)
                loss = self.criterion(
                    output.view(-1, output.size(-1)), 
                    tgt.view(-1)
                )
                
                total_loss += loss.item() * src.size(0)
                total_tokens += src.size(0)
        
        avg_loss = total_loss / total_tokens
        avg_ppl = math.exp(avg_loss)
        
        self.val_losses.append(avg_loss)
        self.val_ppls.append(avg_ppl)
        
        print(f'Validation | Epoch: {epoch:03d} | '
              f'Loss: {avg_loss:.4f} | PPL: {avg_ppl:.4f}')
        
        return avg_loss, avg_ppl
    
    def train(self):
        print("Starting training...")
        best_val_ppl = float('inf')
        
        for epoch in range(1, self.config.num_epochs + 1):
            start_time = time.time()
            
            train_loss, train_ppl = self.train_epoch(epoch)
            val_loss, val_ppl = self.validate(epoch)
            
            self.scheduler.step()
            
            epoch_time = time.time() - start_time
            
            print(f'Epoch: {epoch:03d} | Time: {epoch_time:.2f}s | '
                  f'LR: {self.scheduler.get_last_lr()[0]:.6f}')
            print('-' * 60)
            
            # 保存最佳模型
            if val_ppl and val_ppl < best_val_ppl:
                best_val_ppl = val_ppl
                save_checkpoint({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'scheduler_state_dict': self.scheduler.state_dict(),
                    'train_loss': train_loss,
                    'val_loss': val_loss,
                    'train_ppl': train_ppl,
                    'val_ppl': val_ppl
                }, self.config.checkpoint_dir, 'best_model.pth')
            
            # 定期保存检查点
            if epoch % self.config.save_interval == 0:
                save_checkpoint({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'scheduler_state_dict': self.scheduler.state_dict(),
                    'train_loss': train_loss,
                    'val_loss': val_loss,
                    'train_ppl': train_ppl,
                    'val_ppl': val_ppl
                }, self.config.checkpoint_dir, f'checkpoint_epoch_{epoch}.pth')
        
        # 绘制训练曲线
        plot_training_curves(self.train_losses, self.val_losses, 
                           self.train_ppls, self.val_ppls, 
                           self.config.result_dir)

def main():
    config = Config()
    
    # 设置随机种子
    torch.manual_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(config.seed)
    
    # 创建数据加载器
    from data_loader import get_dataloaders
    train_loader, val_loader, vocab_size = get_dataloaders(config)
    
    # 初始化模型
    if config.model_type == 'transformer_lm':
        model = TransformerLM(
            vocab_size=vocab_size,
            d_model=config.d_model,
            num_heads=config.num_heads,
            num_layers=config.num_layers,
            d_ff=config.d_ff,
            dropout=config.dropout
        )
    else:
        model = Transformer(
            vocab_size=vocab_size,
            d_model=config.d_model,
            num_heads=config.num_heads,
            num_layers=config.num_layers,
            d_ff=config.d_ff,
            dropout=config.dropout
        )
    
    model = model.to(config.device)
    print(f"Model has {sum(p.numel() for p in model.parameters()):,} parameters")
    
    # 训练模型
    trainer = Trainer(config, model, train_loader, val_loader)
    trainer.train()

if __name__ == "__main__":
    main()