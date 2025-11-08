#消融实验

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torch.optim as optim
from model import TransformerLM
from data_loader import get_dataloaders
from config import Config
import time
import math
import os
import matplotlib.pyplot as plt
import numpy as np


class AblationStudy:
    def __init__(self):
        self.results = {}
        self.config = Config()
        
        # 基础配置（所有实验共享）
        self.base_config = {
            'batch_size': 8,
            'max_seq_len': 128,
            'num_epochs': 10,
            'learning_rate': 3e-4,
            'log_interval': 20,
            'device': torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        }
    
    def run_experiment(self, experiment_name, config_modifications):
        """运行单个消融实验"""
        print(f"\n开始消融实验: {experiment_name}")
        print("=" * 60)
        
        # 创建配置
        config = Config()
        
        # 应用基础配置
        for key, value in self.base_config.items():
            setattr(config, key, value)
        
        # 应用实验特定的修改
        for key, value in config_modifications.items():
            setattr(config, key, value)
        
        # 设置随机种子确保可重复性
        torch.manual_seed(42)
        
        # 获取数据
        train_loader, val_loader, vocab_size = get_dataloaders(config)
        
        # 更新pad_idx
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained('gpt2')
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        config.pad_idx = tokenizer.pad_token_id
        
        print(f"实验配置:")
        print(f"- 模型维度: {config.d_model}")
        print(f"- 注意力头数: {config.num_heads}") 
        print(f"- 层数: {config.num_layers}")
        print(f"- 前馈网络维度: {config.d_ff}")
        print(f"- Dropout: {config.dropout}")
        print(f"- 词汇表大小: {vocab_size}")
        
        # 创建模型
        model = TransformerLM(
            vocab_size=vocab_size,
            d_model=config.d_model,
            num_heads=config.num_heads,
            num_layers=config.num_layers,
            d_ff=config.d_ff,
            dropout=config.dropout,
            max_seq_len=config.max_seq_len
        )
        
        model = model.to(config.device)
        print(f"模型参数量: {sum(p.numel() for p in model.parameters()):,}")
        
        # 优化器
        optimizer = optim.AdamW(model.parameters(), lr=config.learning_rate)
        criterion = nn.CrossEntropyLoss(ignore_index=config.pad_idx)
        
        # 训练循环
        train_losses = []
        val_losses = []
        val_ppls = []
        
        start_time = time.time()
        
        for epoch in range(1, config.num_epochs + 1):
            # 训练
            model.train()
            epoch_train_loss = 0
            train_batches = 0
            
            for batch_idx, batch in enumerate(train_loader):
                input_ids = batch['input_ids'].to(config.device)
                labels = batch['labels'].to(config.device)
                
                optimizer.zero_grad()
                output = model(input_ids)
                loss = criterion(output.view(-1, output.size(-1)), labels.view(-1))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
                optimizer.step()
                
                epoch_train_loss += loss.item()
                train_batches += 1
                
                if batch_idx % config.log_interval == 0:
                    print(f'{experiment_name} | Epoch: {epoch:02d} | Batch: {batch_idx:03d} | '
                          f'Loss: {loss.item():.4f}')
            
            avg_train_loss = epoch_train_loss / train_batches
            train_losses.append(avg_train_loss)
            
            # 验证
            model.eval()
            epoch_val_loss = 0
            val_batches = 0
            
            with torch.no_grad():
                for batch in val_loader:
                    input_ids = batch['input_ids'].to(config.device)
                    labels = batch['labels'].to(config.device)
                    
                    output = model(input_ids)
                    loss = criterion(output.view(-1, output.size(-1)), labels.view(-1))
                    
                    epoch_val_loss += loss.item()
                    val_batches += 1
            
            avg_val_loss = epoch_val_loss / val_batches
            val_ppl = math.exp(avg_val_loss)
            
            val_losses.append(avg_val_loss)
            val_ppls.append(val_ppl)
            
            print(f'{experiment_name} | Epoch: {epoch:02d} | '
                  f'Train Loss: {avg_train_loss:.4f} | '
                  f'Val Loss: {avg_val_loss:.4f} | '
                  f'Val PPL: {val_ppl:.2f}')
        
        experiment_time = time.time() - start_time
        final_val_ppl = val_ppls[-1]
        
        print(f"{experiment_name} 完成 | 时间: {experiment_time:.2f}s | 最终验证PPL: {final_val_ppl:.2f}")
        
        # 保存结果
        self.results[experiment_name] = {
            'final_ppl': final_val_ppl,
            'train_losses': train_losses,
            'val_losses': val_losses,
            'val_ppls': val_ppls,
            'config': config_modifications,
            'parameters': sum(p.numel() for p in model.parameters())
        }
        
        return final_val_ppl, train_losses, val_losses
    
    def run_all_experiments(self):
        """运行所有消融实验"""
        experiments = {
            #基准模型
            "Baseline Model": {
                "d_model": 128,
                "num_heads": 4,
                "num_layers": 2,
                "d_ff": 512,
                "dropout": 0.1
            },
            #无Dropout
            "No Dropout": {
                "d_model": 128,
                "num_heads": 4,
                "num_layers": 2,
                "d_ff": 512,
                "dropout": 0.0
            },
            #无位置编码
            "No Positional Encoding": {
                "d_model": 128,
                "num_heads": 4,
                "num_layers": 2,
                "d_ff": 512,
                "dropout": 0.1,
                "use_positional_encoding": False
            },
            #更小模型
            "Smaller Model": {
                "d_model": 64,
                "num_heads": 2,
                "num_layers": 1,
                "d_ff": 256,
                "dropout": 0.1
            },
            #更小注意力头
            "Fewer Attention Heads": {
                "d_model": 128,
                "num_heads": 2,
                "num_layers": 2,
                "d_ff": 512,
                "dropout": 0.1
            },
            #更浅网络
            "Shallow Network": {
                "d_model": 128,
                "num_heads": 4,
                "num_layers": 1,
                "d_ff": 512,
                "dropout": 0.1
            },
            #更大模型
            "Larger Model": {
                "d_model": 256,
                "num_heads": 8,
                "num_layers": 4,
                "d_ff": 1024,
                "dropout": 0.1
            }
        }
        
        print("开始消融实验研究")
        print("=" * 60)
        
        for exp_name, config_mods in experiments.items():
            self.run_experiment(exp_name, config_mods)
        
        # 分析和可视化结果
        self.analyze_results()
        self.plot_results()
        
        return self.results
    
    def analyze_results(self):
        """分析消融实验结果"""
        print("\n" + "=" * 60)
        print("Ablation Study Results Summary")
        print("=" * 60)
        
        baseline_ppl = self.results["Baseline Model"]["final_ppl"]
        baseline_params = self.results["Baseline Model"]["parameters"]
        
        print(f"{'Experiment':<20} | {'Parameters':<12} | {'Final PPL':<10} | {'Change vs Baseline':<15}")
        print("-" * 70)
        
        for exp_name, result in self.results.items():
            ppl_change = ((result["final_ppl"] - baseline_ppl) / baseline_ppl) * 100
            param_change = ((result["parameters"] - baseline_params) / baseline_params) * 100
            change_symbol = "+" if ppl_change > 0 else ""
            
            print(f"{exp_name:<20} | {result['parameters']:>11,} | {result['final_ppl']:>9.2f} | "
                f"{change_symbol}{ppl_change:>7.1f}%")
    
    def plot_results(self):
        """绘制消融实验结果图"""
        # 创建结果目录
        os.makedirs('transformer-from-scratch/XIAORONGresults', exist_ok=True)
    
        # 绘制验证困惑度对比
        plt.figure(figsize=(14, 10))
    
        # 子图1: 验证困惑度对比
        plt.subplot(2, 2, 1)
        experiment_names = list(self.results.keys())
        final_ppls = [self.results[name]['final_ppl'] for name in experiment_names]
    
        bars = plt.bar(experiment_names, final_ppls, color='skyblue')
        plt.title('Final Validation Perplexity Comparison')
        plt.ylabel('Perplexity (PPL)')
        plt.xticks(rotation=45, ha='right')
        
        # 在柱状图上添加数值
        for bar, ppl in zip(bars, final_ppls):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1000, 
                    f'{ppl:.0f}', ha='center', va='bottom', fontsize=9)
        
        # 子图2: 参数量对比
        plt.subplot(2, 2, 2)
        parameters = [self.results[name]['parameters'] for name in experiment_names]
        
        bars = plt.bar(experiment_names, parameters, color='lightgreen')
        plt.title('Model Parameter Count Comparison')
        plt.ylabel('Parameters')
        plt.xticks(rotation=45, ha='right')
        
        # 在柱状图上添加数值
        for bar, param in zip(bars, parameters):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 100000, 
                    f'{param/1e6:.1f}M', ha='center', va='bottom', fontsize=9)
        
        # 子图3: 训练损失曲线
        plt.subplot(2, 2, 3)
        for exp_name, result in self.results.items():
            epochs = range(1, len(result['train_losses']) + 1)
            plt.plot(epochs, result['train_losses'], label=exp_name, linewidth=2)
        
        plt.title('Training Loss Curves')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        
        # 子图4: 验证困惑度曲线
        plt.subplot(2, 2, 4)
        for exp_name, result in self.results.items():
            epochs = range(1, len(result['val_ppls']) + 1)
            plt.plot(epochs, result['val_ppls'], label=exp_name, linewidth=2)
        
        plt.title('Validation Perplexity Curves')
        plt.xlabel('Epoch')
        plt.ylabel('Perplexity (PPL)')
        plt.yscale('log')  # 使用对数刻度
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        
        plt.tight_layout()
        plt.savefig('transformer-from-scratch/XIAORONGresults/ablation_study_results.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f"\n消融实验结果图已保存到: transformer-from-scratch/XIAORONGresults/ablation_study_results.png")
        
    def generate_report(self):
        """生成消融实验报告"""
        # 创建结果目录
        os.makedirs('transformer-from-scratch/XIAORONGresults', exist_ok=True)
        report_path = 'transformer-from-scratch/XIAORONGresults/ablation_study_report.txt'
        
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("Transformer Ablation Study Report\n")
            f.write("=" * 50 + "\n\n")
            
            f.write("Experiment Overview:\n")
            f.write("- Dataset: Tiny Shakespeare\n")
            f.write(f"- Baseline Config: d_model=128, num_heads=4, num_layers=2, d_ff=512, dropout=0.1\n")
            f.write(f"- Training Epochs: {self.base_config['num_epochs']}\n")
            f.write(f"- Batch Size: {self.base_config['batch_size']}\n")
            f.write(f"- Sequence Length: {self.base_config['max_seq_len']}\n\n")
            
            f.write("Experimental Results:\n")
            f.write("-" * 80 + "\n")
            f.write(f"{'Experiment':<20} | {'Parameters':<12} | {'Final PPL':<10} | {'Change vs Baseline':<15}\n")
            f.write("-" * 80 + "\n")
            
            baseline_ppl = self.results["Baseline Model"]["final_ppl"]
            
            for exp_name, result in self.results.items():
                ppl_change = ((result["final_ppl"] - baseline_ppl) / baseline_ppl) * 100
                change_symbol = "+" if ppl_change > 0 else ""
                
                f.write(f"{exp_name:<20} | {result['parameters']:>11,} | {result['final_ppl']:>9.2f} | "
                    f"{change_symbol}{ppl_change:>7.1f}%\n")
            
            f.write("\nKey Findings:\n")
            
            # 分析关键发现
            best_exp = min(self.results.items(), key=lambda x: x[1]['final_ppl'])
            worst_exp = max(self.results.items(), key=lambda x: x[1]['final_ppl'])
            
            f.write(f"1. Best Performance: {best_exp[0]} (PPL: {best_exp[1]['final_ppl']:.2f})\n")
            f.write(f"2. Worst Performance: {worst_exp[0]} (PPL: {worst_exp[1]['final_ppl']:.2f})\n")
            
            # 分析各组件的重要性
            if self.results["No Dropout"]["final_ppl"] > baseline_ppl:
                f.write("3. Dropout is important for preventing overfitting\n")
            
            if self.results["No Positional Encoding"]["final_ppl"] > baseline_ppl:
                f.write("4. Positional encoding has significant impact on model performance\n")
            
            if self.results["Larger Model"]["final_ppl"] < baseline_ppl:
                f.write("5. Larger models generally achieve better performance\n")
            else:
                f.write("5. With current data scale, model size may be near optimal\n")
            
            f.write("\nConclusion:\n")
            f.write("The ablation study reveals the impact of various Transformer components on model performance. ")
            f.write("Positional encoding, appropriate model scale, and regularization are key factors for achieving good performance.")
        
        print(f"Ablation study report saved to: {report_path}")

def main():
    """主函数 - 运行完整的消融实验"""
    print("开始Transformer消融实验研究")
    print("=" * 60)
    
    # 创建消融研究实例
    study = AblationStudy()
    
    # 运行所有实验
    results = study.run_all_experiments()
    
    # 生成报告
    study.generate_report()
    
    print("\n消融实验完成!")
    print("结果文件:")
    print("- transformer-from-scratch/XIAORONGresults/ablation_study_results.png (图表)")
    print("- transformer-from-scratch/XIAORONGresults/ablation_study_report.txt (报告)")
    
    return results

if __name__ == "__main__":
    # Run ablation study
    results = main()
    
    # Print summary
    print("\nSummary:")
    baseline_ppl = results["Baseline Model"]["final_ppl"]
    best_exp = min(results.items(), key=lambda x: x[1]['final_ppl'])
    
    print(f"Baseline Model PPL: {baseline_ppl:.2f}")
    print(f"Best Model: {best_exp[0]} (PPL: {best_exp[1]['final_ppl']:.2f})")
    
    # Calculate improvement percentage
    improvement = ((baseline_ppl - best_exp[1]['final_ppl']) / baseline_ppl) * 100
    if improvement > 0:
        print(f"Best model improved over baseline by {improvement:.1f}%")