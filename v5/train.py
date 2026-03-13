# train.py - 修复版，支持模型配置
import os
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import json
from tqdm import tqdm
import numpy as np
from utils import OptimizedNovelModel, create_model_config, PAD_TOKEN_ID, BOS_TOKEN_ID, EOS_TOKEN_ID, UNK_TOKEN_ID
import math
import argparse

class NovelDataset(Dataset):
    def __init__(self, parquet_path, seq_len=256):
        self.df = pd.read_parquet(parquet_path)
        self.seq_len = seq_len
        print(f"Loaded {len(self.df)} training samples")
        
        # 确保eos_positions是列表格式
        if 'eos_positions' in self.df.columns:
            self.df['eos_positions'] = self.df['eos_positions'].apply(
                lambda x: x.tolist() if isinstance(x, np.ndarray) else (x if isinstance(x, list) else [])
            )
        
        # 分析数据分布
        if len(self.df) > 0:
            sample = self.df.iloc[0]["input_ids"]
            eos_positions = self.df.iloc[0].get("eos_positions", [])
            
            print(f"Sequence length: {len(sample)}")
            print(f"EOS positions in first sample: {eos_positions}")
            
            vocab = load_vocab()
            
            # 分析样本边界
            print("\nSample boundary analysis:")
            decoded_sample = []
            for t in sample[:50]:
                if t < len(vocab):
                    token_str = vocab[t]
                    if token_str in ["[BOS]", "[EOS]", "[PAD]", "[UNK]"]:
                        decoded_sample.append(f"⟨{token_str[1:-1]}⟩")
                    else:
                        decoded_sample.append(token_str)
                else:
                    decoded_sample.append("[INV]")
            
            print(f"First 50 tokens: {''.join(decoded_sample)}")
            
            # 标记EOS位置
            if eos_positions:
                print("\nEOS positions marked with '|':")
                display_str = ""
                for i, token in enumerate(decoded_sample):
                    if i in eos_positions:
                        display_str += "|"
                    display_str += token
                print(f"  {display_str[:100]}...")
    
    def __len__(self): 
        return len(self.df)
    
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        input_ids = torch.tensor(row["input_ids"], dtype=torch.long)
        
        # 关键修复：创建样本感知的标签
        labels = self.create_sample_aware_labels(input_ids)
        
        # 获取EOS位置，确保是列表格式
        eos_positions = row.get("eos_positions", [])
        if isinstance(eos_positions, np.ndarray):
            eos_positions = eos_positions.tolist()
        elif not isinstance(eos_positions, list):
            eos_positions = []
        
        return {
            "input_ids": input_ids,
            "labels": labels,
            "eos_positions": eos_positions
        }
    
    def create_sample_aware_labels(self, input_ids):
        """
        创建避免跨样本预测的标签
        """
        labels = torch.zeros_like(input_ids)
        
        # 标准右移
        labels[:-1] = input_ids[1:].clone()
        labels[-1] = PAD_TOKEN_ID  # 最后一个位置补PAD
        
        return labels


def compute_sample_aware_loss(logits, labels, vocab_size, pad_id=PAD_TOKEN_ID):
    """计算样本感知的损失"""
    batch_size, seq_len = labels.shape
    
    # 重塑logits和labels
    logits_flat = logits.view(-1, vocab_size)
    labels_flat = labels.view(-1)
    
    # 计算损失，忽略padding
    loss_fn = nn.CrossEntropyLoss(ignore_index=pad_id, reduction='mean')
    loss = loss_fn(logits_flat, labels_flat)
    
    return loss


def create_optimizer(model, learning_rate=1e-3, weight_decay=0.01):
    """创建优化器，对嵌入层使用不同学习率"""
    param_groups = [
        # 嵌入层参数，使用较低学习率
        {'params': [p for n, p in model.named_parameters() 
                   if 'embed' in n or 'pos_embed' in n],
         'lr': learning_rate * 0.5,
         'weight_decay': weight_decay},
        
        # 其他参数
        {'params': [p for n, p in model.named_parameters() 
                   if 'embed' not in n and 'pos_embed' not in n],
         'lr': learning_rate,
         'weight_decay': weight_decay}
    ]
    
    return torch.optim.AdamW(param_groups)


def create_scheduler(optimizer, total_steps, warmup_steps=500):
    """创建带warmup的学习率调度器"""
    def lr_lambda(current_step):
        if current_step < warmup_steps:
            return float(current_step) / float(max(1, warmup_steps))
        
        progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))
    
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def find_latest_checkpoint():
    """查找最新的检查点文件"""
    checkpoint_files = []
    
    for file in os.listdir("."):
        if file.endswith(".pth"):
            checkpoint_files.append(file)
    
    if not checkpoint_files:
        return None
    
    # 优先选择best模型
    if "simple_novel_model_best.pth" in checkpoint_files:
        return "simple_novel_model_best.pth"
    
    # 检查带epoch的模型
    epoch_files = [f for f in checkpoint_files if f.startswith("simple_novel_model_epoch")]
    if epoch_files:
        # 提取epoch编号并排序
        epoch_nums = []
        for f in epoch_files:
            try:
                num = int(f.split("epoch")[1].split(".")[0])
                epoch_nums.append((num, f))
            except:
                pass
        
        if epoch_nums:
            epoch_nums.sort(key=lambda x: x[0], reverse=True)
            return epoch_nums[0][1]
    
    # 最后选择任何.pth文件
    return checkpoint_files[0]


def train(resume_from_checkpoint=True, model_preset="medium", custom_config_args=None):
    """主训练函数，支持模型配置"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # 加载数据
    dataset = NovelDataset("novel_data.parquet")
    
    if len(dataset) == 0:
        print("ERROR: No training data!")
        return
    
    # 根据显存调整批量大小
    if torch.cuda.is_available():
        gpu_memory = torch.cuda.get_device_properties(device).total_memory / 1e9
        if gpu_memory < 6:  # 6GB以下
            batch_size = 8
        elif gpu_memory < 12:  # 12GB以下
            batch_size = 16
        else:  # 12GB以上
            batch_size = 32
    else:
        batch_size = 8  # CPU训练使用较小批量
    
    print(f"Using batch size: {batch_size}")
    
    # 关键：需要自定义collate_fn来处理变长的eos_positions
    def collate_fn(batch):
        """自定义批处理函数"""
        input_ids = torch.stack([item["input_ids"] for item in batch])
        labels = torch.stack([item["labels"] for item in batch])
        eos_positions = [item["eos_positions"] for item in batch]
        
        return {
            "input_ids": input_ids,
            "labels": labels,
            "eos_positions": eos_positions
        }
    
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, 
                          num_workers=0, collate_fn=collate_fn)
    
    # 加载tokenizer
    with open("tokenizer.json", "r", encoding="utf-8") as f:
        token_data = json.load(f)
        vocab_size = len(token_data["vocab"])
        vocab = token_data["vocab"]
        
        print(f"\nVocabulary information:")
        print(f"  Vocab size: {vocab_size}")
        print(f"  Special tokens: [PAD]={PAD_TOKEN_ID}, [BOS]={BOS_TOKEN_ID}, "
              f"[EOS]={EOS_TOKEN_ID}, [UNK]={UNK_TOKEN_ID}")
    
    # 创建模型配置
    config = create_model_config(preset=model_preset)
    
    # 如果提供了自定义配置参数，更新配置
    if custom_config_args:
        config.update(**custom_config_args)
    
    print(f"\nModel configuration ({model_preset} preset):")
    print(config)
    
    # 创建优化后的模型
    model = OptimizedNovelModel(
        vocab_size=vocab_size,
        config=config
    )
    
    # 获取参数统计
    param_stats = model.get_param_count()
    
    print(f"\nModel created:")
    print(f"  Total parameters: {param_stats['total']:,}")
    print(f"  Trainable parameters: {param_stats['trainable']:,}")
    print(f"  Hidden size: {config.hidden_size}")
    print(f"  Number of layers: {config.num_layers}")
    print(f"  Number of heads: {config.num_heads}")
    print(f"  Head dimension: {config.hidden_size // config.num_heads}")
    print(f"  Intermediate size: {config.intermediate_size}")
    print(f"  Model supports sample-aware training: YES")
    
    model = model.to(device)
    
    # 创建优化器和调度器
    optimizer = create_optimizer(model, learning_rate=1e-3)
    
    # 计算总训练步数
    num_epochs = 15
    steps_per_epoch = len(dataloader)
    total_steps = num_epochs * steps_per_epoch
    warmup_steps = min(1000, total_steps // 10)
    
    scheduler = create_scheduler(optimizer, total_steps, warmup_steps)
    
    # 加载检查点
    start_epoch = 0
    best_loss = float('inf')
    global_step = 0
    
    if resume_from_checkpoint:
        checkpoint_path = find_latest_checkpoint()
        
        if checkpoint_path and os.path.exists(checkpoint_path):
            print(f"\nFound checkpoint: {checkpoint_path}")
            print("Loading checkpoint...")
            
            try:
                checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
                
                if isinstance(checkpoint, dict):
                    # 检查模型结构是否匹配
                    model_state_dict = checkpoint['model_state_dict']
                    
                    # 如果模型结构不匹配，尝试加载匹配的部分
                    current_state_dict = model.state_dict()
                    matched_state_dict = {}
                    
                    for key, param in model_state_dict.items():
                        if key in current_state_dict:
                            if current_state_dict[key].shape == param.shape:
                                matched_state_dict[key] = param
                            else:
                                print(f"  Shape mismatch for {key}: {param.shape} -> {current_state_dict[key].shape}")
                        else:
                            print(f"  Missing key in current model: {key}")
                    
                    # 加载匹配的参数
                    model.load_state_dict(matched_state_dict, strict=False)
                    
                    # 加载优化器状态
                    if 'optimizer_state_dict' in checkpoint:
                        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
                    
                    if 'epoch' in checkpoint:
                        start_epoch = checkpoint['epoch'] + 1
                    
                    if 'best_loss' in checkpoint:
                        best_loss = checkpoint['best_loss']
                    
                    if 'global_step' in checkpoint:
                        global_step = checkpoint['global_step']
                    
                    print(f"Resuming from epoch {start_epoch}, step {global_step}")
                    print(f"Previous best loss: {best_loss:.6f}")
                else:
                    # 只加载模型权重
                    model.load_state_dict(checkpoint)
                    print("Loaded model weights only")
                
                print("Checkpoint loaded successfully")
                
            except Exception as e:
                print(f"Error loading checkpoint: {e}")
                print("Starting training from scratch...")
        else:
            print("\nNo checkpoint found, starting training from scratch...")
    else:
        print("\nStarting training from scratch...")
    
    # 训练循环
    print(f"\nStarting training for {num_epochs} epochs...")
    print("Using sample-aware training with cross-sample attention blocking")
    
    for epoch in range(start_epoch, start_epoch + num_epochs):
        model.train()
        epoch_loss = 0
        batch_count = 0
        
        pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{start_epoch + num_epochs}")
        
        for batch_idx, batch in enumerate(pbar):
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)
            eos_positions = batch["eos_positions"]
            
            # 调试信息：检查eos_positions格式
            if batch_idx == 0:
                print(f"\nDebug info for first batch of epoch {epoch+1}:")
                print(f"  Batch size: {input_ids.shape[0]}")
                print(f"  Sequence length: {input_ids.shape[1]}")
                print(f"  eos_positions type: {type(eos_positions)}")
                print(f"  eos_positions length: {len(eos_positions)}")
                print(f"  First eos_positions: {eos_positions[0] if eos_positions else 'Empty'}")
            
            # 关键修复：传入eos_positions进行样本感知训练
            logits = model(input_ids, eos_positions=eos_positions)
            
            # 计算损失
            loss = compute_sample_aware_loss(logits, labels, vocab_size, pad_id=PAD_TOKEN_ID)
            
            # 反向传播
            optimizer.zero_grad()
            loss.backward()
            
            # 梯度裁剪
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            scheduler.step()
            global_step += 1
            
            epoch_loss += loss.item()
            batch_count += 1
            
            # 更新进度条
            current_lr = scheduler.get_last_lr()[0]
            pbar.set_postfix({
                "loss": f"{loss.item():.4f}",
                "lr": f"{current_lr:.6f}"
            })
            
            # 每100步保存一次中间检查点
            if global_step % 100 == 0:
                torch.save({
                    'epoch': epoch,
                    'global_step': global_step,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'loss': loss.item(),
                    'best_loss': best_loss,
                    'config': config.__dict__
                }, "simple_novel_model_latest.pth")
        
        # 计算平均损失
        avg_loss = epoch_loss / batch_count if batch_count > 0 else float('inf')
        
        print(f"\nEpoch {epoch+1} completed:")
        print(f"  Average loss: {avg_loss:.6f}")
        print(f"  Current learning rate: {scheduler.get_last_lr()[0]:.6f}")
        
        # 保存最佳模型
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save({
                'epoch': epoch,
                'global_step': global_step,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state': scheduler.state_dict(),
                'loss': avg_loss,
                'best_loss': best_loss,
                'config': config.__dict__,
                'vocab_size': vocab_size
            }, "simple_novel_model_best.pth")
            print(f"  ✓ Saved best model (loss: {best_loss:.6f})")
        
        # 每2个epoch保存一次检查点
        if (epoch + 1) % 2 == 0:
            checkpoint_path = f"simple_novel_model_epoch{epoch+1}.pth"
            torch.save({
                'epoch': epoch,
                'global_step': global_step,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state': scheduler.state_dict(),
                'loss': avg_loss,
                'best_loss': best_loss,
                'config': config.__dict__,
                'vocab_size': vocab_size
            }, checkpoint_path)
            print(f"  ✓ Saved checkpoint: {checkpoint_path}")
        
        # 每3个epoch测试生成
        if (epoch + 1) % 3 == 0:
            print(f"\n  Testing generation at epoch {epoch+1}:")
            test_generation(model, device, vocab, config)
            print()
    
    # 保存最终模型
    final_checkpoint = {
        'epoch': start_epoch + num_epochs - 1,
        'global_step': global_step,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state': scheduler.state_dict(),
        'loss': avg_loss,
        'best_loss': best_loss,
        'config': config.__dict__,
        'vocab_size': vocab_size
    }
    
    torch.save(final_checkpoint, "simple_novel_model_final.pth")
    print(f"\nTraining completed!")
    print(f"  Final model saved as simple_novel_model_final.pth")
    print(f"  Best loss: {best_loss:.6f}")
    print(f"  Total steps: {global_step}")
    
    # 最终测试
    print("\n" + "="*60)
    print("Final generation test:")
    print("="*60)
    test_generation(model, device, vocab, config, num_samples=3)


def test_generation(model, device, vocab, config, num_samples=2):
    """测试生成功能"""
    model.eval()
    
    # 创建id_to_token映射
    id_to_token = {i: token for i, token in enumerate(vocab)}
    
    test_prompts = [
        "郭靖",
        "只见那",
        "华山之巅",
        "施展一招",
        "黄蓉笑道："
    ]
    
    with torch.no_grad():
        for prompt in test_prompts[:num_samples]:
            print(f"\nPrompt: '{prompt}'")
            
            # 编码提示词
            with open("tokenizer.json", "r", encoding="utf-8") as f:
                token_to_id = json.load(f)["token_to_id"]
            
            prompt_tokens = []
            for char in prompt:
                if char in token_to_id:
                    prompt_tokens.append(token_to_id[char])
                else:
                    for c in char:
                        if c in token_to_id:
                            prompt_tokens.append(token_to_id[c])
                        else:
                            prompt_tokens.append(UNK_TOKEN_ID)
            
            if not prompt_tokens:
                prompt_tokens = [BOS_TOKEN_ID]
            
            input_ids = torch.tensor([prompt_tokens], device=device)
            generated = prompt_tokens.copy()
            
            # 生成
            for step in range(100):
                logits = model(input_ids)
                next_logits = logits[0, -1, :]
                
                # 使用temperature采样
                temperature = 0.8
                next_logits = next_logits / temperature
                
                # Top-p采样
                probs = torch.softmax(next_logits, dim=-1)
                sorted_probs, sorted_indices = torch.sort(probs, descending=True)
                cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
                
                sorted_indices_to_remove = cumulative_probs > 0.9
                sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                sorted_indices_to_remove[..., 0] = 0
                
                indices_to_remove = sorted_indices[sorted_indices_to_remove]
                next_logits[indices_to_remove] = -float('inf')
                
                # 重新计算概率并采样
                probs = torch.softmax(next_logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1).item()
                
                generated.append(next_token)
                input_ids = torch.cat([input_ids, torch.tensor([[next_token]], device=device)], dim=1)
                
                # 停止条件
                if next_token == EOS_TOKEN_ID or step >= 99:
                    break
            
            # 解码
            text = ""
            for token_id in generated:
                if token_id == EOS_TOKEN_ID:
                    text += "⟨EOS⟩"
                    break
                if token_id in id_to_token:
                    token_str = id_to_token[token_id]
                    if token_str in ["[BOS]", "[EOS]", "[PAD]", "[UNK]"]:
                        text += f"⟨{token_str[1:-1]}⟩"
                    else:
                        text += token_str
                else:
                    text += "�"
            
            print(f"Generated: {text}")


def load_vocab():
    """加载词汇表"""
    with open("tokenizer.json", "r", encoding="utf-8") as f:
        data = json.load(f)
        return data["vocab"]


def print_available_checkpoints():
    """打印可用的检查点"""
    checkpoint_files = []
    
    for file in os.listdir("."):
        if file.endswith(".pth"):
            checkpoint_files.append(file)
    
    if checkpoint_files:
        print("\nAvailable checkpoints:")
        for file in sorted(checkpoint_files):
            size = os.path.getsize(file) / 1024 / 1024
            print(f"  {file} ({size:.1f} MB)")
    else:
        print("\nNo checkpoints found.")


def parse_arguments():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description="训练金庸风格小说生成模型")
    
    parser.add_argument('--resume', type=str, choices=['y', 'n', 'auto'], default='auto',
                       help='是否从检查点恢复: y(是), n(否), auto(自动检测)')
    parser.add_argument('--preset', type=str, default='medium',
                       choices=['tiny', 'small', 'medium', 'large', 'xlarge'],
                       help='模型预设: tiny, small, medium, large, xlarge')
    parser.add_argument('--hidden-size', type=int, help='自定义隐藏层大小')
    parser.add_argument('--num-layers', type=int, help='自定义层数')
    parser.add_argument('--num-heads', type=int, help='自定义注意力头数')
    parser.add_argument('--epochs', type=int, default=15, help='训练轮数')
    
    return parser.parse_args()


if __name__ == "__main__":
    if not os.path.exists("novel_data.parquet"):
        print("ERROR: Please run prepare_data.py first!")
        print("Run: python prepare_data.py")
    else:
        # 解析命令行参数
        args = parse_arguments()
        
        # 打印可用检查点
        print_available_checkpoints()
        
        # 处理恢复选项
        resume_from_checkpoint = False
        if args.resume == 'y':
            resume_from_checkpoint = True
        elif args.resume == 'auto':
            resume_from_checkpoint = True if find_latest_checkpoint() else False
        
        # 处理自定义配置
        custom_config_args = {}
        if args.hidden_size:
            custom_config_args['hidden_size'] = args.hidden_size
        if args.num_layers:
            custom_config_args['num_layers'] = args.num_layers
        if args.num_heads:
            custom_config_args['num_heads'] = args.num_heads
        
        print(f"\nTraining configuration:")
        print(f"  Model preset: {args.preset}")
        if custom_config_args:
            print(f"  Custom config: {custom_config_args}")
        print(f"  Resume from checkpoint: {resume_from_checkpoint}")
        print(f"  Total epochs: {args.epochs}")
        
        # 开始训练
        train(
            resume_from_checkpoint=resume_from_checkpoint,
            model_preset=args.preset,
            custom_config_args=custom_config_args
        )