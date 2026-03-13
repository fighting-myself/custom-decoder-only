# train.py - 优化版
import os
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import json
from tqdm import tqdm
import numpy as np
from utils import SimpleNovelModel
import math

class NovelDataset(Dataset):
    def __init__(self, parquet_path, seq_len=256):
        self.df = pd.read_parquet(parquet_path)
        self.seq_len = seq_len
        print(f"Loaded {len(self.df)} training samples")
        
        # 分析数据分布
        if len(self.df) > 0:
            sample = self.df.iloc[0]["input_ids"]
            print(f"Sequence length: {len(sample)}")
            
            # 统计token频率
            all_tokens = []
            for idx in range(min(100, len(self.df))):
                tokens = self.df.iloc[idx]["input_ids"]
                all_tokens.extend(tokens)
            
            vocab = load_vocab()
            token_counts = {}
            for token in all_tokens:
                if token < len(vocab):
                    word = vocab[token]
                    token_counts[word] = token_counts.get(word, 0) + 1
            
            print(f"\nToken distribution in first 100 samples:")
            print(f"  Total tokens analyzed: {len(all_tokens)}")
            print(f"  Unique tokens: {len(token_counts)}")
            
            # 显示最常见的token
            sorted_counts = sorted(token_counts.items(), key=lambda x: x[1], reverse=True)[:10]
            print(f"  Top 10 tokens:")
            for word, count in sorted_counts:
                print(f"    {word}: {count}")
    
    def __len__(self): 
        return len(self.df)
    
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        input_ids = torch.tensor(row["input_ids"], dtype=torch.long)
        
        # 创建标签（右移一位）
        labels = torch.cat([input_ids[1:], torch.tensor([0])])  # 最后补0
        
        return {"input_ids": input_ids, "labels": labels}


def compute_loss(logits, labels, vocab_size, pad_id=0):
    """计算语言模型损失"""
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


def train(resume_from_checkpoint=True):
    """主训练函数"""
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
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    
    # 加载tokenizer
    with open("tokenizer.json", "r", encoding="utf-8") as f:
        token_data = json.load(f)
        vocab_size = len(token_data["vocab"])
        vocab = token_data["vocab"]
        
        print(f"\nVocabulary information:")
        print(f"  Vocab size: {vocab_size}")
        print(f"  Sample tokens (20-40): {vocab[20:40]}")
        
        # 创建反向映射
        id_to_token = {i: t for i, t in enumerate(vocab)}
    
    # 创建模型 - 使用优化后的参数
    model = SimpleNovelModel(
        vocab_size=vocab_size,
        hidden_size=512,      # 增大隐藏维度
        num_layers=12,        # 减少层数但增加维度
        nhead=8               # 多头注意力
    )
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"\nModel created:")
    print(f"  Total parameters: {total_params:,}")
    print(f"  Trainable parameters: {trainable_params:,}")
    print(f"  Hidden size: {model.hidden_size}")
    print(f"  Number of layers: {model.num_layers}")
    print(f"  Number of attention heads: {model.decoder_layers[0].self_attn.num_heads}")
    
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
                checkpoint = torch.load(checkpoint_path, map_location=device)
                
                if isinstance(checkpoint, dict):
                    # 完整检查点
                    model.load_state_dict(checkpoint['model_state_dict'])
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
                    # 只有模型权重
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
    
    for epoch in range(start_epoch, start_epoch + num_epochs):
        model.train()
        epoch_loss = 0
        batch_count = 0
        
        pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{start_epoch + num_epochs}")
        
        for batch_idx, batch in enumerate(pbar):
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)
            
            # 前向传播
            logits = model(input_ids)
            
            # 计算损失
            loss = compute_loss(logits, labels, vocab_size, pad_id=0)
            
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
                }, "simple_novel_model_latest.pth")
        
        # 计算平均损失
        avg_loss = epoch_loss / batch_count if batch_count > 0 else float('inf')
        
        print(f"Epoch {epoch+1} completed:")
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
            }, checkpoint_path)
            print(f"  ✓ Saved checkpoint: {checkpoint_path}")
        
        # 每3个epoch测试生成
        if (epoch + 1) % 3 == 0:
            print(f"\n  Testing generation at epoch {epoch+1}:")
            test_generation(model, id_to_token, device)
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
    test_generation(model, id_to_token, device, num_samples=2)


def test_generation(model, id_to_token, device, num_samples=1):
    """测试生成功能"""
    model.eval()
    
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
                    # 尝试分词
                    for c in char:
                        if c in token_to_id:
                            prompt_tokens.append(token_to_id[c])
                        else:
                            prompt_tokens.append(3)  # [UNK]
            
            if not prompt_tokens:
                prompt_tokens = [1]  # [BOS]
            
            input_ids = torch.tensor([prompt_tokens], device=device)
            generated = prompt_tokens.copy()
            
            # 生成
            for step in range(100):  # 生成100个token
                logits = model(input_ids)
                next_logits = logits[0, -1, :]
                
                # 使用temperature采样
                temperature = 0.8
                next_logits = next_logits / temperature
                
                # Top-p采样 (nucleus sampling)
                probs = torch.softmax(next_logits, dim=-1)
                sorted_probs, sorted_indices = torch.sort(probs, descending=True)
                cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
                
                # 移除累计概率超过0.9的部分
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
                if next_token == 2 or step >= 99:  # [EOS]或达到长度限制
                    break
            
            # 解码
            text = ""
            for token_id in generated:
                if token_id == 2:  # [EOS]
                    break
                if token_id in id_to_token:
                    text += id_to_token[token_id]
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


if __name__ == "__main__":
    if not os.path.exists("novel_data.parquet"):
        print("ERROR: Please run prepare_data.py first!")
        print("Run: python prepare_data.py")
    else:
        # 显示可用检查点
        print_available_checkpoints()
        
        # 询问是否从检查点继续训练
        resume = input("\nResume from latest checkpoint? (y/n, default=y): ").strip().lower()
        if resume in ['', 'y', 'yes']:
            train(resume_from_checkpoint=True)
        else:
            train(resume_from_checkpoint=False)