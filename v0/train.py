# train.py
import os
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import json
from tqdm import tqdm
import numpy as np
from utils import SimpleNovelModel

class NovelDataset(Dataset):
    def __init__(self, parquet_path):
        self.df = pd.read_parquet(parquet_path)
        print(f"Loaded {len(self.df)} samples")
        
        # 分析数据
        all_tokens = []
        for idx in range(min(10, len(self.df))):
            tokens = self.df.iloc[idx]["input_ids"]
            all_tokens.extend(tokens)
        
        print(f"Token distribution in first 10 samples:")
        print(f"  [PAD] (0): {all_tokens.count(0)}")
        print(f"  [BOS] (1): {all_tokens.count(1)}")
        print(f"  [EOS] (2): {all_tokens.count(2)}")
        print(f"  Other tokens: {len([t for t in all_tokens if t > 2])}")
        
    def __len__(self): 
        return len(self.df)
    
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        input_ids = torch.tensor(row["input_ids"], dtype=torch.long)
        
        # 关键修复：标签是输入向右移动一位
        labels = torch.cat([input_ids[1:], torch.tensor([0])])  # 最后补0
        
        return {"input_ids": input_ids, "labels": labels}

def compute_loss(logits, labels, vocab_size, pad_id=0):
    """计算语言模型损失"""
    batch_size, seq_len = labels.shape
    
    # 重塑logits和labels
    logits_flat = logits.view(-1, vocab_size)
    labels_flat = labels.view(-1)
    
    # 计算损失，忽略padding
    loss_fn = nn.CrossEntropyLoss(ignore_index=pad_id)
    loss = loss_fn(logits_flat, labels_flat)
    
    return loss

def find_latest_checkpoint():
    """查找最新的检查点文件"""
    checkpoint_files = []
    
    # 检查所有.pth文件
    for file in os.listdir("."):
        if file.endswith(".pth"):
            checkpoint_files.append(file)
    
    if not checkpoint_files:
        return None
    
    # 优先选择best模型
    if "simple_novel_model_best.pth" in checkpoint_files:
        return "simple_novel_model_best.pth"
    
    # 然后选择final模型
    if "simple_novel_model_final.pth" in checkpoint_files:
        return "simple_novel_model_final.pth"
    
    # 然后选择带epoch的模型
    epoch_files = [f for f in checkpoint_files if f.startswith("simple_novel_model_epoch")]
    if epoch_files:
        # 按epoch编号排序
        epoch_files.sort(key=lambda x: int(x.split("epoch")[1].split(".")[0]))
        return epoch_files[-1]
    
    # 最后选择基础模型
    if "simple_novel_model.pth" in checkpoint_files:
        return "simple_novel_model.pth"
    
    return None

def train(resume_from_checkpoint=True):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # 加载数据
    dataset = NovelDataset("novel_data.parquet")
    
    if len(dataset) == 0:
        print("ERROR: No training data!")
        return
    
    dataloader = DataLoader(dataset, batch_size=16, shuffle=True, num_workers=0)
    
    # 加载tokenizer
    with open("tokenizer.json", "r", encoding="utf-8") as f:
        token_data = json.load(f)
        vocab_size = len(token_data["vocab"])
        vocab = token_data["vocab"]
        
        print(f"\nVocabulary information:")
        print(f"  Vocab size: {vocab_size}")
        print(f"  First 20 tokens: {vocab[:20]}")
        
        # 创建反向映射
        id_to_token = {i: t for i, t in enumerate(vocab)}
    
    # 创建模型
    model = SimpleNovelModel(vocab_size=vocab_size, hidden_size=256, num_layers=32)
    print(f"\nModel created with {sum(p.numel() for p in model.parameters()):,} parameters")
    
    model = model.to(device)
    
    # 优化器
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    
    # 学习率调度器
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.5)
    
    # 查找并加载检查点
    start_epoch = 0
    best_loss = float('inf')
    
    if resume_from_checkpoint:
        checkpoint_path = find_latest_checkpoint()
        
        if checkpoint_path:
            print(f"\nFound checkpoint: {checkpoint_path}")
            print("Loading checkpoint...")
            
            try:
                checkpoint = torch.load(checkpoint_path, map_location=device)
                
                if isinstance(checkpoint, dict):
                    # 包含训练状态的检查点
                    model.load_state_dict(checkpoint['model_state_dict'])
                    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
                    
                    # 尝试获取epoch信息
                    if 'epoch' in checkpoint:
                        start_epoch = checkpoint['epoch'] + 1
                        print(f"Resuming from epoch {start_epoch}")
                    
                    if 'loss' in checkpoint:
                        best_loss = checkpoint['loss']
                        print(f"Previous best loss: {best_loss:.6f}")
                    
                    # 恢复学习率调度器状态
                    if 'scheduler_state_dict' in checkpoint:
                        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
                        
                else:
                    # 只有模型权重的检查点
                    model.load_state_dict(checkpoint)
                    print("Loaded model weights only")
                
                print(f"Successfully loaded checkpoint from {checkpoint_path}")
                
            except Exception as e:
                print(f"Error loading checkpoint: {e}")
                print("Starting training from scratch...")
                start_epoch = 0
        else:
            print("\nNo checkpoint found, starting training from scratch...")
    else:
        print("\nStarting training from scratch...")
    
    # 训练循环
    num_epochs = 20
    total_epochs = start_epoch + num_epochs
    
    print(f"\nStarting training for {num_epochs} more epochs (total: {total_epochs})...")
    
    for epoch in range(start_epoch, total_epochs):
        model.train()
        epoch_loss = 0
        batch_count = 0
        
        pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{total_epochs}")
        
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
            
            epoch_loss += loss.item()
            batch_count += 1
            
            # 更新进度条
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})
        
        # 计算平均损失
        avg_loss = epoch_loss / batch_count
        
        # 更新学习率
        scheduler.step()
        
        print(f"Epoch {epoch+1} - Avg Loss: {avg_loss:.6f}, LR: {scheduler.get_last_lr()[0]:.6f}")
        
        # 保存最佳模型
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'loss': best_loss,
            }, "simple_novel_model_best.pth")
            print(f"  ✓ Saved best model (loss: {best_loss:.6f})")
        
        # 每2个epoch保存一次检查点
        if (epoch + 1) % 2 == 0:
            checkpoint_path = f"simple_novel_model_epoch{epoch+1}.pth"
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'loss': avg_loss,
            }, checkpoint_path)
            print(f"  ✓ Saved checkpoint: {checkpoint_path}")
        
        # 每5个epoch测试生成
        if (epoch + 1) % 5 == 0:
            print(f"\n  Testing generation at epoch {epoch+1}:")
            test_generation(model, id_to_token, device)
            print()
    
    # 保存最终模型
    final_checkpoint = {
        'epoch': total_epochs - 1,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'loss': avg_loss,
    }
    
    torch.save(final_checkpoint, "simple_novel_model_final.pth")
    print(f"\nTraining completed! Final model saved as simple_novel_model_final.pth")
    print(f"Best loss: {best_loss:.6f}")
    
    # 最终测试
    print("\n" + "="*60)
    print("Final generation test:")
    print("="*60)
    test_generation(model, id_to_token, device, num_samples=3)

def test_generation(model, id_to_token, device, num_samples=1):
    """测试生成功能"""
    model.eval()
    
    with torch.no_grad():
        for sample_idx in range(num_samples):
            print(f"\nSample {sample_idx + 1}:")
            
            # 起始token
            input_ids = torch.tensor([[1]], device=device)  # [BOS]
            generated = [1]
            
            for step in range(50):  # 生成50个token
                logits = model(input_ids)
                
                # 取最后一个时间步
                next_logits = logits[0, -1, :]
                
                # 使用softmax采样
                probs = torch.softmax(next_logits, dim=-1)
                
                # 避免特殊token
                probs[0] = 0  # [PAD]
                probs[2] = 0  # [EOS]
                
                # 重新归一化
                if probs.sum() > 0:
                    probs = probs / probs.sum()
                else:
                    probs = torch.ones_like(probs) / len(probs)
                
                # 采样
                next_token = torch.multinomial(probs, num_samples=1).item()
                
                generated.append(next_token)
                input_ids = torch.cat([input_ids, torch.tensor([[next_token]], device=device)], dim=1)
                
                # 停止条件
                if next_token == 2:  # [EOS]
                    break
            
            # 解码
            text = ""
            for token_id in generated[1:]:  # 跳过[BOS]
                if token_id == 2:  # [EOS]
                    break
                text += id_to_token.get(token_id, "�")
            
            print(f"  Generated: {text}")

def print_available_checkpoints():
    """打印可用的检查点"""
    checkpoint_files = []
    
    for file in os.listdir("."):
        if file.endswith(".pth"):
            checkpoint_files.append(file)
    
    if checkpoint_files:
        print("\nAvailable checkpoints:")
        for file in sorted(checkpoint_files):
            try:
                if "epoch" in file:
                    epoch_num = int(file.split("epoch")[1].split(".")[0])
                    print(f"  {file} (epoch {epoch_num})")
                else:
                    print(f"  {file}")
            except:
                print(f"  {file}")
    else:
        print("\nNo checkpoints found.")

if __name__ == "__main__":
    if not os.path.exists("novel_data.parquet"):
        print("ERROR: Please run prepare_data.py first!")
    else:
        # 显示可用检查点
        print_available_checkpoints()
        
        # 询问是否从检查点继续训练
        resume = input("\nResume from latest checkpoint? (y/n, default=y): ").strip().lower()
        if resume in ['', 'y', 'yes']:
            train(resume_from_checkpoint=True)
        else:
            train(resume_from_checkpoint=False)