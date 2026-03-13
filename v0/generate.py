# generate.py
import os
import torch
import json
from utils import SimpleNovelModel

def load_model(model, model_file, device):
    """加载模型，兼容不同格式的检查点"""
    print(f"Loading model from {model_file}...")
    
    try:
        checkpoint = torch.load(model_file, map_location=device)
        
        # 检查点格式1：字典格式（包含训练状态）
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
            print(f"Loaded model weights from checkpoint")
            if 'epoch' in checkpoint:
                print(f"Checkpoint epoch: {checkpoint['epoch']}")
            if 'loss' in checkpoint:
                print(f"Checkpoint loss: {checkpoint['loss']:.6f}")
            return True
        
        # 检查点格式2：直接是模型权重
        elif isinstance(checkpoint, dict):
            # 尝试直接加载
            model.load_state_dict(checkpoint)
            print("Loaded model weights directly")
            return True
        
        # 未知格式
        else:
            print(f"Warning: Unknown checkpoint format in {model_file}")
            return False
            
    except Exception as e:
        print(f"Error loading model: {e}")
        return False

def generate_with_prompt(model, prompt, token_to_id, id_to_token, 
                         max_new_tokens=200, temperature=0.8, 
                         top_k=50, device='cpu'):
    """基于提示词生成文本"""
    model.eval()
    
    # 特殊标记ID
    bos_id = 1  # [BOS]
    eos_id = 2  # [EOS]
    pad_id = 0  # [PAD]
    
    # 编码提示词
    prompt_tokens = []
    for char in prompt:
        token_id = token_to_id.get(char, pad_id)
        if token_id != pad_id:  # 过滤掉未知字符
            prompt_tokens.append(token_id)
    
    # 如果没有有效的token，使用BOS
    if not prompt_tokens:
        prompt_tokens = [bos_id]
    
    # 构建输入序列
    input_ids = torch.tensor([prompt_tokens], device=device)
    generated = prompt_tokens.copy()
    
    print(f"Prompt: {prompt}")
    print(f"Prompt tokens: {len(prompt_tokens)}")
    
    with torch.no_grad():
        for step in range(max_new_tokens):
            # 获取预测
            logits = model(input_ids)  # shape: [1, seq_len, vocab_size]
            
            # 取最后一个位置的logits
            next_logits = logits[0, -1, :] / max(temperature, 0.01)
            
            # Top-k筛选
            if top_k > 0:
                values, _ = torch.topk(next_logits, min(top_k, len(next_logits)))
                min_value = values[-1]
                next_logits = torch.where(
                    next_logits < min_value,
                    torch.tensor(-float('inf'), device=device),
                    next_logits
                )
            
            # 避免特殊token
            next_logits[pad_id] = -float('inf')
            next_logits[eos_id] = -float('inf')
            
            # 采样下一个token
            probs = torch.softmax(next_logits, dim=-1)
            
            # 确保概率有效
            if torch.sum(probs) == 0:
                probs = torch.ones_like(probs) / len(probs)
            
            next_token = torch.multinomial(probs, num_samples=1).item()
            
            # 添加到生成序列
            generated.append(next_token)
            
            # 更新输入（只保留最后256个token，避免太长）
            new_input = torch.tensor([[next_token]], device=device)
            if input_ids.shape[1] < 256:
                input_ids = torch.cat([input_ids, new_input], dim=1)
            else:
                input_ids = torch.cat([input_ids[:, 1:], new_input], dim=1)
            
            # 停止条件
            if next_token == eos_id:
                break
            
            # 显示进度
            if (step + 1) % 20 == 0:
                current_text = "".join([id_to_token.get(t, "�") for t in generated[-20:]])
                print(f"  Generating... {step+1}/{max_new_tokens}: ...{current_text}")
    
    # 解码整个生成结果
    full_text = "".join([id_to_token.get(t, "�") for t in generated])
    
    return full_text

def interactive_generation():
    """交互式生成"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # 加载tokenizer
    with open("tokenizer.json", "r", encoding="utf-8") as f:
        token_data = json.load(f)
        token_to_id = token_data["token_to_id"]
        id_to_token = {v: k for k, v in token_to_id.items()}
        vocab = token_data["vocab"]
    
    print(f"Vocab size: {len(vocab)}")
    
    # 加载模型
    model = SimpleNovelModel(vocab_size=len(vocab), hidden_size=256, num_layers=2).to(device)
    
    # 查找可用的模型文件
    model_files = ["simple_novel_model_best.pth", "simple_novel_model_final.pth", "simple_novel_model.pth"]
    
    # 添加所有.pth文件
    for file in os.listdir("."):
        if file.endswith(".pth") and file not in model_files:
            model_files.append(file)
    
    loaded = False
    for model_file in model_files:
        if os.path.exists(model_file):
            if load_model(model, model_file, device):
                loaded = True
                break
            else:
                print(f"Failed to load {model_file}, trying next...")
    
    if not loaded:
        print("No valid model found! Please train first.")
        print("Available .pth files:")
        for file in os.listdir("."):
            if file.endswith(".pth"):
                print(f"  {file}")
        return
    
    print("\n" + "="*60)
    print("交互式小说生成器")
    print("输入提示词，模型将续写内容")
    print("输入 'quit' 退出")
    print("="*60)
    
    while True:
        print("\n" + "-"*40)
        prompt = input("请输入提示词: ").strip()
        
        if prompt.lower() in ['quit', 'exit', 'q']:
            print("退出程序")
            break
        
        if not prompt:
            print("提示词不能为空")
            continue
        
        # 生成参数
        try:
            length_input = input("生成长度 (默认200): ").strip()
            length = int(length_input) if length_input else 200
            
            temp_input = input("温度 (默认0.8): ").strip()
            temperature = float(temp_input) if temp_input else 0.8
        except:
            length = 200
            temperature = 0.8
            print("使用默认参数")
        
        print(f"\n生成中... (长度: {length}, 温度: {temperature})")
        
        # 生成文本
        generated = generate_with_prompt(
            model=model,
            prompt=prompt,
            token_to_id=token_to_id,
            id_to_token=id_to_token,
            max_new_tokens=length,
            temperature=temperature,
            top_k=30,
            device=device
        )
        
        print("\n" + "="*40)
        print("生成结果:")
        print("="*40)
        print(generated)
        print("="*40)
        
        # 保存结果
        save = input("\n是否保存结果? (y/n): ").strip().lower()
        if save == 'y':
            filename = input("文件名 (默认: generated.txt): ").strip()
            if not filename:
                filename = "generated.txt"
            
            with open(filename, "a", encoding="utf-8") as f:
                f.write(f"提示词: {prompt}\n")
                f.write(f"生成内容: {generated}\n")
                f.write("-" * 50 + "\n")
            print(f"已保存到 {filename}")

def main():
    """主函数"""
    if not os.path.exists("tokenizer.json"):
        print("请先运行 prepare_data.py 准备数据")
        return
    
    # 检查是否有.pth文件
    pth_files = [f for f in os.listdir(".") if f.endswith(".pth")]
    if not pth_files:
        print("请先运行 train.py 训练模型")
        print("可用命令:")
        print("  python prepare_data.py  # 准备数据")
        print("  python train.py         # 训练模型")
        return
    
    interactive_generation()

if __name__ == "__main__":
    main()