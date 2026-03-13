# generate.py - 兼容新版模型配置
import os
import torch
import json
import numpy as np
from utils import OptimizedNovelModel, create_model_config, ModelConfig, PAD_TOKEN_ID, BOS_TOKEN_ID, EOS_TOKEN_ID, UNK_TOKEN_ID
import argparse
import time
from typing import List, Dict, Tuple, Optional


# ==================== 辅助函数 ====================

def nucleus_sampling(logits: torch.Tensor, top_p: float = 0.9, temperature: float = 1.0):
    """优化的核采样函数"""
    logits = logits / max(temperature, 1e-8)
    probs = torch.softmax(logits, dim=-1)
    
    # 按概率排序
    sorted_probs, sorted_indices = torch.sort(probs, descending=True)
    cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
    
    # 移除累计概率超过top_p的token
    sorted_indices_to_remove = cumulative_probs > top_p
    sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
    sorted_indices_to_remove[..., 0] = 0
    
    indices_to_remove = sorted_indices[sorted_indices_to_remove]
    probs[indices_to_remove] = 0
    
    # 重新归一化
    if probs.sum() > 0:
        probs = probs / probs.sum()
    else:
        probs = torch.ones_like(probs) / len(probs)
    
    # 采样
    next_token = torch.multinomial(probs, num_samples=1).item()
    return next_token


def encode_prompt(prompt: str, token_to_id: Dict[str, int]) -> List[int]:
    """编码提示词，支持多字符token"""
    prompt_tokens = []
    i = 0
    
    while i < len(prompt):
        matched = False
        # 优先匹配长token（最多4个字符）
        for length in range(min(4, len(prompt) - i), 0, -1):
            candidate = prompt[i:i + length]
            if candidate in token_to_id:
                prompt_tokens.append(token_to_id[candidate])
                i += length
                matched = True
                break
        
        if not matched:
            # 回退到单字或UNK
            char = prompt[i]
            if char in token_to_id:
                prompt_tokens.append(token_to_id[char])
            else:
                prompt_tokens.append(UNK_TOKEN_ID)
            i += 1
    
    return prompt_tokens if prompt_tokens else [BOS_TOKEN_ID]


def decode_tokens(token_ids: List[int], id_to_token: Dict[int, str]) -> str:
    """解码token为文本"""
    text = ""
    for token_id in token_ids:
        if token_id == EOS_TOKEN_ID:
            break
        if token_id in id_to_token:
            token_str = id_to_token[token_id]
            if token_str in ["[BOS]", "[EOS]", "[PAD]", "[UNK]"]:
                text += f"⟨{token_str[1:-1]}⟩"
            else:
                text += token_str
        else:
            text += "�"
    return text


def extract_model_config_from_checkpoint(checkpoint_path: str) -> ModelConfig:
    """从检查点文件中提取模型配置"""
    try:
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
        
        if isinstance(checkpoint, dict) and 'config' in checkpoint:
            # 从检查点加载配置
            config_dict = checkpoint['config']
            config = ModelConfig()
            
            # 更新配置参数
            for key, value in config_dict.items():
                if hasattr(config, key):
                    setattr(config, key, value)
            
            # 重新计算中间维度
            config._calculate_intermediate_size()
            
            print(f"Loaded model config from checkpoint:")
            print(f"  hidden_size: {config.hidden_size}")
            print(f"  num_layers: {config.num_layers}")
            print(f"  num_heads: {config.num_heads}")
            
            return config
        else:
            # 默认配置
            print("No config found in checkpoint, using default medium config")
            return create_model_config("medium")
            
    except Exception as e:
        print(f"Error loading config from checkpoint: {e}")
        # 回退到默认配置
        return create_model_config("medium")


def load_model_and_tokenizer(model_path: str, device: torch.device):
    """加载模型和tokenizer"""
    # 加载tokenizer
    with open("tokenizer.json", "r", encoding="utf-8") as f:
        token_data = json.load(f)
        token_to_id = token_data["token_to_id"]
        id_to_token = {v: k for k, v in token_to_id.items()}
        vocab = token_data["vocab"]
    
    print(f"Vocab size: {len(vocab)}")
    print(f"Special tokens: PAD={PAD_TOKEN_ID}, BOS={BOS_TOKEN_ID}, "
          f"EOS={EOS_TOKEN_ID}, UNK={UNK_TOKEN_ID}")
    
    # 从检查点提取模型配置
    config = extract_model_config_from_checkpoint(model_path)
    
    # 创建模型
    model = OptimizedNovelModel(
        vocab_size=len(vocab),
        config=config
    ).to(device)
    
    # 加载模型权重
    print(f"Loading model from {model_path}...")
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
        print("Model loaded successfully")
        
        if 'epoch' in checkpoint:
            print(f"Trained for {checkpoint['epoch'] + 1} epochs")
        if 'best_loss' in checkpoint:
            print(f"Best loss: {checkpoint['best_loss']:.6f}")
        
        # 打印参数统计
        param_stats = model.get_param_count()
        print(f"Model parameters: {param_stats['total']:,}")
        
    else:
        model.load_state_dict(checkpoint)
        print("Model weights loaded")
    
    model.eval()
    return model, token_to_id, id_to_token


# ==================== 生成函数 ====================

def generate_text(
    model: OptimizedNovelModel,
    prompt: str,
    token_to_id: Dict[str, int],
    id_to_token: Dict[int, str],
    max_length: int = 200,
    temperature: float = 0.8,
    top_p: float = 0.9,
    repetition_penalty: float = 1.2,
    device: torch.device = torch.device('cpu')
) -> Tuple[str, float]:
    """
    生成文本
    """
    # 编码提示词
    prompt_tokens = encode_prompt(prompt, token_to_id)
    input_ids = torch.tensor([prompt_tokens], device=device)
    
    generated_ids = prompt_tokens.copy()
    
    # 重复惩罚跟踪
    generated_set = set(prompt_tokens)
    
    # 计时
    start_time = time.time()
    total_tokens = 0
    
    with torch.no_grad():
        for step in range(max_length):
            # 准备当前输入
            current_input = torch.tensor([generated_ids[-min(256, len(generated_ids)):]], device=device)
            
            # 前向传播
            logits = model(current_input)[0, -1, :]
            
            # 重复惩罚
            for token_id in generated_set:
                if token_id < len(logits):
                    logits[token_id] = logits[token_id] / repetition_penalty
            
            # 特殊token处理
            logits[PAD_TOKEN_ID] = -float('inf')
            
            # 采样
            next_token = nucleus_sampling(logits, top_p=top_p, temperature=temperature)
            
            # 更新
            generated_ids.append(next_token)
            generated_set.add(next_token)
            
            # 停止条件
            if next_token == EOS_TOKEN_ID:
                break
            
            total_tokens += 1
    
    # 计算速度
    end_time = time.time()
    elapsed = end_time - start_time
    tokens_per_second = total_tokens / elapsed if elapsed > 0 else 0
    
    # 解码
    text = decode_tokens(generated_ids, id_to_token)
    
    return text, tokens_per_second


# ==================== 交互式界面 ====================

def interactive_mode(model_path: Optional[str] = None):
    """交互式生成模式"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # 查找模型文件
    if model_path is None:
        model_files = [
            "simple_novel_model_best.pth",
            "simple_novel_model_final.pth", 
            "simple_novel_model_latest.pth"
        ]
        
        for file in os.listdir("."):
            if file.endswith(".pth") and file not in model_files:
                model_files.append(file)
        
        model_path = None
        for file in model_files:
            if os.path.exists(file):
                model_path = file
                break
    
    if not model_path:
        print("No model found! Please train a model first.")
        print("Run: python train.py")
        return
    
    # 加载模型
    model, token_to_id, id_to_token = load_model_and_tokenizer(model_path, device)
    
    print("\n" + "="*60)
    print("金庸风格小说生成器")
    print("="*60)
    print("提示：输入'quit'退出，'reset'重置参数")
    print("示例提示词：郭靖、华山论剑、只见那、黄蓉笑道")
    print("="*60)
    
    # 默认参数
    current_params = {
        'temperature': 0.8,
        'top_p': 0.9,
        'max_length': 150,
        'repetition_penalty': 1.2
    }
    
    while True:
        print("\n" + "-"*40)
        
        # 显示当前参数
        print("当前参数:")
        for key, value in current_params.items():
            print(f"  {key}: {value}")
        
        # 获取输入
        prompt = input("\n请输入提示词: ").strip()
        
        if prompt.lower() in ['quit', 'exit', 'q']:
            print("退出程序")
            break
        
        if prompt.lower() == 'reset':
            current_params = {
                'temperature': 0.8,
                'top_p': 0.9,
                'max_length': 150,
                'repetition_penalty': 1.2
            }
            print("参数已重置")
            continue
        
        if not prompt:
            print("提示词不能为空")
            continue
        
        # 询问是否调整参数
        adjust = input("调整参数? (y/n, default=n): ").strip().lower()
        if adjust in ['y', 'yes']:
            try:
                temp = input(f"温度 (当前{current_params['temperature']}): ").strip()
                if temp:
                    current_params['temperature'] = float(temp)
                
                topp = input(f"Top-p (当前{current_params['top_p']}): ").strip()
                if topp:
                    current_params['top_p'] = float(topp)
                
                length = input(f"长度 (当前{current_params['max_length']}): ").strip()
                if length:
                    current_params['max_length'] = int(length)
                
                penalty = input(f"重复惩罚 (当前{current_params['repetition_penalty']}): ").strip()
                if penalty:
                    current_params['repetition_penalty'] = float(penalty)
            except:
                print("输入无效，使用默认参数")
        
        # 生成文本
        print(f"\n正在生成... (温度: {current_params['temperature']}, 长度: {current_params['max_length']})")
        
        try:
            generated, tokens_per_sec = generate_text(
                model=model,
                prompt=prompt,
                token_to_id=token_to_id,
                id_to_token=id_to_token,
                max_length=current_params['max_length'],
                temperature=current_params['temperature'],
                top_p=current_params['top_p'],
                repetition_penalty=current_params['repetition_penalty'],
                device=device
            )
            
            print("\n" + "="*40)
            print("生成结果:")
            print("="*40)
            print(generated)
            print("="*40)
            print(f"生成速度: {tokens_per_sec:.1f} tokens/秒")
            
            # 保存选项
            save = input("\n是否保存结果? (y/n): ").strip().lower()
            if save == 'y':
                filename = input("文件名 (默认: generated.txt): ").strip()
                if not filename:
                    filename = "generated.txt"
                
                with open(filename, "a", encoding="utf-8") as f:
                    f.write(f"提示词: {prompt}\n")
                    f.write(f"参数: {current_params}\n")
                    f.write(f"速度: {tokens_per_sec:.1f} tokens/秒\n")
                    f.write(f"生成内容: {generated}\n")
                    f.write("-" * 60 + "\n")
                print(f"已保存到 {filename}")
                
        except Exception as e:
            print(f"生成时出错: {e}")
            import traceback
            traceback.print_exc()


def batch_mode(prompts_file: str, output_file: str, **kwargs):
    """批量生成模式"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 加载模型
    model_path = kwargs.get('model_path', 'simple_novel_model_best.pth')
    model, token_to_id, id_to_token = load_model_and_tokenizer(model_path, device)
    
    # 读取提示词
    with open(prompts_file, 'r', encoding='utf-8') as f:
        prompts = [line.strip() for line in f if line.strip()]
    
    print(f"Loaded {len(prompts)} prompts from {prompts_file}")
    
    # 生成并保存
    total_tokens = 0
    start_time = time.time()
    
    with open(output_file, 'w', encoding='utf-8') as f:
        for i, prompt in enumerate(prompts):
            print(f"Generating for prompt {i+1}/{len(prompts)}: {prompt[:30]}...")
            
            generated, tokens_per_sec = generate_text(
                model=model,
                prompt=prompt,
                token_to_id=token_to_id,
                id_to_token=id_to_token,
                max_length=kwargs.get('max_length', 150),
                temperature=kwargs.get('temperature', 0.8),
                top_p=kwargs.get('top_p', 0.9),
                repetition_penalty=kwargs.get('repetition_penalty', 1.2),
                device=device
            )
            
            f.write(f"Prompt {i+1}: {prompt}\n")
            f.write(f"Speed: {tokens_per_sec:.1f} tokens/sec\n")
            f.write(f"Generated: {generated}\n")
            f.write("-" * 60 + "\n")
            
            total_tokens += kwargs.get('max_length', 150)
    
    # 统计信息
    end_time = time.time()
    elapsed = end_time - start_time
    overall_tokens_per_sec = total_tokens / elapsed if elapsed > 0 else 0
    
    print(f"\n批量生成完成!")
    print(f"总时间: {elapsed:.2f}秒")
    print(f"平均速度: {overall_tokens_per_sec:.1f} tokens/秒")
    print(f"所有生成结果已保存到 {output_file}")


# ==================== 主函数 ====================

def main():
    parser = argparse.ArgumentParser(description="金庸风格小说生成器")
    parser.add_argument('--mode', choices=['interactive', 'batch'], default='interactive',
                       help='生成模式: interactive (交互式) 或 batch (批量)')
    parser.add_argument('--prompts', type=str, help='批量生成时的提示词文件')
    parser.add_argument('--output', type=str, default='batch_output.txt',
                       help='批量生成输出文件')
    parser.add_argument('--model', type=str, default='simple_novel_model_best.pth',
                       help='模型文件路径')
    parser.add_argument('--length', type=int, default=150,
                       help='生成文本长度')
    parser.add_argument('--temperature', type=float, default=0.8,
                       help='采样温度')
    parser.add_argument('--top_p', type=float, default=0.9,
                       help='Top-p采样参数')
    
    args = parser.parse_args()
    
    # 检查必要文件
    if not os.path.exists("tokenizer.json"):
        print("Error: tokenizer.json not found. Run prepare_data.py first.")
        return
    
    if args.mode == 'batch':
        if not args.prompts or not os.path.exists(args.prompts):
            print("Error: Prompts file not specified or not found.")
            return
        
        batch_mode(
            prompts_file=args.prompts,
            output_file=args.output,
            model_path=args.model,
            max_length=args.length,
            temperature=args.temperature,
            top_p=args.top_p,
            repetition_penalty=1.2
        )
    else:
        interactive_mode(args.model)


if __name__ == "__main__":
    main()