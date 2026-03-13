# prepare_data.py - 修复版，添加样本边界
import os
import json
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import re
from collections import Counter
import jieba
import jieba.analyse
import numpy as np
from utils import get_training_text, PAD_TOKEN_ID, BOS_TOKEN_ID, EOS_TOKEN_ID, UNK_TOKEN_ID

TOKENIZER_FILE = "tokenizer.json"
PARQUET_FILE = "novel_data.parquet"
SEQ_LEN = 256  # 序列长度
STRIDE = SEQ_LEN // 4  # 25%重叠
MAX_SAMPLES = 20000

def extract_jinyong_keywords(text):
    """提取金庸特有词汇"""
    jinyong_special = [
        # 常见招式
        "降龙十八掌", "凌波微步", "九阴真经", "九阳神功", "六脉神剑",
        "乾坤大挪移", "太极拳", "打狗棒法", "蛤蟆功", "一阳指",
        "黯然销魂掌", "独孤九剑", "辟邪剑法", "葵花宝典", "玄铁剑法",
        
        # 主要人物
        "郭靖", "黄蓉", "杨过", "小龙女", "张无忌", "赵敏",
        "令狐冲", "任盈盈", "乔峰", "段誉", "虚竹", "王语嫣",
        "韦小宝", "康熙", "周芷若", "灭绝师太", "东方不败",
        
        # 门派帮会
        "丐帮", "少林", "武当", "峨眉", "华山", "昆仑", "崆峒",
        "明教", "日月神教", "全真教", "古墓派", "桃花岛",
        
        # 地点
        "襄阳", "华山", "少林寺", "武当山", "光明顶", "黑木崖",
        "终南山", "桃花岛", "冰火岛", "侠客岛", "聚贤庄",
        
        # 文言词汇
        "之", "乎", "者", "也", "矣", "焉", "哉", "曰", "云",
        "吾", "汝", "尔", "卿", "在下", "阁下", "晚辈", "贫僧",
        "施主", "方丈", "掌门", "教主", "帮主",
        
        # 武侠动作
        "施展", "运功", "纵身", "拂袖", "抱拳", "过招", "交手",
        "喝道", "笑道", "说道", "问道", "答道", "沉吟", "冷笑",
        "轻功", "内力", "真气", "招式", "剑法", "掌法", "拳法",
    ]
    
    # 从文本中提取高频四字词
    words = jieba.lcut(text)
    four_char_words = [words[i] for i in range(len(words)-3) 
                      if len(words[i]) + len(words[i+1]) + len(words[i+2]) + len(words[i+3]) == 4]
    
    four_char_freq = Counter(four_char_words).most_common(100)
    additional_words = [word for word, freq in four_char_freq if freq > 5]
    
    return list(set(jinyong_special + additional_words))

def build_enhanced_tokenizer(full_text, max_vocab_size=8000):
    """构建增强版tokenizer"""
    
    print("Extracting JinYong keywords...")
    jinyong_keywords = extract_jinyong_keywords(full_text)
    print(f"Found {len(jinyong_keywords)} JinYong keywords")
    
    # 统计字符频率
    char_counter = Counter(full_text)
    total_chars = len(full_text)
    
    # 覆盖99.5%文本的字符
    sorted_chars = char_counter.most_common()
    cumulative = 0
    base_chars = []
    
    for char, count in sorted_chars:
        base_chars.append(char)
        cumulative += count
        if cumulative / total_chars >= 0.995:
            break
    
    print(f"Base characters: {len(base_chars)} (covers {cumulative/total_chars*100:.2f}% of text)")
    
    # 使用jieba分词统计词频
    print("Analyzing word frequency with jieba...")
    words = jieba.lcut(full_text)
    word_counter = Counter(words)
    
    # 过滤：只保留长度>=2且频率>=5的词
    filtered_words = [(word, freq) for word, freq in word_counter.items() 
                     if len(word) >= 2 and freq >= 5]
    filtered_words.sort(key=lambda x: x[1], reverse=True)
    
    # 构建词汇表
    vocab = ["[PAD]", "[BOS]", "[EOS]", "[UNK]"]
    
    # 添加基础字符
    vocab.extend(base_chars)
    
    # 添加金庸关键词
    for keyword in jinyong_keywords:
        if keyword not in vocab:
            vocab.append(keyword)
    
    # 添加高频词汇
    max_words = max_vocab_size - len(vocab)
    for word, freq in filtered_words:
        if word not in vocab and len(vocab) < max_vocab_size:
            vocab.append(word)
        if len(vocab) >= max_vocab_size:
            break
    
    print(f"Final vocab size: {len(vocab)}")
    
    # 创建token到ID的映射
    token_to_id = {token: idx for idx, token in enumerate(vocab)}
    
    return token_to_id, vocab

def tokenize_text(text, token_to_id):
    """使用构建的tokenizer进行分词"""
    tokens = []
    i = 0
    unk_count = 0
    
    while i < len(text):
        matched = False
        # 优先匹配长token（最多4个字符）
        for length in range(min(4, len(text)-i), 0, -1):
            candidate = text[i:i+length]
            if candidate in token_to_id:
                tokens.append(token_to_id[candidate])
                i += length
                matched = True
                break
        
        if not matched:
            # 使用[UNK]或回退到单字
            if text[i] in token_to_id:
                tokens.append(token_to_id[text[i]])
            else:
                tokens.append(UNK_TOKEN_ID)
                unk_count += 1
            i += 1
    
    return tokens, unk_count

def create_samples_with_boundaries(all_tokens, seq_len=256, stride=64):
    """
    关键修复：创建带有样本边界的训练样本
    """
    records = []
    
    created_count = 0
    
    for i in range(0, len(all_tokens) - seq_len, stride):
        if created_count >= MAX_SAMPLES:
            break
        
        # 构建包含多个独立样本的序列
        sequence = []
        eos_positions = []  # 明确定义为Python列表
        
        # 每个序列包含2个独立样本
        samples_per_window = 2
        tokens_per_sample = (seq_len // samples_per_window) - 2  # 减去BOS和EOS
        
        for sample_idx in range(samples_per_window):
            start_idx = i + sample_idx * tokens_per_sample
            end_idx = min(start_idx + tokens_per_sample, len(all_tokens))
            
            if start_idx >= end_idx:
                break
            
            # 获取当前样本的tokens
            sample_tokens = all_tokens[start_idx:end_idx]
            
            # 添加样本边界：BOS + 内容 + EOS
            sequence.append(BOS_TOKEN_ID)
            sequence.extend(sample_tokens)
            eos_pos = len(sequence)  # EOS将添加在这个位置
            sequence.append(EOS_TOKEN_ID)
            eos_positions.append(eos_pos)  # 添加到Python列表
        
        # 如果序列太短，填充PAD
        if len(sequence) < seq_len:
            sequence.extend([PAD_TOKEN_ID] * (seq_len - len(sequence)))
        else:
            sequence = sequence[:seq_len]
            # 调整EOS位置，确保不超过seq_len
            eos_positions = [pos for pos in eos_positions if pos < seq_len]
        
        # 检查UNK比例
        unk_ratio = sum(1 for t in sequence if t == UNK_TOKEN_ID) / seq_len
        
        if unk_ratio < 0.1:
            # 关键修复：确保eos_positions是标准的Python列表
            records.append({
                "input_ids": sequence,
                "eos_positions": list(eos_positions)  # 明确转换为Python列表
            })
            created_count += 1
    
    return records


def main():
    # Step 1: 获取文本
    print("Getting training text...")
    full_text = get_training_text(min_chars=300000)
    print(f"Total characters: {len(full_text)}")
    
    # Step 2: 构建或加载tokenizer
    if not os.path.exists(TOKENIZER_FILE):
        print("\nBuilding enhanced tokenizer...")
        token_to_id, vocab = build_enhanced_tokenizer(full_text, max_vocab_size=8000)
        
        with open(TOKENIZER_FILE, "w", encoding="utf-8") as f:
            json.dump({"token_to_id": token_to_id, "vocab": vocab}, f, ensure_ascii=False, indent=2)
        
        print(f"\nTokenizer saved to {TOKENIZER_FILE}")
    else:
        print("\nLoading existing tokenizer...")
        with open(TOKENIZER_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
            token_to_id = data["token_to_id"]
            vocab = data["vocab"]
        print(f"Vocab size: {len(vocab)}")
    
    # Step 3: 分词和创建训练样本
    if not os.path.exists(PARQUET_FILE):
        print("\nTokenizing and creating training samples with boundaries...")
        
        # 分词
        all_tokens, unk_count = tokenize_text(full_text, token_to_id)
        
        print(f"Total tokens: {len(all_tokens)}")
        print(f"UNK tokens: {unk_count} ({unk_count/len(all_tokens)*100:.2f}%)")
        
        # 关键修复：使用带有样本边界的样本创建
        records = create_samples_with_boundaries(
            all_tokens, seq_len=SEQ_LEN, stride=STRIDE
        )
        
        print(f"\nCreated {len(records)} training samples")
        
        # 计算平均每个序列的样本数
        if records:
            avg_samples = sum(len(rec["eos_positions"]) for rec in records) / len(records)
            print(f"Average samples per sequence: {avg_samples:.1f}")
        else:
            print("ERROR: No training samples created!")
            return
        
        # 显示样本信息
        print("\nSample information (with boundaries):")
        if len(records) > 0:
            sample = records[0]["input_ids"][:40]
            decoded = []
            for t in sample:
                if t < len(vocab):
                    token_str = vocab[t]
                    if token_str == "[BOS]":
                        decoded.append("⟨BOS⟩")
                    elif token_str == "[EOS]":
                        decoded.append("⟨EOS⟩")
                    elif token_str == "[PAD]":
                        decoded.append("⟨PAD⟩")
                    elif token_str == "[UNK]":
                        decoded.append("⟨UNK⟩")
                    else:
                        decoded.append(token_str)
                else:
                    decoded.append("[INV]")
            
            print(f"First sample (first 40 tokens):")
            print(f"  Decoded: {''.join(decoded)}")
            print(f"  EOS positions: {records[0]['eos_positions']}")
            print(f"  Type of eos_positions: {type(records[0]['eos_positions'])}")
        
        # 保存为Parquet
        df = pd.DataFrame(records)
        
        # 确保所有eos_positions都是Python列表
        if 'eos_positions' in df.columns:
            df['eos_positions'] = df['eos_positions'].apply(lambda x: list(x) if isinstance(x, (list, np.ndarray)) else [])
        
        table = pa.Table.from_pandas(df)
        pq.write_table(table, PARQUET_FILE)
        print(f"\nSaved {len(records)} samples to {PARQUET_FILE}")
        
        # 保存样本统计信息
        stats = {
            "total_samples": len(records),
            "sequence_length": SEQ_LEN,
            "stride": STRIDE,
            "total_tokens": len(all_tokens),
            "vocab_size": len(vocab),
            "unk_ratio": unk_count/len(all_tokens),
            "avg_samples_per_sequence": avg_samples if records else 0
        }
        
        with open("data_stats.json", "w", encoding="utf-8") as f:
            json.dump(stats, f, indent=2)
        print(f"Data statistics saved to data_stats.json")

if __name__ == "__main__":
    jieba.initialize()
    main()