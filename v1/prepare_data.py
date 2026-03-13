# prepare_data.py - 优化版
import os
import json
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import re
from collections import Counter
import jieba
import jieba.analyse
from utils import get_training_text
TOKENIZER_FILE = "tokenizer.json"
PARQUET_FILE = "novel_data.parquet"
SEQ_LEN = 256  # 增加序列长度
STRIDE = SEQ_LEN // 4  # 25%重叠，增加训练样本
MAX_SAMPLES = 20000  # 最多样本数

def extract_jinyong_keywords(text):
    """提取金庸特有词汇"""
    # 手动定义金庸高频词汇（根据实际分析）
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
    
    # 从文本中提取高频四字词（金庸特色）
    words = jieba.lcut(text)
    four_char_words = [words[i] for i in range(len(words)-3) 
                      if len(words[i]) + len(words[i+1]) + len(words[i+2]) + len(words[i+3]) == 4]
    
    four_char_freq = Counter(four_char_words).most_common(100)
    additional_words = [word for word, freq in four_char_freq if freq > 5]
    
    return list(set(jinyong_special + additional_words))

def build_enhanced_tokenizer(full_text, max_vocab_size=8000):
    """构建增强版tokenizer，包含金庸特有词汇"""
    
    # 1. 提取金庸关键词
    print("Extracting JinYong keywords...")
    jinyong_keywords = extract_jinyong_keywords(full_text)
    print(f"Found {len(jinyong_keywords)} JinYong keywords")
    
    # 2. 统计字符频率
    char_counter = Counter(full_text)
    total_chars = len(full_text)
    unique_chars = len(char_counter)
    
    # 3. 动态计算字符词汇表大小
    # 经验公式：覆盖99.5%文本的字符
    sorted_chars = char_counter.most_common()
    cumulative = 0
    base_chars = []
    
    for char, count in sorted_chars:
        base_chars.append(char)
        cumulative += count
        if cumulative / total_chars >= 0.995:
            break
    
    print(f"Base characters: {len(base_chars)} (covers {cumulative/total_chars*100:.2f}% of text)")
    
    # 4. 使用jieba分词统计词频
    print("Analyzing word frequency with jieba...")
    words = jieba.lcut(full_text)
    word_counter = Counter(words)
    
    # 过滤：只保留长度>=2且频率>=5的词
    filtered_words = [(word, freq) for word, freq in word_counter.items() 
                     if len(word) >= 2 and freq >= 5]
    filtered_words.sort(key=lambda x: x[1], reverse=True)
    
    # 5. 构建词汇表
    vocab = ["[PAD]", "[BOS]", "[EOS]", "[UNK]"]  # 特殊token
    
    # 添加基础字符
    vocab.extend(base_chars)
    
    # 添加金庸关键词（确保不被拆分）
    for keyword in jinyong_keywords:
        if keyword not in vocab:
            vocab.append(keyword)
    
    # 添加高频词汇（直到达到最大词汇表大小）
    max_words = max_vocab_size - len(vocab)
    for word, freq in filtered_words:
        if word not in vocab and len(vocab) < max_vocab_size:
            vocab.append(word)
        if len(vocab) >= max_vocab_size:
            break
    
    print(f"Final vocab size: {len(vocab)}")
    
    # 6. 创建token到ID的映射
    token_to_id = {token: idx for idx, token in enumerate(vocab)}
    
    # 7. 计算覆盖率和UNK率
    char_coverage = sum(count for char, count in char_counter.items() 
                       if char in token_to_id) / total_chars * 100
    
    # 测试分词
    test_text = full_text[:500]
    test_tokens = []
    i = 0
    while i < len(test_text):
        # 尝试匹配最长词汇
        matched = False
        for length in range(4, 0, -1):  # 优先匹配4字词
            if i + length <= len(test_text):
                candidate = test_text[i:i+length]
                if candidate in token_to_id:
                    test_tokens.append(candidate)
                    i += length
                    matched = True
                    break
        if not matched:
            test_tokens.append(test_text[i])
            i += 1
    
    print(f"\nTokenizer analysis:")
    print(f"  Vocab size: {len(vocab)}")
    print(f"  Char coverage: {char_coverage:.2f}%")
    print(f"  Sample tokenization ({len(test_tokens)} tokens):")
    print(f"    {test_tokens[:20]}...")
    
    return token_to_id, vocab

def tokenize_text(text, token_to_id):
    """使用构建的tokenizer进行分词"""
    tokens = []
    i = 0
    unk_count = 0
    vocab = list(token_to_id.keys())
    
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
                tokens.append(3)  # [UNK] token
                unk_count += 1
            i += 1
    
    return tokens, unk_count

def main():
    # Step 1: 获取文本
    print("Getting training text...")
    full_text = get_training_text(min_chars=300000)  # 确保足够文本
    print(f"Total characters: {len(full_text)}")
    
    # Step 2: 构建tokenizer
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
        print("\nTokenizing and creating training samples...")
        
        # 分词
        all_tokens, unk_count = tokenize_text(full_text, token_to_id)
        
        print(f"Total tokens: {len(all_tokens)}")
        print(f"UNK tokens: {unk_count} ({unk_count/len(all_tokens)*100:.2f}%)")
        
        # 生成训练样本（滑动窗口）
        records = []
        created_count = 0
        skipped_count = 0
        
        for i in range(0, len(all_tokens) - SEQ_LEN, STRIDE):
            if created_count >= MAX_SAMPLES:
                break
                
            chunk = all_tokens[i:i+SEQ_LEN]
            
            # 检查UNK比例
            unk_ratio = sum(1 for t in chunk if t == 3) / SEQ_LEN
            
            if unk_ratio < 0.1:  # UNK比例低于10%
                records.append({"input_ids": chunk})
                created_count += 1
            else:
                skipped_count += 1
        
        print(f"\nCreated {created_count} training samples")
        print(f"Skipped {skipped_count} samples (too many UNK)")
        
        if created_count == 0:
            print("\nERROR: No training samples created!")
            print("Try increasing the vocab size or text length.")
            return
        
        # 显示样本信息
        print("\nSample information:")
        if len(records) > 0:
            sample = records[0]["input_ids"][:30]
            decoded = []
            for t in sample:
                if t < len(vocab):
                    decoded.append(vocab[t])
                else:
                    decoded.append("[INV]")
            
            print(f"First sample (first 30 tokens):")
            print(f"  Tokens: {sample}")
            print(f"  Decoded: {''.join(decoded)}")
            print(f"  UNK ratio: {sum(1 for t in sample if t == 3)/len(sample)*100:.1f}%")
        
        # 保存为Parquet
        df = pd.DataFrame(records)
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
            "unk_ratio": unk_count/len(all_tokens)
        }
        
        with open("data_stats.json", "w", encoding="utf-8") as f:
            json.dump(stats, f, indent=2)
        print(f"Data statistics saved to data_stats.json")

if __name__ == "__main__":
    # 确保jieba使用精确模式
    jieba.initialize()
    main()