# utils.py - 完全重写模型部分
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import Counter
import random
import math
import os

class SimpleNovelModel(nn.Module):
    def __init__(self, vocab_size, hidden_size=256, num_layers=2):
        super().__init__()
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        
        # 嵌入层
        self.embed = nn.Embedding(vocab_size, hidden_size)
        
        # 位置编码
        self.pos_embed = nn.Embedding(2048, hidden_size)  # 最大序列长度2048
        
        # 简化的Transformer decoder层
        self.decoder_layers = nn.ModuleList([
            DecoderLayer(hidden_size, nhead=8, dim_feedforward=hidden_size * 4)
            for _ in range(num_layers)
        ])
        
        # 层归一化
        self.norm = nn.LayerNorm(hidden_size)
        
        # 输出层
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
        
        # 权重绑定（可选）
        self.lm_head.weight = self.embed.weight
        
        # 初始化
        self._init_weights()
    
    def _init_weights(self):
        """初始化权重"""
        nn.init.normal_(self.embed.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.pos_embed.weight, mean=0.0, std=0.02)
        
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
    
    def create_causal_mask(self, seq_len, device):
        """创建因果掩码：下三角矩阵"""
        mask = torch.triu(torch.ones(seq_len, seq_len, device=device), diagonal=1)
        mask = mask.masked_fill(mask == 1, float('-inf'))
        return mask
    
    def forward(self, input_ids):
        batch_size, seq_len = input_ids.shape
        device = input_ids.device
        
        # 词嵌入
        x = self.embed(input_ids)  # [batch, seq_len, hidden]
        
        # 位置嵌入
        positions = torch.arange(seq_len, device=device).unsqueeze(0).expand(batch_size, -1)
        pos_embeds = self.pos_embed(positions)
        x = x + pos_embeds
        
        # 创建因果掩码
        causal_mask = self.create_causal_mask(seq_len, device)
        
        # 通过decoder层
        for layer in self.decoder_layers:
            x = layer(x, causal_mask)
        
        # 层归一化
        x = self.norm(x)
        
        # 输出logits
        logits = self.lm_head(x)
        
        return logits


class DecoderLayer(nn.Module):
    """简化的decoder层，只有自注意力"""
    def __init__(self, hidden_size, nhead=8, dim_feedforward=2048, dropout=0.1):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(hidden_size, nhead, dropout=dropout, batch_first=True)
        
        # Feed-forward网络
        self.linear1 = nn.Linear(hidden_size, dim_feedforward)
        self.linear2 = nn.Linear(dim_feedforward, hidden_size)
        self.dropout = nn.Dropout(dropout)
        
        # 层归一化
        self.norm1 = nn.LayerNorm(hidden_size)
        self.norm2 = nn.LayerNorm(hidden_size)
        
        # Dropout层
        self.attn_dropout = nn.Dropout(dropout)
        self.ff_dropout = nn.Dropout(dropout)
        
    def forward(self, x, causal_mask):
        # 自注意力（带因果掩码）
        residual = x
        attn_output, _ = self.self_attn(
            x, x, x, 
            attn_mask=causal_mask,
            need_weights=False
        )
        x = self.norm1(residual + self.attn_dropout(attn_output))
        
        # Feed-forward网络
        residual = x
        ff_output = self.linear2(F.gelu(self.linear1(x)))
        x = self.norm2(residual + self.ff_dropout(ff_output))
        
        return x


def get_training_text(min_chars=60000):
    """
    简单的文本获取函数：
    1. 如果存在 custom_text.txt，则加载
    2. 否则使用 generate_long_novel_text 生成，并保存到 custom_text.txt
    """
    text_file = "custom_text.txt"
    
    if os.path.exists(text_file):
        print(f"Loading text from {text_file}...")
        try:
            with open(text_file, "r", encoding="utf-8") as f:
                text = f.read()
            print(f"Loaded {len(text)} characters from custom text.")
            return text
        except Exception as e:
            print(f"Error loading {text_file}: {e}")
            print("Using generated text instead.")
    
    # 如果没有文件或加载失败，使用生成的文本
    print("custom_text.txt not found or empty, generating text...")
    text = generate_long_novel_text(min_chars=min_chars)
    
    # 保存生成的文本到 custom_text.txt
    generated_file = "custom_text.txt"
    with open(generated_file, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"Generated text saved to {generated_file}")
    
    return text

def generate_long_novel_text(min_chars=60000):
    """
    生成一条超长连续小说文本（无换行，或极少换行）
    使用循环模板，但加入角色状态延续（简化版）
    """
    characters = ["沈墨", "苏婉", "叶雪", "秦川", "林风", "楚河"]
    actions = [
        "执伞而立", "焚香煮茶", "踏月而来", "独坐高楼", "御风而行",
        "挥剑断情", "凝望远方", "低语呢喃", "策马奔腾", "笑看风云"
    ]
    places = [
        "雪山之巅", "古寺钟声", "皇城宫阙", "幽谷秘境", "昆仑墟中",
        "江南水乡", "大漠孤烟", "星河之下", "青云山巅", "忘川河边"
    ]
    themes = [
        "浮生若梦", "快意恩仇", "宿命轮回", "爱恨交织", "天命难违",
        "道法自然", "红尘万丈", "侠骨柔情", "逆天改命", "家国天下"
    ]

    text = ""
    current_char = random.choice(characters)
    
    while len(text) < min_chars:
        # 保持角色几轮不变，增加连贯性
        if random.random() < 0.3:
            current_char = random.choice(characters)
        
        action = random.choice(actions)
        place = random.choice(places)
        theme = random.choice(themes)
        
        # 构造一句，不加换行！
        sentence = f"{current_char}{action}，于{place}，{theme}。"
        text += sentence
    
    return text

def build_simple_tokenizer(full_text, max_vocab_size=2000):
    """构建tokenizer，根据文本长度动态调整词汇表大小"""
    counter = Counter(full_text)
    
    # 动态计算合适的词汇表大小
    unique_chars = len(counter)
    text_length = len(full_text)
    
    # 经验法则：词汇表大小 = min(文本长度的1%, 最大词汇表大小)
    suggested_vocab_size = min(max(100, int(text_length * 0.01)), max_vocab_size)
    vocab_size = min(unique_chars, suggested_vocab_size) + 3  # +3 for special tokens
    
    print(f"Text statistics: {text_length} chars, {unique_chars} unique chars")
    print(f"Suggested vocab size: {vocab_size} (max: {max_vocab_size})")
    
    # 取最常见的字符
    vocab_chars = [char for char, _ in counter.most_common(vocab_size - 3)]
    vocab = ["[PAD]", "[BOS]", "[EOS]"] + vocab_chars
    token_to_id = {token: idx for idx, token in enumerate(vocab)}
    
    # 计算覆盖率
    covered_chars = sum(count for char, count in counter.items() if char in vocab_chars)
    coverage = covered_chars / text_length * 100
    
    print(f"Vocab coverage: {coverage:.2f}% of text")
    print(f"Top 10 most common characters: {list(counter.most_common(10))}")
    
    return token_to_id, vocab