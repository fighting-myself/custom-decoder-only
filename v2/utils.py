# utils.py - 修复注意力掩码形状问题
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import Counter
import random
import math
import os
import json

# 全局常量定义
PAD_TOKEN_ID = 0
BOS_TOKEN_ID = 1
EOS_TOKEN_ID = 2
UNK_TOKEN_ID = 3

class SimpleNovelModel(nn.Module):
    def __init__(self, vocab_size, hidden_size=512, num_layers=12, nhead=8):
        super().__init__()
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.nhead = nhead
        
        # 嵌入层
        self.embed = nn.Embedding(vocab_size, hidden_size)
        
        # 位置编码
        self.pos_embed = nn.Embedding(2048, hidden_size)
        
        # Decoder层
        self.decoder_layers = nn.ModuleList([
            DecoderLayer(hidden_size, nhead=nhead, 
                        dim_feedforward=hidden_size * 4,
                        dropout=0.1)
            for _ in range(num_layers)
        ])
        
        # 层归一化
        self.norm = nn.LayerNorm(hidden_size)
        
        # 输出层
        self.lm_head = nn.Linear(hidden_size, vocab_size)
        
        # 初始化权重
        self._init_weights()
    
    def _init_weights(self):
        """改进的权重初始化"""
        nn.init.normal_(self.embed.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.pos_embed.weight, mean=0.0, std=0.02)
        
        for layer in self.decoder_layers:
            nn.init.xavier_uniform_(layer.linear1.weight)
            nn.init.xavier_uniform_(layer.linear2.weight)
            nn.init.zeros_(layer.linear1.bias)
            nn.init.zeros_(layer.linear2.bias)
        
        nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.02)
        if self.lm_head.bias is not None:
            nn.init.zeros_(self.lm_head.bias)
    
    def create_causal_mask(self, seq_len, device):
        """创建标准因果掩码"""
        mask = torch.triu(torch.ones(seq_len, seq_len, device=device), diagonal=1)
        mask = mask.masked_fill(mask == 1, float('-inf'))
        return mask
    
    def create_sample_aware_mask(self, seq_len, eos_positions, device):
        """
        创建样本感知的因果掩码
        """
        # 基础因果掩码
        mask = torch.tril(torch.ones(seq_len, seq_len, device=device))
        
        # 阻断跨样本注意力
        for eos_pos in eos_positions:
            if eos_pos + 1 < seq_len:
                # 阻止eos_pos之后的token看到eos_pos之前的token
                mask[eos_pos+1:, :eos_pos+1] = 0
        
        # 转换为标准注意力掩码格式（下三角为0，其他为-inf）
        mask = mask.masked_fill(mask == 0, float('-inf'))
        
        return mask
    
    def forward(self, input_ids, eos_positions=None):
        """
        前向传播，支持样本感知训练
        """
        batch_size, seq_len = input_ids.shape
        device = input_ids.device
        
        # 词嵌入
        x = self.embed(input_ids)
        
        # 位置嵌入
        positions = torch.arange(seq_len, device=device).unsqueeze(0).expand(batch_size, -1)
        pos_embeds = self.pos_embed(positions)
        x = x + pos_embeds
        
        # 创建注意力掩码
        if eos_positions is not None and any(len(eps) > 0 for eps in eos_positions):
            # 为每个样本创建样本感知掩码
            attention_masks = []
            for b in range(batch_size):
                if b < len(eos_positions) and eos_positions[b]:
                    # 使用样本感知掩码
                    mask = self.create_sample_aware_mask(seq_len, eos_positions[b], device)
                else:
                    # 回退到标准因果掩码
                    mask = self.create_causal_mask(seq_len, device)
                attention_masks.append(mask)
            
            # 将掩码堆叠为形状 [batch_size * nhead, seq_len, seq_len]
            # MultiheadAttention 期望掩码形状为 [L, L] 或 [N*num_heads, L, L]
            attention_mask = torch.stack(attention_masks, dim=0)  # [batch_size, seq_len, seq_len]
            # 扩展为 [batch_size * nhead, seq_len, seq_len]
            attention_mask = attention_mask.repeat_interleave(self.nhead, dim=0)
        else:
            # 使用标准因果掩码，所有样本相同
            attention_mask = self.create_causal_mask(seq_len, device)
            # 扩展为 [batch_size * nhead, seq_len, seq_len]
            attention_mask = attention_mask.unsqueeze(0).repeat(batch_size * self.nhead, 1, 1)
        
        # 通过decoder层
        for layer in self.decoder_layers:
            x = layer(x, attention_mask)
        
        # 层归一化
        x = self.norm(x)
        
        # 输出logits
        logits = self.lm_head(x)
        
        return logits


class DecoderLayer(nn.Module):
    """优化的decoder层"""
    def __init__(self, hidden_size, nhead=8, dim_feedforward=2048, dropout=0.1):
        super().__init__()
        self.hidden_size = hidden_size
        
        # 自注意力
        self.self_attn = nn.MultiheadAttention(
            hidden_size, nhead, dropout=dropout, 
            batch_first=True
        )
        
        # Feed-forward网络
        self.linear1 = nn.Linear(hidden_size, dim_feedforward)
        self.linear2 = nn.Linear(dim_feedforward, hidden_size)
        
        # 层归一化
        self.norm1 = nn.LayerNorm(hidden_size)
        self.norm2 = nn.LayerNorm(hidden_size)
        
        # Dropout层
        self.dropout = nn.Dropout(dropout)
        self.ff_dropout = nn.Dropout(dropout)
    
    def forward(self, x, attention_mask):
        # 自注意力
        residual = x
        attn_output, _ = self.self_attn(
            x, x, x,
            attn_mask=attention_mask,
            need_weights=False
        )
        x = self.norm1(residual + self.dropout(attn_output))
        
        # Feed-forward网络
        residual = x
        ff_output = self.linear2(F.gelu(self.linear1(x)))
        x = self.norm2(residual + self.ff_dropout(ff_output))
        
        return x


def get_training_text(min_chars=300000):
    """
    获取训练文本
    """
    text_file = "custom_text.txt"
    
    if os.path.exists(text_file):
        print(f"Loading text from {text_file}...")
        try:
            with open(text_file, "r", encoding="utf-8") as f:
                text = f.read()
            
            if len(text) >= min_chars:
                print(f"Loaded {len(text)} characters")
                return text
            else:
                print(f"Text too short ({len(text)} chars), need at least {min_chars}")
        except Exception as e:
            print(f"Error loading {text_file}: {e}")
    
    # 如果没有足够文本，使用示例文本
    print(f"Generating sample text ({min_chars} chars)...")
    return generate_jinyong_style_text(min_chars)


def generate_jinyong_style_text(min_chars):
    """生成金庸风格示例文本"""
    templates = [
        "{name}见{scene}，心知{action}，当下{reaction}。",
        "只听{name}喝道：{dialogue}，随即{action}。",
        "{name}施展{skill}，一招{skill_name}，{description}。",
        "{place}之上，{name1}与{name2}相对而立，{atmosphere}。",
        "{name}沉吟片刻，道：{dialogue}。",
        "但见{name}{action}，{description}，果然{comment}。",
        "{name}运起{skill}，{description}，直向{target}{action}。",
        "这正是{skill_name}中的精妙招式，{description}。",
    ]
    
    names = ["郭靖", "黄蓉", "杨过", "小龙女", "张无忌", "赵敏", 
             "令狐冲", "任盈盈", "乔峰", "段誉", "虚竹", "王语嫣"]
    skills = ["降龙十八掌", "打狗棒法", "黯然销魂掌", "玉女心经", "九阳神功",
             "乾坤大挪移", "独孤九剑", "吸星大法", "六脉神剑", "北冥神功"]
    places = ["华山之巅", "襄阳城外", "少林寺前", "光明顶上", "黑木崖边",
             "终南山下", "桃花岛中", "冰火岛上", "聚贤庄内"]
    
    text = ""
    while len(text) < min_chars:
        template = random.choice(templates)
        
        filled = template.format(
            name=random.choice(names),
            name1=random.choice(names),
            name2=random.choice([n for n in names if n != "name1"]),
            scene=random.choice(["此情此景", "对方招式", "四周环境"]),
            action=random.choice(["不妙", "机会来了", "需全力以赴"]),
            reaction=random.choice(["凝神戒备", "暗运内力", "摆开架势"]),
            dialogue=random.choice(["看招", "得罪了", "请赐教", "小心了"]),
            skill=random.choice(skills),
            skill_name=random.choice(["亢龙有悔", "飞龙在天", "神龙摆尾"]),
            description=random.choice(["威力惊人", "精妙绝伦", "变幻莫测"]),
            place=random.choice(places),
            atmosphere=random.choice(["气氛凝重", "杀气弥漫", "一触即发"]),
            comment=random.choice(["名不虚传", "非同小可", "了不得"]),
            target=random.choice(["对方", "敌人", "对手"])
        )
        
        text += filled
    
    return text[:min_chars]


def load_vocab():
    """加载词汇表"""
    with open("tokenizer.json", "r", encoding="utf-8") as f:
        data = json.load(f)
        return data["vocab"]