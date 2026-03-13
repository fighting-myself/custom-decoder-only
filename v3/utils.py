# utils.py - 修复FFN维度问题的版本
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


# ==================== 核心组件 ====================

class RMSNorm(nn.Module):
    """RMSNorm：更稳定、更快的层归一化"""
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def _norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x):
        return self.weight * self._norm(x.float()).type_as(x)


def precompute_freqs_cis(dim: int, end: int, theta: float = 10000.0):
    """预计算旋转位置编码的频率"""
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)[: (dim // 2)].float() / dim))
    t = torch.arange(end, device=freqs.device)
    freqs = torch.outer(t, freqs).float()
    
    # 生成复数形式的旋转矩阵
    freqs_cis = torch.polar(torch.ones_like(freqs), freqs)
    return freqs_cis


def reshape_for_broadcast(freqs_cis: torch.Tensor, x: torch.Tensor):
    """重塑频率张量以便广播"""
    ndim = x.ndim
    assert 0 <= 1 < ndim
    assert freqs_cis.shape == (x.shape[1], x.shape[-1])
    shape = [d if i == 1 or i == ndim - 1 else 1 for i, d in enumerate(x.shape)]
    return freqs_cis.view(*shape)


def apply_rotary_emb(
    xq: torch.Tensor,
    xk: torch.Tensor,
    freqs_cis: torch.Tensor,
):
    """应用旋转位置编码"""
    xq_ = torch.view_as_complex(xq.float().reshape(*xq.shape[:-1], -1, 2))
    xk_ = torch.view_as_complex(xk.float().reshape(*xk.shape[:-1], -1, 2))
    
    # 重塑频率以便广播
    freqs_cis = reshape_for_broadcast(freqs_cis, xq_)
    
    # 应用旋转
    xq_out = torch.view_as_real(xq_ * freqs_cis).flatten(3)
    xk_out = torch.view_as_real(xk_ * freqs_cis).flatten(3)
    
    return xq_out.type_as(xq), xk_out.type_as(xk)


class RotaryPositionalEmbedding(nn.Module):
    """RoPE旋转位置编码"""
    def __init__(self, dim, max_seq_len=2048, theta=10000.0):
        super().__init__()
        self.dim = dim
        self.max_seq_len = max_seq_len
        self.theta = theta
        self.freqs_cis = None
        
        # 预计算频率
        self.precompute_freqs()

    def precompute_freqs(self):
        """预计算旋转矩阵"""
        self.freqs_cis = precompute_freqs_cis(self.dim, self.max_seq_len, self.theta)

    def forward(self, x, start_pos=0):
        """应用旋转位置编码"""
        seq_len = x.shape[1]
        
        # 确保有足够的预计算长度
        if self.freqs_cis is None or seq_len > self.freqs_cis.shape[0]:
            self.freqs_cis = precompute_freqs_cis(self.dim, max(seq_len, self.max_seq_len), self.theta)
        
        # 选择当前序列长度的频率
        freqs_cis = self.freqs_cis[start_pos:start_pos + seq_len].to(x.device)
        
        # 应用旋转编码
        return apply_rotary_emb(x, x, freqs_cis)


class RotaryMultiheadAttention(nn.Module):
    """集成RoPE的多头注意力"""
    def __init__(self, hidden_size, nhead=8, dropout=0.1):
        super().__init__()
        assert hidden_size % nhead == 0
        
        self.hidden_size = hidden_size
        self.nhead = nhead
        self.head_dim = hidden_size // nhead
        self.dropout = dropout
        
        # 线性投影层
        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.k_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.v_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        
        # 旋转位置编码
        self.rope = RotaryPositionalEmbedding(self.head_dim)
        
        # 缩放因子
        self.scale = 1.0 / math.sqrt(self.head_dim)
        
        # Dropout层
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

    def forward(self, x, attention_mask=None):
        batch_size, seq_len, _ = x.shape
        
        # 计算Q、K、V
        q = self.q_proj(x)  # [batch_size, seq_len, hidden_size]
        k = self.k_proj(x)
        v = self.v_proj(x)
        
        # 重塑为多头
        q = q.view(batch_size, seq_len, self.nhead, self.head_dim)
        k = k.view(batch_size, seq_len, self.nhead, self.head_dim)
        v = v.view(batch_size, seq_len, self.nhead, self.head_dim)
        
        # 应用旋转位置编码
        q_rot, k_rot = self.rope(q)
        
        # 转置以便计算注意力
        q_rot = q_rot.transpose(1, 2)  # [batch_size, nhead, seq_len, head_dim]
        k_rot = k_rot.transpose(1, 2)
        v = v.transpose(1, 2)
        
        # 计算注意力分数
        attn_scores = torch.matmul(q_rot, k_rot.transpose(-2, -1)) * self.scale
        
        # 应用注意力掩码
        if attention_mask is not None:
            # 确保掩码形状正确
            if attention_mask.dim() == 3:
                if attention_mask.size(0) == batch_size * self.nhead:
                    attention_mask = attention_mask.view(batch_size, self.nhead, seq_len, seq_len)
                elif attention_mask.size(0) == batch_size:
                    attention_mask = attention_mask.unsqueeze(1).expand(-1, self.nhead, -1, -1)
            
            attn_scores = attn_scores + attention_mask
        
        # Softmax和Dropout
        attn_probs = F.softmax(attn_scores, dim=-1)
        attn_probs = self.attn_dropout(attn_probs)
        
        # 应用注意力到V
        attn_output = torch.matmul(attn_probs, v)
        
        # 重塑回原始形状
        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.view(batch_size, seq_len, self.hidden_size)
        
        # 输出投影
        output = self.o_proj(attn_output)
        output = self.resid_dropout(output)
        
        return output


class OptimizedDecoderLayer(nn.Module):
    """优化的Decoder层：使用RMSNorm和RoPE"""
    def __init__(self, hidden_size, nhead=8, dim_feedforward=2048, dropout=0.1):
        super().__init__()
        self.hidden_size = hidden_size
        self.dim_feedforward = dim_feedforward
        
        # 自注意力（使用RoPE）
        self.self_attn = RotaryMultiheadAttention(hidden_size, nhead, dropout)
        
        # 前馈网络（使用SwiGLU）
        # 注意：对于SwiGLU，中间维度通常是4倍隐藏层大小，但分成两部分给gate和up
        intermediate_size = dim_feedforward * 2  # 因为SwiGLU需要两倍的计算
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)
        
        # 归一化层（使用RMSNorm）
        self.input_norm = RMSNorm(hidden_size)
        self.post_attn_norm = RMSNorm(hidden_size)
        
        # Dropout
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, attention_mask=None):
        # 输入归一化
        x_norm = self.input_norm(x)
        
        # 自注意力（带残差连接）
        attn_output = self.self_attn(x_norm, attention_mask)
        x = x + self.dropout(attn_output)
        
        # 前馈网络（SwiGLU激活）
        x_norm = self.post_attn_norm(x)
        
        # SwiGLU: Swish(xW_gate) * (xW_up)
        gate = F.silu(self.gate_proj(x_norm))  # Swish激活
        up = self.up_proj(x_norm)
        ffn_output = gate * up
        
        # 下投影
        ffn_output = self.down_proj(ffn_output)
        x = x + self.dropout(ffn_output)
        
        return x


class OptimizedNovelModel(nn.Module):
    """优化的Novel模型，集成RoPE和RMSNorm"""
    def __init__(self, vocab_size, hidden_size=512, num_layers=12, nhead=8):
        super().__init__()
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.nhead = nhead
        
        # 词嵌入
        self.embed = nn.Embedding(vocab_size, hidden_size)
        
        # 优化的Decoder层
        self.layers = nn.ModuleList([
            OptimizedDecoderLayer(hidden_size, nhead=nhead,
                                dim_feedforward=hidden_size * 4,  # 4倍扩展
                                dropout=0.1)
            for _ in range(num_layers)
        ])
        
        # 输出归一化
        self.norm = RMSNorm(hidden_size)
        
        # 输出层
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
        
        # 权重初始化
        self._init_weights()

    def _init_weights(self):
        """优化的权重初始化"""
        # 嵌入层
        nn.init.normal_(self.embed.weight, mean=0.0, std=0.02)
        
        # 注意力层
        for layer in self.layers:
            # QKV投影层
            nn.init.xavier_uniform_(layer.self_attn.q_proj.weight, gain=1/math.sqrt(2))
            nn.init.xavier_uniform_(layer.self_attn.k_proj.weight, gain=1/math.sqrt(2))
            nn.init.xavier_uniform_(layer.self_attn.v_proj.weight, gain=1/math.sqrt(2))
            nn.init.xavier_uniform_(layer.self_attn.o_proj.weight, gain=1/math.sqrt(2))
            
            # FFN层
            nn.init.xavier_uniform_(layer.gate_proj.weight)
            nn.init.xavier_uniform_(layer.up_proj.weight)
            nn.init.xavier_uniform_(layer.down_proj.weight)
        
        # 输出层
        nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.02)
        
        # 应用权重绑定（可选，可提升效果）
        # self.lm_head.weight = self.embed.weight

    def create_causal_mask(self, seq_len, device):
        """创建因果掩码"""
        mask = torch.triu(torch.ones(seq_len, seq_len, device=device), diagonal=1)
        return mask.masked_fill(mask == 1, float('-inf'))

    def create_sample_aware_mask(self, seq_len, eos_positions, device):
        """创建样本感知的因果掩码"""
        # 基础因果掩码
        mask = torch.tril(torch.ones(seq_len, seq_len, device=device))
        
        # 阻断跨样本注意力
        for eos_pos in eos_positions:
            if eos_pos + 1 < seq_len:
                mask[eos_pos+1:, :eos_pos+1] = 0
        
        return mask.masked_fill(mask == 0, float('-inf'))

    def forward(self, input_ids, eos_positions=None):
        batch_size, seq_len = input_ids.shape
        device = input_ids.device
        
        # 词嵌入
        x = self.embed(input_ids)
        
        # 创建注意力掩码
        if eos_positions is not None and any(len(eps) > 0 for eps in eos_positions):
            # 样本感知掩码
            attention_masks = []
            for b in range(batch_size):
                if b < len(eos_positions) and eos_positions[b]:
                    mask = self.create_sample_aware_mask(seq_len, eos_positions[b], device)
                else:
                    mask = self.create_causal_mask(seq_len, device)
                attention_masks.append(mask)
            
            attention_mask = torch.stack(attention_masks, dim=0)
            attention_mask = attention_mask.repeat_interleave(self.nhead, dim=0)
        else:
            # 标准因果掩码
            attention_mask = self.create_causal_mask(seq_len, device)
            attention_mask = attention_mask.unsqueeze(0).repeat(batch_size * self.nhead, 1, 1)
        
        # 通过Decoder层
        for layer in self.layers:
            x = layer(x, attention_mask)
        
        # 最终归一化
        x = self.norm(x)
        
        # 输出logits
        logits = self.lm_head(x)
        
        return logits


# 为兼容性保留原模型类名
SimpleNovelModel = OptimizedNovelModel


# ==================== 数据准备函数 ====================

def get_training_text(min_chars=300000):
    """获取训练文本"""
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