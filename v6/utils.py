# utils.py - 支持灵活配置的优化版本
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


# ==================== 配置类 ====================

class ModelConfig:
    """模型配置类，支持灵活的参数调整"""
    def __init__(self):
        # 基础配置
        self.vocab_size = 8000  # 词汇表大小，实际会从tokenizer加载
        
        # 核心架构参数
        self.hidden_size = 512      # 隐藏层维度（可调）
        self.num_layers = 12        # Transformer层数（可调）
        self.num_heads = 8          # 注意力头数（可调）
        self.intermediate_size = None  # FFN中间维度，自动计算
        
        # 技术选项
        self.use_rope = True        # 使用旋转位置编码
        self.use_rmsnorm = True     # 使用RMSNorm
        self.use_swiglu = True      # 使用SwiGLU激活
        
        # 训练参数
        self.dropout = 0.1
        self.max_seq_len = 2048
        
        # 计算中间维度
        self._calculate_intermediate_size()
    
    def _calculate_intermediate_size(self):
        """计算FFN中间维度"""
        if self.intermediate_size is None:
            # 标准Transformer：4倍隐藏维度
            # SwiGLU需要额外考虑：通常中间维度是隐藏维度的2/3 * 4倍
            if self.use_swiglu:
                # LLaMA风格：intermediate_size = 4 * hidden_size * 2/3
                self.intermediate_size = int(4 * self.hidden_size * 2 / 3)
                # 确保是128的倍数（为了性能优化）
                self.intermediate_size = (self.intermediate_size + 127) // 128 * 128
            else:
                self.intermediate_size = 4 * self.hidden_size
    
    def update(self, **kwargs):
        """更新配置参数"""
        for key, value in kwargs.items():
            if hasattr(self, key):
                setattr(self, key, value)
        
        # 重新计算相关维度
        self._calculate_intermediate_size()
    
    def validate(self):
        """验证配置是否有效"""
        errors = []
        
        # 验证隐藏维度
        if self.hidden_size <= 0:
            errors.append("hidden_size must be positive")
        
        # 验证层数
        if self.num_layers <= 0:
            errors.append("num_layers must be positive")
        
        # 验证头数
        if self.num_heads <= 0:
            errors.append("num_heads must be positive")
        
        # 验证隐藏维度可被头数整除
        if self.hidden_size % self.num_heads != 0:
            errors.append(f"hidden_size ({self.hidden_size}) must be divisible by num_heads ({self.num_heads})")
        
        # 验证中间维度
        if self.intermediate_size <= 0:
            errors.append("intermediate_size must be positive")
        
        if errors:
            raise ValueError(f"Invalid model configuration: {', '.join(errors)}")
    
    def __str__(self):
        return f"""
Model Configuration:
-------------------
Core Architecture:
  hidden_size:      {self.hidden_size}
  num_layers:       {self.num_layers}
  num_heads:        {self.num_heads}
  head_dim:         {self.hidden_size // self.num_heads}
  intermediate_size: {self.intermediate_size}
  
Features:
  RoPE:             {self.use_rope}
  RMSNorm:          {self.use_rmsnorm}
  SwiGLU:           {self.use_swiglu}
  
Constraints:
  hidden_size % num_heads == 0: {self.hidden_size % self.num_heads == 0}
        """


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
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_heads
        self.head_dim = config.hidden_size // config.num_heads
        
        # 验证头维度
        assert self.hidden_size % self.num_heads == 0, \
            f"hidden_size {self.hidden_size} must be divisible by num_heads {self.num_heads}"
        
        # 线性投影层
        self.q_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
        self.k_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
        self.v_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
        self.o_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
        
        # 旋转位置编码
        self.rope = RotaryPositionalEmbedding(self.head_dim, config.max_seq_len)
        
        # 缩放因子
        self.scale = 1.0 / math.sqrt(self.head_dim)
        
        # Dropout层
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)

    def forward(self, x, attention_mask=None):
        batch_size, seq_len, _ = x.shape
        
        # 计算Q、K、V
        q = self.q_proj(x)  # [batch_size, seq_len, hidden_size]
        k = self.k_proj(x)
        v = self.v_proj(x)
        
        # 重塑为多头
        q = q.view(batch_size, seq_len, self.num_heads, self.head_dim)
        k = k.view(batch_size, seq_len, self.num_heads, self.head_dim)
        v = v.view(batch_size, seq_len, self.num_heads, self.head_dim)
        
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
                if attention_mask.size(0) == batch_size * self.num_heads:
                    attention_mask = attention_mask.view(batch_size, self.num_heads, seq_len, seq_len)
                elif attention_mask.size(0) == batch_size:
                    attention_mask = attention_mask.unsqueeze(1).expand(-1, self.num_heads, -1, -1)
            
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
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        
        # 自注意力（使用RoPE）
        self.self_attn = RotaryMultiheadAttention(config)
        
        if config.use_swiglu:
            # 前馈网络（使用SwiGLU）
            # SwiGLU: gate_proj + up_proj -> gate * up -> down_proj
            self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
            self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
            self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)
        else:
            # 传统FFN (GeLU激活)
            self.fc1 = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
            self.fc2 = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)
        
        # 归一化层
        if config.use_rmsnorm:
            self.input_norm = RMSNorm(self.hidden_size)
            self.post_attn_norm = RMSNorm(self.hidden_size)
        else:
            self.input_norm = nn.LayerNorm(self.hidden_size)
            self.post_attn_norm = nn.LayerNorm(self.hidden_size)
        
        # Dropout
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x, attention_mask=None):
        # 输入归一化
        x_norm = self.input_norm(x)
        
        # 自注意力（带残差连接）
        attn_output = self.self_attn(x_norm, attention_mask)
        x = x + self.dropout(attn_output)
        
        # 前馈网络
        x_norm = self.post_attn_norm(x)
        
        if self.config.use_swiglu:
            # SwiGLU: Swish(xW_gate) * (xW_up)
            gate = F.silu(self.gate_proj(x_norm))  # Swish激活
            up = self.up_proj(x_norm)
            ffn_output = gate * up
            ffn_output = self.down_proj(ffn_output)
        else:
            # 传统FFN
            ffn_output = F.gelu(self.fc1(x_norm))
            ffn_output = self.fc2(ffn_output)
        
        x = x + self.dropout(ffn_output)
        
        return x


class OptimizedNovelModel(nn.Module):
    """优化的Novel模型，支持灵活配置"""
    def __init__(self, vocab_size: int, config: ModelConfig = None):
        super().__init__()
        
        # 使用提供的配置或创建默认配置
        if config is None:
            config = ModelConfig()
        
        self.config = config
        self.config.vocab_size = vocab_size
        self.config.validate()  # 验证配置
        
        self.vocab_size = vocab_size
        self.hidden_size = config.hidden_size
        self.num_layers = config.num_layers
        self.num_heads = config.num_heads
        
        # 词嵌入
        self.embed = nn.Embedding(vocab_size, self.hidden_size)
        
        # 优化的Decoder层
        self.layers = nn.ModuleList([
            OptimizedDecoderLayer(config)
            for _ in range(self.num_layers)
        ])
        
        # 输出归一化
        if config.use_rmsnorm:
            self.norm = RMSNorm(self.hidden_size)
        else:
            self.norm = nn.LayerNorm(self.hidden_size)
        
        # 输出层
        self.lm_head = nn.Linear(self.hidden_size, vocab_size, bias=False)
        
        # 权重初始化
        self._init_weights()
        
        # 打印模型信息
        print(self.config)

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
            if self.config.use_swiglu:
                nn.init.xavier_uniform_(layer.gate_proj.weight)
                nn.init.xavier_uniform_(layer.up_proj.weight)
                nn.init.xavier_uniform_(layer.down_proj.weight)
            else:
                nn.init.xavier_uniform_(layer.fc1.weight)
                nn.init.xavier_uniform_(layer.fc2.weight)
        
        # 输出层
        nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.02)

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
            attention_mask = attention_mask.repeat_interleave(self.num_heads, dim=0)
        else:
            # 标准因果掩码
            attention_mask = self.create_causal_mask(seq_len, device)
            attention_mask = attention_mask.unsqueeze(0).repeat(batch_size * self.num_heads, 1, 1)
        
        # 通过Decoder层
        for layer in self.layers:
            x = layer(x, attention_mask)
        
        # 最终归一化
        x = self.norm(x)
        
        # 输出logits
        logits = self.lm_head(x)
        
        return logits
    
    def get_param_count(self):
        """获取参数数量统计"""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        return {
            'total': total_params,
            'trainable': trainable_params,
            'embedding': self.embed.weight.numel(),
            'layers': sum(p.numel() for layer in self.layers for p in layer.parameters()),
            'output': self.lm_head.weight.numel()
        }


# ==================== 预定义模型配置 ====================

def create_model_config(preset: str = "medium", **kwargs):
    """
    创建预定义的模型配置
    preset: "tiny", "small", "medium", "large", "xlarge"
    """
    presets = {
        "tiny": {
            "hidden_size": 256,
            "num_layers": 6,
            "num_heads": 4,
        },
        "small": {
            "hidden_size": 384,
            "num_layers": 8,
            "num_heads": 6,
        },
        "medium": {
            "hidden_size": 512,
            "num_layers": 12,
            "num_heads": 8,
        },
        "large": {
            "hidden_size": 768,
            "num_layers": 16,
            "num_heads": 12,
        },
        "xlarge": {
            "hidden_size": 1024,
            "num_layers": 24,
            "num_heads": 16,
        }
    }
    
    if preset not in presets:
        raise ValueError(f"Unknown preset: {preset}. Available: {list(presets.keys())}")
    
    config = ModelConfig()
    config.update(**presets[preset])
    config.update(**kwargs)  # 覆盖自定义参数
    
    return config


# 为兼容性保留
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