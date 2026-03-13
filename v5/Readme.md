# v5版本，在v4版本基础上，优化了代码结构，支持自定义配置头、层、维度。调整kvcache生成优化，流式输出

# 自定义配置
python train.py --hidden-size 768 --num-layers 12 --num-heads 16

# 确保 hidden-size // num-heads == 0