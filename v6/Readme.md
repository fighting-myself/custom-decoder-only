# v6版本，在v5版本基础上，平衡优化速度和质量

# 使用小说模式（默认）
python generate.py

# 使用对话模式
python generate.py --mode dialogue

# 使用描写模式
python generate.py --mode descriptive

# 使用创意模式
python generate.py --mode creative

交互命令：

# 显示所有配置
configs

# 切换模式
set novel      # 小说模式
set dialogue   # 对话模式
set descriptive # 描写模式
set creative   # 创意模式

# 调整参数
adjust temperature 0.90
adjust top_p 0.90
adjust repetition_penalty 1.20

# 显示示例提示词
example

# 显示当前参数
params