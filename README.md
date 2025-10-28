# DeepSpeed 简单实现
使用Deepspeed分布式训练框架实现一个简单MLP的训练

# Quick Start
1、安装依赖环境
```
pip install -r requirements.txt
```

2、运行训练脚本
```
deepspeed --num_gpus=1 deepspeed_train.py
```

训练输出示例
Step 0, Loss: 1.3145986795425415

Step 1, Loss: 1.3114124536514282

Step 2, Loss: 1.3082491159439087

Step 3, Loss: 1.3051095008850098

Step 4, Loss: 1.3019936084747314

Step 5, Loss: 1.2989020347595215

Step 6, Loss: 1.2958347797393799

Step 7, Loss: 1.2927920818328857

Step 8, Loss: 1.2897741794586182

# 使用Deepspeed微调Qwen模型
cuda版本要求
CUDA>=11.8

1、自定义deepspeed训练配置，修改ds_config.json
2、运行
```
deepspeed --num_gpus=1 deepspeed_dpo.py
```

# 训练数据集
数据集使用Human-Like DPO Dataset
