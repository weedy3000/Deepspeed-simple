# cuda>=11.8
# 1. 解决tokenizers并行警告（必须放在最开头）
import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# 2. 导入依赖库
from transformers import (
    AutoTokenizer, 
    AutoModelForCausalLM,
    set_seed,
    BitsAndBytesConfig
)
from trl import DPOTrainer, DPOConfig
from peft import LoraConfig, get_peft_model
import torch
from datasets import Dataset
import json

# 3. 基础配置
set_seed(42)  # 确保可复现性
model_name = "../autodl-fs/model/qwen2.5_3b"  # 替换为你的模型路径
output_dir = "./deepspeed_save_model"        # 输出路径

# 4. 加载分词器
tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
tokenizer.pad_token = tokenizer.eos_token  # 设置pad token

# 5. 加载模型（4bit量化节省显存，适配RTX 40系列）
# bnb_config = BitsAndBytesConfig(
#     load_in_4bit=True,
#     bnb_4bit_use_double_quant=True,
#     bnb_4bit_quant_type="nf4",
#     bnb_4bit_compute_dtype=torch.float16
# )

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    #quantization_config=bnb_config,
    torch_dtype=torch.float16,
    trust_remote_code=True,
    device_map=None  # 由DeepSpeed管理设备
)

# 6. 准备DPO数据集
with open('./dpo_data/data.json', 'r') as f:  # 替换为你的数据路径
    dpo_data = json.load(f)

dataset = Dataset.from_dict({
    "prompt": [d["prompt"] for d in dpo_data],
    "chosen": [d["chosen"] for d in dpo_data],
    "rejected": [d["rejected"] for d in dpo_data]
})

# 7. 数据格式化（适配Qwen对话格式）
def format_dpo_examples(examples):
    formatted = {"prompt": [], "chosen": [], "rejected": []}
    for i in range(len(examples["prompt"])):
        prompt = f"<|im_start|>user\n{examples['prompt'][i]}<|im_end|>\n<|im_start|>assistant\n"
        formatted["prompt"].append(prompt)
        formatted["chosen"].append(prompt + examples["chosen"][i] + tokenizer.eos_token)
        formatted["rejected"].append(prompt + examples["rejected"][i] + tokenizer.eos_token)
    return formatted

dataset = dataset.map(format_dpo_examples, batched=True)

# 8. 配置LoRA（适配Qwen 2.5结构）
lora_config = LoraConfig(
    r=8,
    lora_alpha=32,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
    inference_mode=False
)
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()  # 打印可训练参数比例

# 9. 配置DeepSpeed训练参数
dpo_config = DPOConfig(
    beta=0.1,                   # DPO核心参数
    learning_rate=2e-5,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=4,
    num_train_epochs=5,
    logging_steps=10,
    save_steps=200,
    save_total_limit=2,
    fp16=True,                  # 与ds_config.json一致
    gradient_checkpointing=True, # 节省显存
    optim="adamw_torch",        # 原生优化器，避免CPU Adam编译
    adam_beta1=0.9,
    adam_beta2=0.999,
    adam_epsilon=1e-8,
    remove_unused_columns=False,
    output_dir="./dpo_deepspeed",
    report_to="tensorboard",
    evaluation_strategy="no",
    load_best_model_at_end=False,
    ddp_find_unused_parameters=False,
    group_by_length=False,
    deepspeed="./ds_config.json",  # 指向修正后的配置文件
    local_rank=int(os.environ.get("LOCAL_RANK", -1)),
)

# 10. 初始化训练器并开始训练
dpo_trainer = DPOTrainer(
    model=model,
    ref_model=None,  # 自动创建参考模型
    args=dpo_config,
    tokenizer=tokenizer,
    train_dataset=dataset,
    beta=0.1,
    max_prompt_length=256,
    max_length=512
)

print("开始训练...")
dpo_trainer.train()

# 11. 保存模型（仅主进程保存，避免分布式冲突）
if dpo_trainer.is_world_process_zero():
    dpo_trainer.save_model(output_dir)
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(f"训练完成！LoRA适配器已保存至: {output_dir}")