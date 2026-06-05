# Project 1: 模型后训练两阶段算法对比

## 1. 项目概述

在统一的预训练 MoE 基座模型上，分两阶段系统性对比 6 种后训练算法：

- **第一阶段（SFT）**：Full SFT vs LoRA SFT vs QLoRA SFT — 对比参数效率
- **第二阶段（RLHF）**：DPO vs PPO vs GRPO — 对比对齐策略

两阶段串行，第二阶段统一从 Full SFT 权重出发。

### 运行方式

所有训练脚本从 `minimind/trainer/` 目录下执行，使用 `uv run` 激活虚拟环境：

```bash
cd minimind/trainer
uv run python train_full_sft.py --from_weight pretrain --use_moe 1 ...
```

相对路径说明（相对于 `minimind/trainer/`）：

| PLAN 中的路径 | 实际绝对路径 | 脚本参数中的写法 |
|--------------|-------------|----------------|
| `./source/pretrain_768_moe.pth` | `minimind/source/` | `--from_weight pretrain --save_dir ../source` |
| `./dataset/sft_t2t_mini.jsonl` | `minimind/dataset/` | `--data_path ../dataset/...` |
| `./model/` (tokenizer) | `minimind/model/` | `tokenizer_path=../model` (hardcoded) |
| `./internlm2-1_8b-reward/` | `project1_rebuild/internlm2-1_8b-reward/` | `--reward_model_path ../internlm2-1_8b-reward` |
| `./output/...pth` | `minimind/out/` | `--save_dir ../out` (默认) |

## 2. 固定配置

| 配置项 | 值 |
|--------|-----|
| 基座模型 | `./source/pretrain_768_moe.pth` |
| 模型架构 | MiniMind MoE, hidden_size=768 |
| 随机种子 | 42 |
| 最大序列长度 | 2048 |
| SFT 阶段 epochs | 1 |
| RLHF 阶段 epochs | 1 |
| SFT 阶段 learning_rate | 2e-5 |
| RLHF 阶段 learning_rate | 1e-6 |

## 3. 第一阶段：SFT 对比

### 3.1 数据

- 路径：`./dataset/sft_t2t_mini.jsonl`
- 格式：`{"conversations": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}`
- 样本数：~905K

### 3.2 三种 SFT 方法

| 方法 | 脚本路径 | 训练器 | 可训练参数 | 输出权重 |
|------|----------|--------|-----------|----------|
| Full SFT | `./trainer/train_full_sft.py` | SFTTrainer / 原生 Trainer | 全部 (~26M) | `./output/full_sft_768_moe.pth` |
| LoRA SFT | `./trainer/train_lora.py` | PEFT + SFTTrainer | LoRA 层 (~1-2%) | `./output/lora_sft_768_moe.pth` |
| QLoRA SFT | `./trainer/train_qlora.py` (新建) | bitsandbytes + PEFT + SFTTrainer | LoRA 层 (4-bit 量化基座) | `./output/qlora_sft_768_moe.pth` |

### 3.3 超参数

| 参数 | Full SFT | LoRA SFT | QLoRA SFT |
|------|----------|----------|-----------|
| epochs | 1 | 1 | 1 |
| learning_rate | 2e-5 | 2e-5 | 2e-5 |
| max_seq_len | 2048 | 2048 | 2048 |
| batch_size | 8 | 8 | 8 |
| optimizer | AdamW | AdamW | paged_adamw_8bit |
| seed | 42 | 42 | 42 |
| dtype | bfloat16 | bfloat16 | nf4 (base) + bf16 (compute) |
| LoRA rank | - | 16 | 16 |
| LoRA alpha | - | 32 | 32 |
| LoRA target_modules | - | q_proj, v_proj | q_proj, v_proj |
| from_weight | `./source/pretrain_768_moe.pth` | 同左 | 同左 |

### 3.4 实现说明

#### Full SFT (`./trainer/train_full_sft.py`)

基于 minimind 现有 `train_full_sft.py` 适配：
- 加载 `pretrain_768_moe.pth` 权重（MoE 架构，需设置 `use_moe=True`）
- 修改 data_path 指向 `./dataset/sft_t2t_mini.jsonl`
- 修改 max_seq_len=2048, epochs=1, lr=2e-5, seed=42
- 保存完整权重到 `./output/full_sft_768_moe.pth`
- 训练结束时记录 metrics（见 §5）

#### LoRA SFT (`./trainer/train_lora.py`)

基于 minimind 现有 `train_lora.py` 适配：
- 同样加载 `pretrain_768_moe.pth`
- 使用 `model_lora.py` 中的 `apply_lora()` 注入 LoRA 层
- 只训练 LoRA 参数，冻结其余
- 保存方式：将 LoRA 权重合并回主模型，保存完整权重到 `./output/lora_sft_768_moe.pth`（方便阶段2统一加载）
- 同时保存纯 adapter 权重（用于对比文件大小）

#### QLoRA SFT (`./trainer/train_qlora.py` — 新建)

关键改动点：
```
需要新增依赖：bitsandbytes
核心逻辑：
1. 用 bitsandbytes 将基座模型量化为 4-bit (NF4)
2. 在量化后的模型上注入 LoRA adapter
3. 只训练 LoRA 参数（compute dtype = bfloat16）
4. 使用 paged_adamw_8bit 优化器（进一步节省显存）
5. 训练完成后 merge + dequantize，保存完整 fp16 权重
```

**注意**：MiniMind 是自定义模型，不是 HuggingFace 标准模型。需要手动实现量化逻辑：
- 方案 A：用 `bitsandbytes.nn.Linear4bit` 替换模型中的 `nn.Linear` 层，再注入 LoRA
- 方案 B：将 MiniMind 注册为 HF 模型（已继承 `PreTrainedModel`），走 `BitsAndBytesConfig` 标准流程
- 推荐方案 B，因为 MiniMind 已继承 `PreTrainedModel`，理论上兼容

## 4. 第二阶段：RLHF 对齐对比

### 4.1 数据

- 路径：`./dataset/rlaif.jsonl`
- 预期格式：`{"prompt": "...", "chosen": "...", "rejected": "..."}`

**⚠️ 数据格式注意**：minimind 原始 `rlaif.jsonl` 的格式是 `{"conversations": [{role, content}, ...]}` — 只有多轮对话，没有 chosen/rejected 字段。需要确认：
- 你是否会提前准备好 prompt/chosen/rejected 格式的数据？
- 如果沿用原始格式：DPO 需要另外使用 `dpo.jsonl`（已有 chosen/rejected），PPO/GRPO 只取 conversations 中的 user 部分作为 prompt

- Reward Model 本地路径：`./internlm2-1_8b-reward`（已下载）

### 4.2 SFT 基座

- 统一使用：`./source/full_sft_768_moe.pth`
- 该权重作为 DPO 的 reference model 和 PPO/GRPO 的初始 policy

### 4.3 三种对齐方法

| 方法 | 脚本路径 | 训练器 | 额外模型 | 输出权重 |
|------|----------|--------|---------|----------|
| DPO | `./trainer/train_dpo.py` | DPOTrainer | ref_model (冻结) | `./output/dpo_768_moe.pth` |
| PPO | `./trainer/train_ppo.py` | PPOTrainer + RewardTrainer | ref_model + reward_model + critic | `./output/ppo_768_moe.pth` |
| GRPO | `./trainer/train_grpo.py` | 自实现 (参考 DeepSeek Math) | ref_model + reward_model | `./output/grpo_768_moe.pth` |

### 4.4 超参数

| 参数 | DPO | PPO | GRPO |
|------|-----|-----|------|
| epochs | 1 | 1 | 1 |
| learning_rate | 1e-6 | 1e-6 | 1e-6 |
| max_seq_len | 2048 | 2048 | 2048 |
| batch_size | 4 | 4 | 4 |
| seed | 42 | 42 | 42 |
| from_weight | `./source/full_sft_768_moe.pth` | 同左 | 同左 |
| beta (DPO) | 0.15 | - | - |
| clip_epsilon (PPO) | - | 0.2 | - |
| group_size (GRPO) | - | - | 4 |
| KL penalty coef | - | 0.05 | 0.05 |

### 4.5 实现说明

#### DPO (`./trainer/train_dpo.py`)

基于 minimind 现有 `train_dpo.py` 适配：
- 加载 policy model 和 ref model（均从 `full_sft_768_moe.pth`）
- ref model 冻结 (`requires_grad_(False)`)
- DPO loss: `-log_sigmoid(beta * (log_pi(chosen) - log_pi(rejected) - log_ref(chosen) + log_ref(rejected)))`
- 保存 policy 权重到 `./output/dpo_768_moe.pth`
- DPO 不需要 reward model

**启动命令**：`uv run python train_dpo.py --from_weight full_sft --data_path ../dataset/dpo.jsonl --use_moe 1 --max_seq_len 2048 --epochs 1 --learning_rate 1e-6 --beta 0.15`

如果使用 TRL `DPOTrainer`：
- 需要将 MiniMind 包装为 HF 兼容格式
- 数据需要 `prompt/chosen/rejected` 三个字段

#### PPO (`./trainer/train_ppo.py`)

基于 minimind 现有 `train_ppo.py` 适配。PPO 需要 4 个模型：

```
Actor (policy)    ← 被训练的模型，从 full_sft_768_moe.pth 初始化
Critic (value)    ← 估计状态价值，MiniMind + value_head，随机初始化 value_head
Ref Model         ← 冻结的 SFT 模型，计算 KL penalty
Reward Model      ← 对生成结果打分
```

**Reward Model 方案**：
- 本地 Reward Model：`./internlm2-1_8b-reward`（InternLM2-1.8B-Reward）
- PPO/GRPO 启动时传参：`--reward_model_path ./internlm2-1_8b-reward`
- `LMForRewardModel` 会自动加载该路径下的 tokenizer + model
- 规则奖励（长度/格式/重复惩罚）作为辅助信号叠加使用

**启动命令**：`uv run python train_ppo.py --from_weight full_sft --reward_model_path ../internlm2-1_8b-reward --data_path ../dataset/rlaif.jsonl --use_moe 1 --max_seq_len 2048 --epochs 1 --learning_rate 1e-6`

**显存风险**：4 个模型同时加载。MiniMind ~26M params × 4 ≈ 104M params，bf16 下约 208MB，加上 optimizer states 和 activations 预计 2-4GB。应该可控。

#### GRPO (`./trainer/train_grpo.py`)

基于 minimind 现有 `train_grpo.py` 适配。GRPO 的核心区别于 PPO：

```
无 Critic — 用 group 内相对奖励代替 advantage 估计：
1. 对每个 prompt 生成 group_size=4 个回答
2. 对每个回答用 reward model 打分
3. advantage = (reward_i - mean(group_rewards)) / std(group_rewards)
4. 用 PPO-clip loss 更新 policy
```

需要的模型：
```
Actor (policy)    ← 被训练
Ref Model         ← 冻结，计算 KL
Reward Model      ← 打分（--reward_model_path ./internlm2-1_8b-reward）
```

**启动命令**：`uv run python train_grpo.py --from_weight full_sft --reward_model_path ../internlm2-1_8b-reward --num_generations 4 --data_path ../dataset/rlaif.jsonl --use_moe 1 --max_seq_len 2048 --epochs 1 --learning_rate 1e-6`

**TRL 兼容性注意**：截至 2025 年，TRL 已有 `GRPOTrainer`。若使用 TRL：
- 需确认 TRL 版本 >= 0.12（`GRPOTrainer` 引入版本）
- 若 TRL 不可用，使用 minimind 现有实现（已完整实现 GRPO 逻辑）

## 5. 评估指标与采集

### 5.1 训练过程指标（每种方法自动采集）

每个训练脚本在训练完成后输出 `./metrics/{method}_metrics.json`：

```json
{
  "method": "full_sft",
  "trainable_params": 26000000,
  "trainable_params_pct": 100.0,
  "total_params": 26000000,
  "peak_memory_mb": 3200,
  "total_training_time_sec": 7200,
  "tokens_per_sec": 5000,
  "final_loss": 1.23,
  "loss_curve": [{"step": 100, "loss": 3.5}, ...]
}
```

采集方式：
- 显存峰值：`torch.cuda.reset_peak_memory_stats()` (训练前) + `torch.cuda.max_memory_allocated()` (训练后)
- 训练耗时：`time.time()` 包裹训练循环
- tokens/sec：`total_tokens / total_time`
- 可训练参数量：`sum(p.numel() for p in model.parameters() if p.requires_grad)`

### 5.2 生成质量评估

训练完成后，用统一的 eval 脚本对比：

| 指标 | 说明 | 工具 |
|------|------|------|
| BLEU | n-gram 精确率 | `nltk.translate.bleu_score` 或 `sacrebleu` |
| ROUGE-L | 最长公共子序列 | `rouge_score` |
| Perplexity | 测试集困惑度 | 模型自身 forward |

评估流程：
1. 准备 `./eval/eval_prompts.jsonl`（50-100 条测试 prompt + reference answer）
2. 加载每种方法的输出权重
3. 对每个 prompt 生成回答（greedy decode, max_new_tokens=512）
4. 计算 BLEU/ROUGE-L 与 reference answer 的匹配度
5. 输出对比表格

### 5.3 最终对比维度

| 维度 | 阶段1 (SFT) | 阶段2 (RLHF) |
|------|-------------|--------------|
| loss 收敛 | ✓ | ✓ |
| 显存峰值 | ✓ | ✓ |
| 训练耗时 | ✓ | ✓ |
| 可训练参数量/占比 | ✓ | - |
| BLEU | ✓ | ✓ |
| ROUGE-L | ✓ | ✓ |
| 模型文件大小 | ✓ | - |

## 6. 目录结构

```
project1_rebuild/
├── PLAN.md                          ← 本文件
├── .venv/                           # uv 创建的虚拟环境
├── internlm2-1_8b-reward/          # Reward Model（PPO/GRPO 使用）
├── minimid/
│   ├── source/
│   │   ├── pretrain_768_moe.pth     # 预训练基座（阶段1输入）
│   │   └── full_sft_768_moe.pth    # SFT基座（阶段2输入）
│   ├── dataset/
│   │   ├── sft_t2t_mini.jsonl       # SFT 训练数据
│   │   ├── dpo.jsonl                # DPO 偏好对数据
│   │   └── rlaif.jsonl              # PPO/GRPO 训练数据
│   ├── trainer/
│   │   ├── train_full_sft.py        # Full SFT
│   │   ├── train_lora.py            # LoRA SFT
│   │   ├── train_qlora.py           # QLoRA SFT（新建）
│   │   ├── train_dpo.py             # DPO
│   │   ├── train_ppo.py             # PPO
│   │   └── train_grpo.py            # GRPO
│   ├── model/
│   │   ├── model_minimind.py
│   │   ├── model_lora.py
│   │   └── tokenizer files...
│   └── out/                         # --save_dir 默认输出目录
│       └── (训练输出权重)
├── project1/                        # 备用实验目录
├── checkpoints/                     # 断点续训缓存
├── eval/
│   ├── eval_prompts.jsonl           # 评估 prompt 集
│   └── evaluate.py                  # 统一评估脚本
├── metrics/
│   ├── full_sft_metrics.json
│   ├── lora_sft_metrics.json
│   ├── qlora_sft_metrics.json
│   ├── dpo_metrics.json
│   ├── ppo_metrics.json
│   └── grpo_metrics.json
├── output/                          # 训练输出权重（或直接用 minimid/out/）
│   ├── full_sft_768_moe.pth
│   ├── lora_sft_768_moe.pth
│   ├── qlora_sft_768_moe.pth
│   ├── dpo_768_moe.pth
│   ├── ppo_768_moe.pth
│   └── grpo_768_moe.pth
├── analysis/
│   └── plot_comparison.py
└── report/
    ├── figures/
    └── report.md
```

## 7. 执行顺序与依赖

```
[Phase 0] 环境准备
    │
    ├── 所有脚本从 minimid/trainer/ 目录下运行（相对路径基于此）
    ├── 确认 uv venv 已激活（详见下方"运行方式"）
    ├── 确认 pretrain_768_moe.pth / full_sft_768_moe.pth 可加载（minimid/source/）
    ├── 确认 internlm2-1_8b-reward/ 已下载（项目根目录，用于 PPO/GRPO）
    ├── 所有依赖已通过 uv pip install -r minimid/requirements.txt 安装
    └── 准备 eval_prompts.jsonl
    │
[Phase 1] SFT 阶段（三个实验可并行）
    │
    ├── train_full_sft.py --from_weight pretrain --use_moe 1
    │   --data_path ../dataset/sft_t2t_mini.jsonl
    │   --max_seq_len 2048 --epochs 1 --learning_rate 2e-5
    │   → output/full_sft_768_moe.pth
    │
    ├── train_lora.py     --from_weight pretrain --use_moe 1
    │   --data_path ../dataset/sft_t2t_mini.jsonl
    │   → output/lora_sft_768_moe.pth
    │
    └── train_qlora.py    --from_weight pretrain --use_moe 1
        --data_path ../dataset/sft_t2t_mini.jsonl
        → output/qlora_sft_768_moe.pth
    │
[Phase 1.5] 复制 Full SFT 权重作为阶段2基座
    │
    └── 阶段1输出的 full_sft_768_moe.pth 即作为阶段2的 --from_weight full_sft 基座
        （与 source/full_sft_768_moe.pth 是同一个文件）
    │
[Phase 2] RLHF 阶段（三个实验可并行，但 PPO 显存较大建议串行）
    │
    ├── train_dpo.py  --from_weight full_sft
    │                  --data_path ../dataset/dpo.jsonl  → output/dpo_768_moe.pth
    ├── train_ppo.py  --from_weight full_sft --reward_model_path ../internlm2-1_8b-reward
    │                  --data_path ../dataset/rlaif.jsonl → output/ppo_768_moe.pth
    └── train_grpo.py --from_weight full_sft --reward_model_path ../internlm2-1_8b-reward
                       --data_path ../dataset/rlaif.jsonl --num_generations 4 → output/grpo_768_moe.pth
    │
[Phase 3] 评估
    │
    └── evaluate.py → 加载 6 个权重，统一评估 BLEU/ROUGE/PPL
    │
[Phase 4] 分析与报告
    │
    ├── plot_comparison.py → figures/
    └── generate_report.py → report.md
```

## 8. 关键实现风险与解决方案

| 风险 | 影响 | 解决方案 |
|------|------|----------|
| QLoRA: bitsandbytes 对自定义模型兼容性 | 量化可能失败 | MiniMind 已继承 PreTrainedModel，走 BitsAndBytesConfig 标准流程；若不行则手动替换 Linear 层 |
| rlaif.jsonl 格式不匹配 | DPO 无法训练 | 需预处理：从 conversations 中提取 prompt，或使用 dpo.jsonl 作为 DPO 数据源 |
| PPO reward model 权重不存在 | PPO 无法打分 | 已下载至 `./internlm2-1_8b-reward`，PPO/GRPO 通过 `--reward_model_path` 直接加载 |
| GRPO TRL 版本问题 | GRPOTrainer 不可用 | 使用 minimind 现有 GRPO 实现（已完整实现，不依赖 TRL） |
| max_seq_len=2048 显存压力 | OOM | 启用梯度累积 (accumulation_steps=4)，降低 batch_size |
| MoE 模型 aux_loss | 训练不稳定 | 保留原有 router_aux_loss_coef=5e-4 |

## 9. 预期结论方向

### 阶段1 (SFT) 预期

| 维度 | Full SFT | LoRA SFT | QLoRA SFT |
|------|----------|----------|-----------|
| 可训练参数占比 | 100% | ~2% | ~2% |
| 显存峰值 | 高 | 中 | 最低 |
| 训练速度 | 基线 | 较快 | 最快 |
| 最终 loss | 最低 | 略高 | 略高 |
| BLEU/ROUGE | 最优 | 接近 Full | 略低于 LoRA |

### 阶段2 (RLHF) 预期

| 维度 | DPO | PPO | GRPO |
|------|-----|-----|------|
| 实现复杂度 | 最低 | 最高 | 中等 |
| 显存需求 | 2× model | 4× model | 3× model |
| 训练稳定性 | 高 | 低（需调参） | 中 |
| 对齐效果 | 好（离线） | 最好（在线） | 好（在线，无 Critic） |
| 数据需求 | 偏好对 | 只需 prompt | 只需 prompt |
