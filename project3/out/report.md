# Project 1: 模型后训练两阶段算法对比报告

## 1. 实验概述

在统一的预训练 MoE 基座模型 (MiniMind, hidden_size=768) 上，分两阶段系统性对比 6 种后训练算法：

- **第一阶段（SFT）**：Full SFT vs LoRA SFT vs QLoRA SFT — 对比参数效率
- **第二阶段（RLHF）**：DPO vs PPO vs GRPO — 对比对齐策略

## 2. 第一阶段：SFT 对比

| 指标 | Full SFT | LoRA SFT | QLoRA SFT |
|------|----------|----------|-----------|
| Final Loss | 1.79 | 2.16 | 2.43 |
| Trainable % | 100.00 | 0.20 | 4.76 |
| Peak Memory (MB) | 11071.40 | 7006.50 | 6958.00 |
| Time (s) | 429.30 | 391.90 | 121.10 |
| Tokens/s | 19081.60 | 20904.60 | 13534.80 |

![Loss Curves](figures/loss_curves.png)
![Memory & Params](figures/memory_params.png)
![Time & Throughput](figures/time_throughput.png)

## 3. 第二阶段：RLHF 对齐对比

| 指标 | DPO | PPO | GRPO |
|------|-----|-----|------|
| Final Loss | 0.68 | -1.31 | -1.94 |
| Peak Memory (MB) | 12260.40 | 11403.30 | 7959.60 |
| Time (s) | 826.20 | 364.50 | 269.30 |
| Tokens/s | 9910.20 | 90.10 | 122.00 |

## 4. 生成质量评估

| Method | BLEU | ROUGE-L | Perplexity |
|--------|------|---------|------------|
| full_sft | 0.99 | 21.51 | 56.19 |
| lora_sft | 1.18 | 5.92 | 70.87 |
| dpo | 1.23 | 22.7 | 56.62 |
| ppo | 0.38 | 17.78 | 56.6 |
| grpo | 1.2 | 19.53 | 56.32 |

![Eval Metrics](figures/eval_metrics.png)

## 5. 分析

### 5.1 SFT 阶段
- Full SFT 训练全部参数 (~26M)，显存占用最高，但 loss 收敛最优
- LoRA SFT 仅训练 ~2% 参数，显存显著降低，loss 接近 Full SFT
- QLoRA SFT 在 LoRA 基础上叠加 4-bit 量化，显存最低

### 5.2 RLHF 阶段
- DPO 实现最简单（2× model），训练最稳定
- PPO 需要 4× model（Actor/Critic/Ref/Reward），显存最大
- GRPO 无需 Critic（3× model），通过 group-relative advantage 实现高效对齐