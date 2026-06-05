from dataclasses import dataclass, field

@dataclass
class ModelConfig:
    hidden_size: int = 768
    num_hidden_layers: int = 8
    num_attention_heads: int = 8
    num_key_value_heads: int = 4
    head_dim: int = 96
    vocab_size: int = 6400
    intermediate_size: int = 2432
    max_position_embeddings: int = 32768
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1e6
    hidden_act: str = "silu"
    tie_word_embeddings: bool = True
    use_moe: bool = True
    num_experts: int = 4
    num_experts_per_tok: int = 2
    moe_intermediate_size: int = 2432
    norm_topk_prob: bool = True
    router_aux_loss_coef: float = 5e-4
    dropout: float = 0.0

@dataclass
class TrainingConfig:
    batch_size: int = 8
    micro_batch_size: int = 4
    grad_accum_steps: int = 2
    max_seq_len: int = 768
    epochs: int = 1
    learning_rate: float = 5e-5
    min_lr_ratio: float = 0.1
    warmup_steps: int = 50
    weight_decay: float = 0.1
    adam_beta1: float = 0.9
    adam_beta2: float = 0.95
    grad_clip: float = 1.0
    log_interval: int = 20
    save_interval: int = 500
    max_train_samples: int = 5000
    max_eval_samples: int = 100

@dataclass
class PathConfig:
    pretrain_weight: str = "../minimind/out/pretrain_768_moe.pth"
    tokenizer_path: str = "../minimind/model"
    data_path: str = "../minimind/dataset/sft_t2t_mini.jsonl"
    output_dir: str = "results"
