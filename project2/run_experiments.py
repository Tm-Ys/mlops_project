import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

EXPERIMENTS = [
    {
        "experiment_name": "1-baseline",
        "learning_rate": 1e-5,
        "batch_size": 16,
        "epochs": 2,
        "use_lora": False,
        "lora_r": 0,
    },
    {
        "experiment_name": "2-high-lr",
        "learning_rate": 5e-5,
        "batch_size": 16,
        "epochs": 2,
        "use_lora": False,
        "lora_r": 0,
    },
    {
        "experiment_name": "3-large-batch",
        "learning_rate": 1e-5,
        "batch_size": 32,
        "epochs": 2,
        "use_lora": False,
        "lora_r": 0,
    },
    {
        "experiment_name": "4-more-epochs",
        "learning_rate": 1e-5,
        "batch_size": 16,
        "epochs": 4,
        "use_lora": False,
        "lora_r": 0,
    },
    {
        "experiment_name": "5-lora-r8",
        "learning_rate": 1e-4,
        "batch_size": 16,
        "epochs": 2,
        "use_lora": True,
        "lora_r": 8,
    },
    {
        "experiment_name": "6-best",
        "learning_rate": 5e-5,
        "batch_size": 32,
        "epochs": 4,
        "use_lora": True,
        "lora_r": 16,
    },
]

BASE_CONFIG = {
    "hidden_size": 768,
    "num_hidden_layers": 8,
    "use_moe": True,
    "max_seq_len": 768,
    "data_path": "../minimind/dataset/sft_t2t_mini.jsonl",
    "tokenizer_path": "../minimind/model",
    "pretrain_dir": "../minimind/out",
    "from_weight": "pretrain",
    "save_dir": "./output",
    "save_weight": "full_sft",
    "dtype": "bfloat16",
    "num_workers": 4,
    "accumulation_steps": 1,
    "grad_clip": 1.0,
    "log_interval": 100,
    "save_interval": 1000,
}


def main():
    from train_sft_mlflow import run_experiment

    run_ids = {}
    for exp in EXPERIMENTS:
        config = {**BASE_CONFIG, **exp}
        print(f"\n{'='*60}")
        print(f"Starting experiment: {exp['experiment_name']}")
        print(f"{'='*60}")

        run_id = run_experiment(config, mlflow_uri="./mlruns")
        run_ids[exp['experiment_name']] = run_id

    print(f"\n{'='*60}")
    print("All experiments completed. Run IDs:")
    for name, rid in run_ids.items():
        print(f"  {name}: {rid}")
    print(f"\nView results: mlflow ui --port 5000")


if __name__ == "__main__":
    main()
