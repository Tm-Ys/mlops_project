import os
import sys
import json
import argparse
import pandas as pd
from pathlib import Path

_MINIMIND_DIR = str(Path(__file__).resolve().parents[1] / 'minimind')
if _MINIMIND_DIR not in sys.path:
    sys.path.insert(0, _MINIMIND_DIR)

from transformers import AutoTokenizer
from datasets import Features, Value, Dataset


def run(args):
    raw_path = args.raw_data
    output_dir = args.output_dir
    tokenizer_path = args.tokenizer_path
    val_ratio = args.val_ratio
    max_length = args.max_length
    min_length = args.min_length
    seed = args.seed

    os.makedirs(output_dir, exist_ok=True)
    out_train = os.path.join(output_dir, 'train.parquet')
    out_val = os.path.join(output_dir, 'val.parquet')

    print(f"[data_prep] Loading raw data from: {raw_path}")

    rows = []
    with open(raw_path, 'r', encoding='utf-8') as f:
        for line in f:
            rows.append(json.loads(line.strip()))
    print(f"[data_prep] Total raw samples: {len(rows)}")

    print(f"[data_prep] Loading tokenizer from: {tokenizer_path}")
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)

    convs_list = []
    valid_mask = []
    for r in rows:
        convs = r.get('conversations', [])
        convs_list.append(convs)
        text = tokenizer.apply_chat_template(
            convs, tokenize=False, add_generation_prompt=False
        )
        length = len(tokenizer(text, add_special_tokens=False).input_ids)
        valid_mask.append(min_length <= length <= max_length)

    valid_convs = [c for c, v in zip(convs_list, valid_mask) if v]
    print(f"[data_prep] After filtering: {len(valid_convs)} samples "
          f"(min={min_length}, max={max_length} tokens)")

    ds = Dataset.from_list(
        [{"conversations": c} for c in valid_convs],
        features=Features({
            "conversations": [{
                "role": Value("string"),
                "content": Value("string"),
                "reasoning_content": Value("string"),
                "tools": Value("string"),
                "tool_calls": Value("string"),
            }]
        })
    )

    df = ds.to_pandas()
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)
    split_idx = int(len(df) * (1 - val_ratio))
    train_df = df.iloc[:split_idx]
    val_df = df.iloc[split_idx:]

    train_df.to_parquet(out_train, index=False)
    val_df.to_parquet(out_val, index=False)
    print(f"[data_prep] Saved train ({len(train_df)})  → {out_train}")
    print(f"[data_prep] Saved val   ({len(val_df)})  → {out_val}")

    # MLflow dataset registration
    import mlflow
    mlflow.set_tracking_uri(args.mlflow_uri)
    mlflow.set_experiment("MiniMind-DataPrep")

    with mlflow.start_run(run_name="data-v1") as run:
        mlflow.log_params({
            "source": os.path.basename(raw_path),
            "total_raw": len(rows),
            "after_filter": len(valid_convs),
            "train_samples": len(train_df),
            "val_samples": len(val_df),
            "val_ratio": val_ratio,
            "min_tokens": min_length,
            "max_tokens": max_length,
        })
        mlflow.log_artifact(out_train, artifact_path="data")
        mlflow.log_artifact(out_val, artifact_path="data")
        mlflow.log_artifact(__file__, artifact_path="code")

        dataset_tr = mlflow.data.from_pandas(
            train_df, source=raw_path, name="sft_t2t_train"
        )
        mlflow.log_input(dataset_tr, context="training")

        dataset_va = mlflow.data.from_pandas(
            val_df, source=raw_path, name="sft_t2t_val"
        )
        mlflow.log_input(dataset_va, context="validation")

        print(f"[data_prep] MLflow run_id: {run.info.run_id}")
        print(f"[data_prep] Done.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MiniMind SFT Data Preparation")
    parser.add_argument("--raw_data", type=str,
                        default="../minimind/dataset/sft_t2t_mini.jsonl")
    parser.add_argument("--output_dir", type=str, default="./data")
    parser.add_argument("--tokenizer_path", type=str,
                        default="../minimind/model")
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--max_length", type=int, default=2048,
                        help="Max tokens per sample")
    parser.add_argument("--min_length", type=int, default=10,
                        help="Min tokens per sample")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mlflow_uri", type=str, default="./mlruns")
    args = parser.parse_args()
    run(args)
