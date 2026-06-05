import os
import sys
import math
import time
import json
import argparse
import warnings

_MINIMIND_DIR = os.path.normpath(os.path.join(os.path.dirname(__file__), '..', 'minimind'))
if _MINIMIND_DIR not in sys.path:
    sys.path.insert(0, _MINIMIND_DIR)

import torch
import torch.distributed as dist
from contextlib import nullcontext
from torch import optim, nn
from torch.utils.data import DataLoader
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
from dataset.lm_dataset import SFTDataset
from model.model_lora import apply_lora, save_lora

warnings.filterwarnings('ignore')


def get_lr(current_step, total_steps, lr):
    return lr * (0.1 + 0.45 * (1 + math.cos(math.pi * current_step / total_steps)))


def train_epoch(epoch, loader, iters, model, optimizer, scaler, autocast_ctx,
                lm_config, args, step_counters, mlflow):
    device = args.device
    accumulation_steps = args.accumulation_steps
    grad_clip = args.grad_clip
    start_step = step_counters['step']

    for step, (input_ids, labels) in enumerate(loader, start=start_step + 1):
        input_ids = input_ids.to(device)
        labels = labels.to(device)

        lr = get_lr(epoch * iters + step, args.epochs * iters, args.learning_rate)
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr

        with autocast_ctx:
            res = model(input_ids, labels=labels)
            loss = res.loss + res.aux_loss
            loss = loss / accumulation_steps

        scaler.scale(loss).backward()

        if step % accumulation_steps == 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                (p for p in model.parameters() if p.requires_grad), grad_clip
            )
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

        if step % args.log_interval == 0 or step == iters:
            current_loss = loss.item() * accumulation_steps
            current_aux_loss = res.aux_loss.item() if res.aux_loss is not None else 0.0
            current_logits_loss = current_loss - current_aux_loss
            ppl = math.exp(min(current_logits_loss, 20))
            current_lr = optimizer.param_groups[-1]['lr']

            print(f"[{args.experiment_name}] Epoch {epoch + 1}/{args.epochs} "
                  f"Step {step}/{iters} loss={current_loss:.4f} "
                  f"logits={current_logits_loss:.4f} ppl={ppl:.2f} "
                  f"lr={current_lr:.2e}")

            if mlflow:
                mlflow.log_metrics({
                    "train_loss": current_loss,
                    "logits_loss": current_logits_loss,
                    "aux_loss": current_aux_loss,
                    "perplexity": ppl,
                    "learning_rate": current_lr,
                }, step=step_counters['global_step'])

        if (step % args.save_interval == 0 or step == iters):
            model.eval()
            save_ckp(model, lm_config, args, optimizer, scaler, epoch, step)
            model.train()

        step_counters['global_step'] += 1
        del input_ids, labels, res, loss

    step_counters['step'] = 0  # reset for next epoch


def save_ckp(model, lm_config, args, optimizer, scaler, epoch, step):
    moe_suffix = '_moe' if lm_config.use_moe else ''
    suffix = f'_{args.experiment_name}'
    filename = f'{args.save_dir}/{args.save_weight}{suffix}_{lm_config.hidden_size}{moe_suffix}.pth'
    raw = model.module if isinstance(model, nn.parallel.DistributedDataParallel) else model
    raw = getattr(raw, '_orig_mod', raw)
    state = {k: v.half().cpu() for k, v in raw.state_dict().items()}
    tmp = filename + '.tmp'
    torch.save(state, tmp)
    os.replace(tmp, filename)
    print(f"[save] {filename}")


def run_experiment(config, mlflow_uri="./mlruns"):
    args = argparse.Namespace(**config)
    use_lora = getattr(args, 'use_lora', False)
    lora_r = getattr(args, 'lora_r', 8)
    args.experiment_name = getattr(args, 'experiment_name', 'default')

    os.makedirs(args.save_dir, exist_ok=True)

    # Device
    args.device = "cuda:0" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float16
    autocast_ctx = nullcontext() if args.device == "cpu" else torch.cuda.amp.autocast(dtype=dtype)

    # Config
    lm_config = MiniMindConfig(
        hidden_size=args.hidden_size,
        num_hidden_layers=args.num_hidden_layers,
        use_moe=args.use_moe,
    )

    # Tokenizer & Model
    tokenizer_path = args.tokenizer_path
    print(f"[{args.experiment_name}] Loading tokenizer from {tokenizer_path}")
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)

    print(f"[{args.experiment_name}] Building model (use_moe={args.use_moe})")
    model = MiniMindForCausalLM(lm_config)

    # Load pretrain weights
    moe_suffix = '_moe' if lm_config.use_moe else ''
    weight_path = f'{args.pretrain_dir}/{args.from_weight}_{lm_config.hidden_size}{moe_suffix}.pth'
    print(f"[{args.experiment_name}] Loading pretrain weights from {weight_path}")
    weights = torch.load(weight_path, map_location=args.device)
    model.load_state_dict(weights, strict=False)
    model.to(args.device)

    # Show params
    total = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"[{args.experiment_name}] Model params: {total:.2f}M")

    # LoRA setup
    if use_lora:
        print(f"[{args.experiment_name}] Applying LoRA (rank={lora_r})")
        apply_lora(model, rank=lora_r)
        for name, param in model.named_parameters():
            param.requires_grad = 'lora' in name
        trainable = [p for p in model.parameters() if p.requires_grad]
        print(f"[{args.experiment_name}] LoRA trainable params: "
              f"{sum(p.numel() for p in trainable) / 1e3:.2f}K")
    else:
        trainable = model.parameters()
        print(f"[{args.experiment_name}] Full fine-tune: "
              f"{sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6:.2f}M")

    # Dataset
    print(f"[{args.experiment_name}] Loading dataset from {args.data_path}")
    train_ds = SFTDataset(args.data_path, tokenizer, max_length=args.max_seq_len)
    loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=True,
    )

    # Optimizer & scaler
    optimizer = optim.AdamW(trainable, lr=args.learning_rate)
    scaler = torch.cuda.amp.GradScaler(enabled=(args.dtype == 'float16'))

    # Start MLflow run
    import mlflow
    mlflow.set_tracking_uri(mlflow_uri)
    mlflow.set_experiment("MiniMind-SFT")
    tags = {"experiment_name": args.experiment_name}

    with mlflow.start_run(run_name=args.experiment_name, tags=tags) as mlflow_run:
        # Log params
        mlflow.log_params({
            "experiment_name": args.experiment_name,
            "learning_rate": args.learning_rate,
            "batch_size": args.batch_size,
            "epochs": args.epochs,
            "use_moe": args.use_moe,
            "use_lora": use_lora,
            "lora_r": lora_r if use_lora else 0,
            "hidden_size": args.hidden_size,
            "num_hidden_layers": args.num_hidden_layers,
            "max_seq_len": args.max_seq_len,
            "model_params_M": round(total, 2),
            "pretrain_weight": os.path.basename(weight_path),
        })
        mlflow.log_artifact(__file__, artifact_path="code")

        # Training loop
        step_counters = {'step': 0, 'global_step': 0}
        for epoch in range(args.epochs):
            train_epoch(
                epoch, loader, len(loader), model, optimizer, scaler,
                autocast_ctx, lm_config, args, step_counters, mlflow
            )

        # Save final model
        model.eval()
        save_ckp(model, lm_config, args, optimizer, scaler,
                 args.epochs - 1, step_counters['global_step'])

        # Log model artifacts to MLflow
        moe_suffix = '_moe' if lm_config.use_moe else ''
        suffix = f'_{args.experiment_name}'
        ckp_path = f'{args.save_dir}/{args.save_weight}{suffix}_{lm_config.hidden_size}{moe_suffix}.pth'
        mlflow.log_artifact(ckp_path, artifact_path="model_weights")

        # Log config as artifact
        config_json = vars(args)
        config_path = f'{args.save_dir}/{args.experiment_name}_config.json'
        with open(config_path, 'w') as f:
            json.dump(config_json, f, indent=2, default=str)
        mlflow.log_artifact(config_path, artifact_path="config")

        # Log training config as MLflow model
        mlflow.pytorch.log_model(
            model,
            artifact_path="pytorch_model",
            pip_requirements=[
                "torch>=2.0",
                "transformers>=4.57",
                "einops",
            ]
        )

        run_id = mlflow_run.info.run_id
        print(f"[{args.experiment_name}] MLflow run_id: {run_id}")
        print(f"[{args.experiment_name}] Done.")
        return run_id


def main():
    parser = argparse.ArgumentParser(description="MiniMind SFT with MLflow")
    parser.add_argument("--experiment_name", type=str, required=True)
    parser.add_argument("--learning_rate", type=float, default=1e-5)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--use_lora", action="store_true")
    parser.add_argument("--lora_r", type=int, default=8)
    parser.add_argument("--hidden_size", type=int, default=768)
    parser.add_argument("--num_hidden_layers", type=int, default=8)
    parser.add_argument("--use_moe", type=int, default=1, choices=[0, 1])
    parser.add_argument("--max_seq_len", type=int, default=768)
    parser.add_argument("--data_path", type=str, default="../minimind/dataset/sft_t2t_mini.jsonl")
    parser.add_argument("--tokenizer_path", type=str, default="../minimind/model")
    parser.add_argument("--pretrain_dir", type=str, default="../minimind/out")
    parser.add_argument("--from_weight", type=str, default="pretrain")
    parser.add_argument("--save_dir", type=str, default="./output")
    parser.add_argument("--save_weight", type=str, default="full_sft")
    parser.add_argument("--dtype", type=str, default="bfloat16")
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--accumulation_steps", type=int, default=1)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--log_interval", type=int, default=100)
    parser.add_argument("--save_interval", type=int, default=1000)
    parser.add_argument("--mlflow_uri", type=str, default="./mlruns")

    args = parser.parse_args()

    config = {
        "experiment_name": args.experiment_name,
        "learning_rate": args.learning_rate,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "use_lora": args.use_lora,
        "lora_r": args.lora_r,
        "hidden_size": args.hidden_size,
        "num_hidden_layers": args.num_hidden_layers,
        "use_moe": bool(args.use_moe),
        "max_seq_len": args.max_seq_len,
        "data_path": args.data_path,
        "tokenizer_path": args.tokenizer_path,
        "pretrain_dir": args.pretrain_dir,
        "from_weight": args.from_weight,
        "save_dir": args.save_dir,
        "save_weight": args.save_weight,
        "dtype": args.dtype,
        "num_workers": args.num_workers,
        "accumulation_steps": args.accumulation_steps,
        "grad_clip": args.grad_clip,
        "log_interval": args.log_interval,
        "save_interval": args.save_interval,
    }

    run_experiment(config, mlflow_uri=args.mlflow_uri)


if __name__ == "__main__":
    main()
