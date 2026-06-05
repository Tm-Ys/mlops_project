import os
import sys

__package__ = "trainer"
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import datasets  # noqa: F401  # Windows pyarrow/torch DLL conflict workaround (issue #771)
import argparse
import time
import warnings
import math
import torch
import torch.distributed as dist
from contextlib import nullcontext
from torch import optim, nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler
from model.model_minimind import MiniMindConfig
from dataset.lm_dataset import PretrainDataset
from trainer.trainer_utils import get_lr, Logger, is_main_process, lm_checkpoint, init_distributed_mode, setup_seed, init_model, SkipBatchSampler

warnings.filterwarnings('ignore')

step_times = []


def train_epoch(epoch, loader, iters, start_step=0, wandb=None):
    global step_times
    start_time = time.time()
    epoch_start = start_time
    last_step = start_step
    for step, (input_ids, labels) in enumerate(loader, start=start_step + 1):
        if args.stop_time is not None and time.time() >= args.stop_time and is_main_process():
            Logger(f'Early stop at {time.strftime("%H:%M")}, saving checkpoint before exit...')
            model.eval()
            moe_suffix = '_moe' if lm_config.use_moe else ''
            ckp = f'{args.save_dir}/{args.save_weight}_{lm_config.hidden_size}{moe_suffix}.pth'
            raw_model = model.module if isinstance(model, DistributedDataParallel) else model
            raw_model = getattr(raw_model, '_orig_mod', raw_model)
            state_dict = raw_model.state_dict()
            torch.save({k: v.half().cpu() for k, v in state_dict.items()}, ckp)
            lm_checkpoint(lm_config, weight=args.save_weight, model=model, optimizer=optimizer, scaler=scaler, epoch=epoch, step=step, wandb=wandb, save_dir='./checkpoints')
            model.train()
            del state_dict
            break
        step_start = time.time()
        input_ids = input_ids.to(args.device)
        labels = labels.to(args.device)
        last_step = step
        if args.final_lr is not None and args.resume_lr is not None:
            remaining = iters - start_step
            progress = (step - start_step) / max(remaining, 1)
            cosine = 0.5 * (1 + math.cos(math.pi * progress))
            lr = args.final_lr + (args.resume_lr - args.final_lr) * cosine
        else:
            lr = get_lr(epoch * iters + step, args.epochs * iters, args.learning_rate)
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr

        with autocast_ctx:
            res = model(input_ids, labels=labels)
            loss = res.loss + res.aux_loss
            loss = loss / args.accumulation_steps

        scaler.scale(loss).backward()

        if step % args.accumulation_steps == 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)

            scaler.step(optimizer)
            scaler.update()

            optimizer.zero_grad(set_to_none=True)

        step_t = time.time() - step_start
        step_times.append(step_t)
        tokens_per_step = input_ids.numel()

        if step % args.log_interval == 0 or step == iters or step == 1:
            spend_time = time.time() - start_time
            current_loss = loss.item() * args.accumulation_steps
            current_aux_loss = res.aux_loss.item() if res.aux_loss is not None else 0.0
            current_logits_loss = current_loss - current_aux_loss
            current_lr = optimizer.param_groups[-1]['lr']
            avg_step_time = sum(step_times[-min(len(step_times), 20):]) / min(len(step_times), 20)
            tokens_per_sec = tokens_per_step / max(step_t, 1e-10)
            eta_sec = avg_step_time * (iters - step)
            ppl = math.exp(min(current_logits_loss, 20))
            Logger(f'Epoch:[{epoch + 1}/{args.epochs}]({step}/{iters}) '
                   f'loss:{current_loss:.4f} logits:{current_logits_loss:.4f} aux:{current_aux_loss:.4f} '
                   f'ppl:{ppl:.2f} lr:{current_lr:.2e} tok/s:{tokens_per_sec:.0f} '
                   f'ETA:{eta_sec/60:.1f}min')
            if wandb: wandb.log({"loss": current_loss, "logits_loss": current_logits_loss, "aux_loss": current_aux_loss, "learning_rate": current_lr})

        if (step % args.save_interval == 0 or step == iters) and is_main_process():
            model.eval()
            moe_suffix = '_moe' if lm_config.use_moe else ''
            ckp = f'{args.save_dir}/{args.save_weight}_{lm_config.hidden_size}{moe_suffix}.pth'
            raw_model = model.module if isinstance(model, DistributedDataParallel) else model
            raw_model = getattr(raw_model, '_orig_mod', raw_model)
            state_dict = raw_model.state_dict()
            torch.save({k: v.half().cpu() for k, v in state_dict.items()}, ckp)
            lm_checkpoint(lm_config, weight=args.save_weight, model=model, optimizer=optimizer, scaler=scaler, epoch=epoch, step=step, wandb=wandb, save_dir='./checkpoints')
            model.train()
            del state_dict

        del input_ids, labels, res, loss

    if last_step > start_step and last_step % args.accumulation_steps != 0:
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)

    epoch_time = time.time() - epoch_start
    Logger(f'Epoch [{epoch + 1}/{args.epochs}] completed in {epoch_time/60:.1f}min')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MiniMind Pretraining")
    parser.add_argument("--save_dir", type=str, default="../out", help="模型保存目录")
    parser.add_argument('--save_weight', default='pretrain', type=str, help="保存权重的前缀名")
    parser.add_argument("--epochs", type=int, default=1, help="训练轮数")
    parser.add_argument("--batch_size", type=int, default=32, help="batch size")
    parser.add_argument("--learning_rate", type=float, default=5e-4, help="初始学习率")
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu", help="训练设备")
    parser.add_argument("--dtype", type=str, default="bfloat16", help="混合精度类型")
    parser.add_argument("--num_workers", type=int, default=8, help="数据加载线程数")
    parser.add_argument("--accumulation_steps", type=int, default=8, help="梯度累积步数")
    parser.add_argument("--grad_clip", type=float, default=1.0, help="梯度裁剪阈值")
    parser.add_argument("--log_interval", type=int, default=100, help="日志打印间隔")
    parser.add_argument("--save_interval", type=int, default=1000, help="模型保存间隔")
    parser.add_argument('--hidden_size', default=768, type=int, help="隐藏层维度")
    parser.add_argument('--num_hidden_layers', default=8, type=int, help="隐藏层数量")
    parser.add_argument('--max_seq_len', default=340, type=int, help="训练的最大截断长度（中文1token≈1.5~1.7字符）")
    parser.add_argument('--use_moe', default=0, type=int, choices=[0, 1], help="是否使用MoE架构（0=否，1=是）")
    parser.add_argument("--data_path", type=str, default="../dataset/pretrain_t2t_mini.jsonl", help="预训练数据路径")
    parser.add_argument('--from_weight', default='none', type=str, help="基于哪个权重训练，为none则从头开始")
    parser.add_argument('--from_resume', default=0, type=int, choices=[0, 1], help="是否自动检测&续训（0=否，1=是）")
    parser.add_argument("--use_wandb", action="store_true", help="是否使用wandb")
    parser.add_argument("--wandb_project", type=str, default="MiniMind-Pretrain", help="wandb项目名")
    parser.add_argument("--use_compile", default=0, type=int, choices=[0, 1], help="是否使用torch.compile加速（0=否，1=是）")
    parser.add_argument("--stop_at", default=None, type=str, help="定时停止训练，格式 HH:MM（如 20:30）")
    parser.add_argument("--final_lr", default=None, type=float, help="最终学习率，从当前LR快速余弦衰减到此值")
    parser.add_argument("--orig_epochs", default=2, type=int, help="原始训练总epoch数，用于计算当前LR在原始schedule中的位置")
    args = parser.parse_args()
    args.stop_time = None
    if args.stop_at is not None:
        now = time.localtime()
        stop_h, stop_m = map(int, args.stop_at.split(':'))
        stop_dt = time.mktime((now.tm_year, now.tm_mon, now.tm_mday, stop_h, stop_m, 0, now.tm_wday, now.tm_yday, -1))
        if stop_dt <= time.time():
            stop_dt += 86400
        args.stop_time = stop_dt

    # ========== 1. 初始化环境和随机种子 ==========
    local_rank = init_distributed_mode()
    if dist.is_initialized(): args.device = f"cuda:{local_rank}"
    setup_seed(42 + (dist.get_rank() if dist.is_initialized() else 0))
    
    # ========== 2. 配置目录、模型参数、检查ckp ==========
    os.makedirs(args.save_dir, exist_ok=True)
    lm_config = MiniMindConfig(hidden_size=args.hidden_size, num_hidden_layers=args.num_hidden_layers, use_moe=bool(args.use_moe))
    ckp_data = lm_checkpoint(lm_config, weight=args.save_weight, save_dir='./checkpoints') if args.from_resume==1 else None
    
    # ========== 3. 设置混合精度 ==========
    device_type = "cuda" if "cuda" in args.device else "cpu"
    use_amp = device_type == "cuda" and args.dtype in ("bfloat16", "float16")
    amp_dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float16
    autocast_ctx = torch.cuda.amp.autocast(dtype=amp_dtype) if use_amp else nullcontext()
    Logger(f'Device: {args.device}, AMP: {use_amp}, dtype: {args.dtype}')
    
    # ========== 5. 配wandb ==========
    wandb = None
    if args.use_wandb and is_main_process():
        import swanlab as wandb
        wandb_id = ckp_data.get('wandb_id') if ckp_data else None
        resume = 'must' if wandb_id else None
        wandb_run_name = f"MiniMind-Pretrain-Epoch-{args.epochs}-BatchSize-{args.batch_size}-LearningRate-{args.learning_rate}"
        wandb.init(project=args.wandb_project, name=wandb_run_name, id=wandb_id, resume=resume)
    
    # ========== 5. 定义模型、数据、优化器 ==========
    Logger('Loading model and tokenizer...')
    model, tokenizer = init_model(lm_config, args.from_weight, device=args.device)
    Logger(f'Loading dataset from {args.data_path}...')
    t0 = time.time()
    train_ds = PretrainDataset(args.data_path, tokenizer, max_length=args.max_seq_len)
    Logger(f'Dataset loaded: {len(train_ds)} samples ({time.time()-t0:.1f}s)')
    moe_info = f'MoE({args.use_moe}, experts={lm_config.num_experts}, topk={lm_config.num_experts_per_tok})' if lm_config.use_moe else 'No MoE'
    Logger(f'Config: hidden={lm_config.hidden_size}, layers={lm_config.num_hidden_layers}, heads={lm_config.num_attention_heads}, kv_heads={lm_config.num_key_value_heads}, {moe_info}')
    Logger(f'Training: batch={args.batch_size}, accum={args.accumulation_steps}, lr={args.learning_rate}, seq_len={args.max_seq_len}')
    train_sampler = DistributedSampler(train_ds) if dist.is_initialized() else None
    scaler = torch.cuda.amp.GradScaler(enabled=(use_amp and args.dtype == 'float16'))
    optimizer = optim.AdamW(model.parameters(), lr=args.learning_rate)
    
    # ========== 6. 从ckp恢复状态 ==========
    start_epoch, start_step = 0, 0
    if ckp_data:
        model.load_state_dict(ckp_data['model'])
        optimizer.load_state_dict(ckp_data['optimizer'])
        scaler.load_state_dict(ckp_data['scaler'])
        start_epoch = ckp_data['epoch']
        start_step = ckp_data.get('step', 0)
    
    # ========== 7. 计算最终LR的初始位置 ==========
    args.resume_lr = None
    if args.final_lr is not None:
        dataset_iters = (len(train_ds) + args.batch_size - 1) // args.batch_size
        orig_total_steps = args.orig_epochs * dataset_iters
        resume_step = start_step
        args.resume_lr = args.learning_rate * (0.1 + 0.45 * (1 + math.cos(math.pi * resume_step / max(orig_total_steps, 1))))
        Logger(f'Final LR: resume_lr={args.resume_lr:.6f} → {args.final_lr:.6f} over ~{dataset_iters - resume_step} steps')

    # ========== 8. 编译和分布式包装 ==========
    if args.use_compile == 1:
        model = torch.compile(model)
        Logger('torch.compile enabled')
    if dist.is_initialized():
        model = DistributedDataParallel(model, device_ids=[local_rank])
    
    # ========== 8. 开始训练 ==========
    for epoch in range(start_epoch, args.epochs):
        train_sampler and train_sampler.set_epoch(epoch)
        setup_seed(42 + epoch); indices = torch.randperm(len(train_ds)).tolist()
        skip = start_step if (epoch == start_epoch and start_step > 0) else 0
        batch_sampler = SkipBatchSampler(train_sampler or indices, args.batch_size, skip)
        loader = DataLoader(train_ds, batch_sampler=batch_sampler, num_workers=args.num_workers, pin_memory=(device_type == 'cuda'))
        if skip > 0: 
            Logger(f'Epoch [{epoch + 1}/{args.epochs}]: 跳过前{start_step}个step，从step {start_step + 1}开始')
            train_epoch(epoch, loader, len(loader) + skip, start_step, wandb)
        else:
            train_epoch(epoch, loader, len(loader), 0, wandb)
    
    # ========== 9. 清理分布进程 ==========
    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()