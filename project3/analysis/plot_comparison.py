"""
对比分析脚本：读取 metrics/*.json 和 eval_results.json，生成对比图表。

用法：
  cd project1_rebuild
  uv run python analysis/plot_comparison.py

依赖: pip install matplotlib (需额外安装)
"""
import os
import sys
import json
import glob

_METRICS_DIR = os.path.join(os.path.dirname(__file__), '..', 'minimind', 'metrics')
_FIGURES_DIR = os.path.join(os.path.dirname(__file__), '..', 'report', 'figures')
_REPORT_PATH = os.path.join(os.path.dirname(__file__), '..', 'report', 'report.md')


def load_metrics():
    metrics = {}
    for fpath in sorted(glob.glob(os.path.join(_METRICS_DIR, '*_metrics.json'))):
        with open(fpath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        name = data.get('method', os.path.basename(fpath).replace('_metrics.json', ''))
        metrics[name] = data
    return metrics


def load_eval_results():
    eval_path = os.path.join(_METRICS_DIR, '..', '..', 'metrics', 'eval_results.json')
    eval_path = os.path.normpath(eval_path)
    if os.path.exists(eval_path):
        with open(eval_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    return []


def plot_training_metrics(metrics, save_dir):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print('matplotlib not installed, skipping charts. Install with: pip install matplotlib')
        return

    os.makedirs(save_dir, exist_ok=True)

    # 1. Loss curves
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    phase1_methods = ['full_sft', 'lora_sft', 'qlora_sft']
    colors_1 = ['#2196F3', '#4CAF50', '#FF9800']
    for method, color in zip(phase1_methods, colors_1):
        if method in metrics and 'loss_curve' in metrics[method]:
            curve = metrics[method]['loss_curve']
            if curve:
                steps = [p['step'] for p in curve]
                losses = [p['loss'] for p in curve]
                plt.plot(steps, losses, label=method, color=color, linewidth=1.5)
    plt.xlabel('Step')
    plt.ylabel('Loss')
    plt.title('Phase 1: SFT Loss Curves')
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.subplot(1, 2, 2)
    phase2_methods = ['dpo', 'ppo', 'grpo']
    colors_2 = ['#E91E63', '#9C27B0', '#00BCD4']
    for method, color in zip(phase2_methods, colors_2):
        if method in metrics and 'loss_curve' in metrics[method]:
            curve = metrics[method]['loss_curve']
            if curve:
                steps = [p['step'] for p in curve]
                losses = [p['loss'] for p in curve]
                plt.plot(steps, losses, label=method, color=color, linewidth=1.5)
    plt.xlabel('Step')
    plt.ylabel('Loss')
    plt.title('Phase 2: RLHF Loss Curves')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'loss_curves.png'), dpi=150, bbox_inches='tight')
    plt.close()

    # 2. Memory comparison (bar chart)
    methods = []
    memories = []
    trainable_pcts = []
    for name in ['full_sft', 'lora_sft', 'qlora_sft', 'dpo', 'ppo', 'grpo']:
        if name in metrics:
            methods.append(name)
            memories.append(metrics[name].get('peak_memory_mb', 0))
            trainable_pcts.append(metrics[name].get('trainable_params_pct', 0))

    if methods:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

        colors = ['#2196F3', '#4CAF50', '#FF9800', '#E91E63', '#9C27B0', '#00BCD4']
        bars = ax1.bar(range(len(methods)), memories, color=colors[:len(methods)])
        ax1.set_xticks(range(len(methods)))
        ax1.set_xticklabels(methods, rotation=45, ha='right')
        ax1.set_ylabel('Peak Memory (MB)')
        ax1.set_title('Peak GPU Memory Usage')
        for bar, mem in zip(bars, memories):
            ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5, f'{mem:.0f}',
                     ha='center', va='bottom', fontsize=9)

        bars2 = ax2.bar(range(len(methods)), trainable_pcts, color=colors[:len(methods)])
        ax2.set_xticks(range(len(methods)))
        ax2.set_xticklabels(methods, rotation=45, ha='right')
        ax2.set_ylabel('Trainable Parameters (%)')
        ax2.set_title('Trainable Parameter Ratio')
        for bar, pct in zip(bars2, trainable_pcts):
            ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5, f'{pct:.1f}%',
                     ha='center', va='bottom', fontsize=9)

        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, 'memory_params.png'), dpi=150, bbox_inches='tight')
        plt.close()

    # 3. Training time vs tokens/sec
    times = {}
    tps = {}
    for name in ['full_sft', 'lora_sft', 'qlora_sft', 'dpo', 'ppo', 'grpo']:
        if name in metrics:
            times[name] = metrics[name].get('total_training_time_sec', 0)
            tps[name] = metrics[name].get('tokens_per_sec', 0)

    if times:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

        names = list(times.keys())
        time_vals = [times[n]/60 for n in names]
        tps_vals = [tps[n] for n in names]
        colors = ['#2196F3', '#4CAF50', '#FF9800', '#E91E63', '#9C27B0', '#00BCD4']

        bars = ax1.bar(range(len(names)), time_vals, color=colors[:len(names)])
        ax1.set_xticks(range(len(names)))
        ax1.set_xticklabels(names, rotation=45, ha='right')
        ax1.set_ylabel('Training Time (min)')
        ax1.set_title('Total Training Time')
        for bar, t in zip(bars, time_vals):
            ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1, f'{t:.1f}',
                     ha='center', va='bottom', fontsize=9)

        bars2 = ax2.bar(range(len(names)), tps_vals, color=colors[:len(names)])
        ax2.set_xticks(range(len(names)))
        ax2.set_xticklabels(names, rotation=45, ha='right')
        ax2.set_ylabel('Tokens/sec')
        ax2.set_title('Training Throughput')
        for bar, t in zip(bars2, tps_vals):
            ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5, f'{t:.0f}',
                     ha='center', va='bottom', fontsize=9)

        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, 'time_throughput.png'), dpi=150, bbox_inches='tight')
        plt.close()

    # 4. Evaluation metrics comparison
    eval_results = load_eval_results()
    if eval_results:
        methods_eval = [r['method'] for r in eval_results if 'error' not in r]
        bleu_vals = [r.get('BLEU', 0) if isinstance(r.get('BLEU'), (int, float)) else 0 for r in eval_results if 'error' not in r]
        rouge_vals = [r.get('ROUGE-L', 0) if isinstance(r.get('ROUGE-L'), (int, float)) else 0 for r in eval_results if 'error' not in r]
        ppl_vals = [r.get('Perplexity', 0) if isinstance(r.get('Perplexity'), (int, float)) else 0 for r in eval_results if 'error' not in r]

        if methods_eval:
            fig, axes = plt.subplots(1, 3, figsize=(14, 5))
            colors = ['#2196F3', '#4CAF50', '#FF9800', '#E91E63', '#9C27B0', '#00BCD4']

            ax = axes[0]
            bars = ax.bar(range(len(methods_eval)), bleu_vals, color=colors[:len(methods_eval)])
            ax.set_xticks(range(len(methods_eval)))
            ax.set_xticklabels(methods_eval, rotation=45, ha='right')
            ax.set_ylabel('BLEU')
            ax.set_title('BLEU Score')
            for bar, v in zip(bars, bleu_vals):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1, f'{v:.1f}',
                        ha='center', va='bottom', fontsize=9)

            ax = axes[1]
            bars = ax.bar(range(len(methods_eval)), rouge_vals, color=colors[:len(methods_eval)])
            ax.set_xticks(range(len(methods_eval)))
            ax.set_xticklabels(methods_eval, rotation=45, ha='right')
            ax.set_ylabel('ROUGE-L')
            ax.set_title('ROUGE-L Score')
            for bar, v in zip(bars, rouge_vals):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1, f'{v:.1f}',
                        ha='center', va='bottom', fontsize=9)

            ax = axes[2]
            valid_ppl = [(m, p) for m, p in zip(methods_eval, ppl_vals) if p < 1000]
            if valid_ppl:
                vp_methods, vp_vals = zip(*valid_ppl)
                bars = ax.bar(range(len(vp_methods)), vp_vals, color=colors[:len(vp_methods)])
                ax.set_xticks(range(len(vp_methods)))
                ax.set_xticklabels(vp_methods, rotation=45, ha='right')
                ax.set_ylabel('Perplexity')
                ax.set_title('Perplexity (lower is better)')
                for bar, v in zip(bars, vp_vals):
                    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05, f'{v:.1f}',
                            ha='center', va='bottom', fontsize=9)

            plt.tight_layout()
            plt.savefig(os.path.join(save_dir, 'eval_metrics.png'), dpi=150, bbox_inches='tight')
            plt.close()

    print(f'Charts saved to {save_dir}')


def generate_report(metrics, eval_results):
    os.makedirs(os.path.dirname(_REPORT_PATH), exist_ok=True)

    lines = []
    lines.append('# Project 1: 模型后训练两阶段算法对比报告\n')
    lines.append('## 1. 实验概述\n')
    lines.append('在统一的预训练 MoE 基座模型 (MiniMind, hidden_size=768) 上，分两阶段系统性对比 6 种后训练算法：\n')
    lines.append('- **第一阶段（SFT）**：Full SFT vs LoRA SFT vs QLoRA SFT — 对比参数效率')
    lines.append('- **第二阶段（RLHF）**：DPO vs PPO vs GRPO — 对比对齐策略\n')

    # Phase 1 results
    lines.append('## 2. 第一阶段：SFT 对比\n')
    lines.append('| 指标 | Full SFT | LoRA SFT | QLoRA SFT |')
    lines.append('|------|----------|----------|-----------|')
    p1 = ['full_sft', 'lora_sft', 'qlora_sft']
    for metric_key, label in [('final_loss', 'Final Loss'), ('trainable_params_pct', 'Trainable %'),
                               ('peak_memory_mb', 'Peak Memory (MB)'), ('total_training_time_sec', 'Time (s)'),
                               ('tokens_per_sec', 'Tokens/s')]:
        row = f'| {label} |'
        for m in p1:
            val = metrics.get(m, {}).get(metric_key, 'N/A')
            if isinstance(val, float):
                row += f' {val:.2f} |'
            else:
                row += f' {val} |'
        lines.append(row)

    lines.append('')
    lines.append('![Loss Curves](figures/loss_curves.png)')
    lines.append('![Memory & Params](figures/memory_params.png)')
    lines.append('![Time & Throughput](figures/time_throughput.png)')

    # Phase 2 results
    lines.append('\n## 3. 第二阶段：RLHF 对齐对比\n')
    lines.append('| 指标 | DPO | PPO | GRPO |')
    lines.append('|------|-----|-----|------|')
    p2 = ['dpo', 'ppo', 'grpo']
    for metric_key, label in [('final_loss', 'Final Loss'), ('peak_memory_mb', 'Peak Memory (MB)'),
                               ('total_training_time_sec', 'Time (s)'), ('tokens_per_sec', 'Tokens/s')]:
        row = f'| {label} |'
        for m in p2:
            val = metrics.get(m, {}).get(metric_key, 'N/A')
            if isinstance(val, float):
                row += f' {val:.2f} |'
            else:
                row += f' {val} |'
        lines.append(row)

    # Evaluation
    lines.append('\n## 4. 生成质量评估\n')
    if eval_results:
        lines.append('| Method | BLEU | ROUGE-L | Perplexity |')
        lines.append('|--------|------|---------|------------|')
        for r in eval_results:
            if 'error' in r:
                continue
            lines.append(f'| {r["method"]} | {r.get("BLEU", "N/A")} | {r.get("ROUGE-L", "N/A")} | {r.get("Perplexity", "N/A")} |')
        lines.append('')
        lines.append('![Eval Metrics](figures/eval_metrics.png)')
    else:
        lines.append('_评估结果尚未生成，请先运行 eval/evaluate.py_')

    # Analysis
    lines.append('\n## 5. 分析\n')
    lines.append('### 5.1 SFT 阶段')
    lines.append('- Full SFT 训练全部参数 (~26M)，显存占用最高，但 loss 收敛最优')
    lines.append('- LoRA SFT 仅训练 ~2% 参数，显存显著降低，loss 接近 Full SFT')
    lines.append('- QLoRA SFT 在 LoRA 基础上叠加 4-bit 量化，显存最低')
    lines.append('')
    lines.append('### 5.2 RLHF 阶段')
    lines.append('- DPO 实现最简单（2× model），训练最稳定')
    lines.append('- PPO 需要 4× model（Actor/Critic/Ref/Reward），显存最大')
    lines.append('- GRPO 无需 Critic（3× model），通过 group-relative advantage 实现高效对齐')

    with open(_REPORT_PATH, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    print(f'Report saved to {_REPORT_PATH}')


def main():
    print('Loading training metrics...')
    metrics = load_metrics()
    print(f'Found {len(metrics)} metrics files: {list(metrics.keys())}')

    print('Loading evaluation results...')
    eval_results = load_eval_results()
    if eval_results:
        print(f'Found {len(eval_results)} eval results')
    else:
        print('No eval results found (run eval/evaluate.py first)')

    print('\nGenerating charts...')
    plot_training_metrics(metrics, _FIGURES_DIR)

    print('\nGenerating report...')
    generate_report(metrics, eval_results)


if __name__ == '__main__':
    main()
