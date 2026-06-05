"""
统一评估脚本：加载6种训练权重，评估 BLEU/ROUGE-L/Perplexity。

用法：
  cd project1_rebuild
  uv run python eval/evaluate.py --use_moe 1 --device cuda:0

依赖: pip install sacrebleu rouge-score
"""
import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'minimind')))
import json
import math
import time
import argparse
import warnings
import torch
from transformers import AutoTokenizer
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM

warnings.filterwarnings('ignore')

_MODELS = [
    {'name': 'full_sft', 'weight': 'full_sft', 'load_dir': '../minimind/out', 'desc': 'Full SFT'},
    {'name': 'lora_sft', 'weight': 'lora_sft', 'load_dir': '../minimind/out', 'desc': 'LoRA SFT'},
    {'name': 'qlora_sft', 'weight': 'qlora_sft', 'load_dir': '../minimind/out', 'desc': 'QLoRA SFT'},
    {'name': 'dpo', 'weight': 'dpo', 'load_dir': '../minimind/out', 'desc': 'DPO'},
    {'name': 'ppo', 'weight': 'ppo_actor', 'load_dir': '../minimind/out', 'desc': 'PPO'},
    {'name': 'grpo', 'weight': 'grpo', 'load_dir': '../minimind/out', 'desc': 'GRPO'},
]


def load_model(weight_name, load_dir, hidden_size=768, num_layers=8, use_moe=True, device='cuda'):
    _script_dir = os.path.dirname(os.path.abspath(__file__))
    tokenizer_path = os.path.join(_script_dir, '..', 'minimind', 'model')
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    config = MiniMindConfig(hidden_size=hidden_size, num_hidden_layers=num_layers, use_moe=use_moe)
    model = MiniMindForCausalLM(config)
    moe_suffix = '_moe' if use_moe else ''
    # resolve load_dir relative to script directory if not absolute
    load_dir_abs = load_dir if os.path.isabs(load_dir) else os.path.normpath(os.path.join(_script_dir, load_dir))
    weight_path = os.path.join(load_dir_abs, f'{weight_name}_{hidden_size}{moe_suffix}.pth')
    if os.path.exists(weight_path):
        state_dict = torch.load(weight_path, map_location='cpu')
        model.load_state_dict(state_dict, strict=False)
    else:
        print(f'  [WARNING] Weight not found: {weight_path}, using random init')
    model = model.half().eval().to(device)
    return model, tokenizer


@torch.no_grad()
def generate_answer(model, tokenizer, prompt, max_new_tokens=512, device='cuda'):
    messages = [{"role": "user", "content": prompt}]
    input_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(input_text, return_tensors='pt', truncation=True, max_length=1024).to(device)
    output_ids = model.generate(
        input_ids=inputs['input_ids'],
        attention_mask=inputs['attention_mask'],
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    response = tokenizer.decode(output_ids[0][len(inputs['input_ids'][0]):], skip_special_tokens=True)
    return response


def compute_bleu(reference, candidate):
    try:
        from sacrebleu import corpus_bleu
        return corpus_bleu([candidate], [[reference]]).score
    except ImportError:
        try:
            from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
            ref_tokens = [list(reference)]
            cand_tokens = list(candidate)
            return sentence_bleu(ref_tokens, cand_tokens, smoothing_function=SmoothingFunction().method1) * 100
        except ImportError:
            return -1


def compute_rouge_l(reference, candidate):
    try:
        from rouge_score import rouge_scorer
        scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=False)
        scores = scorer.score(reference, candidate)
        return scores['rougeL'].fmeasure * 100
    except ImportError:
        return -1


@torch.no_grad()
def compute_perplexity(model, tokenizer, prompts, device='cuda'):
    total_loss = 0.0
    total_tokens = 0
    for prompt in prompts:
        messages = [{"role": "user", "content": prompt}]
        input_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        inputs = tokenizer(input_text, return_tensors='pt', truncation=True, max_length=1024).to(device)
        labels = inputs['input_ids'].clone()
        labels[labels == tokenizer.pad_token_id] = -100
        outputs = model(input_ids=inputs['input_ids'], attention_mask=inputs['attention_mask'], labels=labels)
        if outputs.loss is not None:
            total_loss += outputs.loss.item() * (labels != -100).sum().item()
            total_tokens += (labels != -100).sum().item()
    return math.exp(total_loss / total_tokens) if total_tokens > 0 else float('inf')


def main():
    parser = argparse.ArgumentParser(description='Unified evaluation of 6 post-training methods')
    parser.add_argument('--prompts_file', type=str, default=os.path.join(os.path.dirname(__file__), 'eval_prompts.jsonl'))
    parser.add_argument('--hidden_size', type=int, default=768)
    parser.add_argument('--num_layers', type=int, default=8)
    parser.add_argument('--use_moe', type=int, default=1, choices=[0, 1])
    parser.add_argument('--device', type=str, default='cuda:0' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--max_new_tokens', type=int, default=512)
    parser.add_argument('--output', type=str, default=os.path.join(os.path.dirname(__file__), '..', 'metrics', 'eval_results.json'))
    parser.add_argument('--methods', type=str, nargs='*', default=None, help='specific methods to evaluate (full_sft, lora_sft, qlora_sft, dpo, ppo, grpo)')
    args = parser.parse_args()

    # Load prompts
    prompts = []
    references = []
    with open(args.prompts_file, 'r', encoding='utf-8') as f:
        for line in f:
            item = json.loads(line.strip())
            prompts.append(item['prompt'])
            references.append(item['reference'])

    print(f'Loaded {len(prompts)} evaluation prompts')

    models_to_eval = _MODELS
    if args.methods:
        models_to_eval = [m for m in _MODELS if m['name'] in args.methods]

    results = []
    use_moe = bool(args.use_moe)

    for model_info in models_to_eval:
        name = model_info['name']
        desc = model_info['desc']
        print(f'\n{"="*60}')
        print(f'Evaluating: {desc} ({name})')
        print(f'{"="*60}')

        try:
            model, tokenizer = load_model(
                model_info['weight'], model_info['load_dir'],
                hidden_size=args.hidden_size, num_layers=args.num_layers,
                use_moe=use_moe, device=args.device
            )
        except Exception as e:
            print(f'  Failed to load model: {e}')
            results.append({'method': name, 'error': str(e)})
            continue

        # Generate answers
        candidates = []
        gen_start = time.time()
        for i, prompt in enumerate(prompts):
            answer = generate_answer(model, tokenizer, prompt,
                                     max_new_tokens=args.max_new_tokens, device=args.device)
            candidates.append(answer)
            if (i + 1) % 10 == 0:
                print(f'  Generated {i+1}/{len(prompts)}')
        gen_time = time.time() - gen_start
        print(f'  Generation time: {gen_time:.1f}s ({len(prompts)/gen_time:.1f} samples/s)')

        # Compute BLEU
        bleu_scores = []
        for ref, cand in zip(references, candidates):
            bleu = compute_bleu(ref, cand)
            if bleu >= 0:
                bleu_scores.append(bleu)
        avg_bleu = sum(bleu_scores) / len(bleu_scores) if bleu_scores else -1

        # Compute ROUGE-L
        rouge_scores = []
        for ref, cand in zip(references, candidates):
            rouge = compute_rouge_l(ref, cand)
            if rouge >= 0:
                rouge_scores.append(rouge)
        avg_rouge = sum(rouge_scores) / len(rouge_scores) if rouge_scores else -1

        # Compute Perplexity
        try:
            ppl = compute_perplexity(model, tokenizer, prompts, device=args.device)
        except Exception as e:
            print(f'  Perplexity computation failed: {e}')
            ppl = float('inf')

        num_params = sum(p.numel() for p in model.parameters()) / 1e6

        result = {
            'method': name,
            'description': desc,
            'total_params_M': round(num_params, 2),
            'BLEU': round(avg_bleu, 2) if avg_bleu >= 0 else 'N/A',
            'ROUGE-L': round(avg_rouge, 2) if avg_rouge >= 0 else 'N/A',
            'Perplexity': round(ppl, 2) if ppl != float('inf') else 'N/A',
            'generation_time_sec': round(gen_time, 1),
            'samples_per_sec': round(len(prompts) / gen_time, 1) if gen_time > 0 else 0,
        }
        results.append(result)
        print(f'  BLEU: {result["BLEU"]}, ROUGE-L: {result["ROUGE-L"]}, PPL: {result["Perplexity"]}')

        del model
        torch.cuda.empty_cache()

    # Save results
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f'\nResults saved to {args.output}')

    # Print summary table
    print('\n' + '='*80)
    print('EVALUATION SUMMARY')
    print('='*80)
    header = f'{"Method":<15} {"BLEU":>10} {"ROUGE-L":>10} {"PPL":>10} {"Params(M)":>12}'
    print(header)
    print('-'*len(header))
    for r in results:
        if 'error' in r:
            print(f'{r["method"]:<15} {"ERROR: "+r["error"]}')
        else:
            print(f'{r["method"]:<15} {str(r["BLEU"]):>10} {str(r["ROUGE-L"]):>10} {str(r["Perplexity"]):>10} {r["total_params_M"]:>12.2f}')


if __name__ == '__main__':
    main()
