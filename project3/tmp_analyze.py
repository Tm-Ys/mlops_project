import torch
ckpt = torch.load('minimind/out/pretrain_768_moe.pth', map_location='cpu')
n_layers = max(int(k.split('.')[2]) for k in ckpt if k.startswith('model.layers.')) + 1
moe_keys = [k for k in ckpt if 'mlp.gate' in k or 'mlp.experts' in k]
print(f'Layers: {n_layers}')
print(f'Vocab: {ckpt["model.embed_tokens.weight"].shape[0]}')
print(f'Hidden: {ckpt["model.embed_tokens.weight"].shape[1]}')
n_experts = 0
for k in moe_keys:
    parts=k.split('.')
    if 'experts' in parts:
        idx = parts[parts.index('experts')+1]
        n_experts = max(n_experts, int(idx)+1)
print(f'MoE experts: {n_experts}')
print(f'MoE gate shape: {ckpt["model.layers.0.mlp.gate.weight"].shape}')
print(f'Expert FFN gate_proj shape: {ckpt["model.layers.0.mlp.experts.0.gate_proj.weight"].shape}')
print(f'head_dim = hidden // n_heads = {768 // 8}')
print(f'num_kv_heads: {ckpt["model.layers.0.self_attn.k_proj.weight"].shape[0] // (768 // 8)}')
# Show all unique patterns
prefixes = set()
for k in sorted(ckpt.keys()):
    parts = k.split('.')
    if len(parts) >= 4:
        prefixes.add('.'.join(parts[:4]))
    else:
        prefixes.add(k)
for p in sorted(prefixes):
    print(f'  {p}')
