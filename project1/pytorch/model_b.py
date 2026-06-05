import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
                                "mini_deepseek_mind", "model"))

import torch
import torch.nn as nn
from model_minimind import MiniMindConfig, MiniMindModel, MiniMindForCausalLM


class MiniMindClassifier(nn.Module):
    def __init__(self, num_classes=6, freeze_backbone=True):
        super().__init__()
        self._freeze_backbone = freeze_backbone
        config = MiniMindConfig(use_moe=True)
        self.backbone = MiniMindModel(config)
        self.classifier = nn.Linear(config.hidden_size, num_classes)
        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False
        nn.init.xavier_uniform_(self.classifier.weight)
        nn.init.zeros_(self.classifier.bias)

    def forward(self, input_ids, attention_mask=None):
        hidden_states, _, _ = self.backbone(input_ids, attention_mask=attention_mask)
        if attention_mask is not None:
            last_idx = attention_mask.sum(dim=1) - 1
            batch_idx = torch.arange(hidden_states.size(0), device=hidden_states.device)
            pooled = hidden_states[batch_idx, last_idx]
        else:
            pooled = hidden_states[:, -1, :]
        return self.classifier(pooled)


def load_pretrained_backbone(model, ckpt_path):
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    full = MiniMindForCausalLM(MiniMindConfig(use_moe=True))
    full.load_state_dict(sd, strict=False)
    model.backbone = full.model
    if model._freeze_backbone:
        for p in model.backbone.parameters():
            p.requires_grad = False
    return model
