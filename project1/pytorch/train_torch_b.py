import sys, os, json, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), "common"))

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

from utils import get_tokenizer, load_csv, CLASSES, CLASS_TO_IDX, IDX_TO_CLASS, ARTIFACTS_DIR
from evaluate import evaluate, plot_confusion_matrix
from monitor import ResourceMonitor

sys.path.insert(1, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
                                "mini_deepseek_mind", "model"))
from model_b import MiniMindClassifier, load_pretrained_backbone

MAX_SEQ_LEN = 128
BATCH_SIZE = 64
NUM_EPOCHS = 20
LR = 5e-5
CKPT_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
                         "mini_deepseek_mind", "out", "pretrain_768_moe.pth")


class TokenizedDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len=MAX_SEQ_LEN):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        ids = self.tokenizer.encode(self.texts[idx])
        ids = [t for t in ids if t < 6400]
        return ids, self.labels[idx]


def collate_for_backbone(batch):
    input_ids_list, labels = zip(*batch)
    max_len = max(len(ids) for ids in input_ids_list)
    max_len = min(max_len, MAX_SEQ_LEN)
    batch_size = len(batch)
    padded = torch.full((batch_size, max_len), 0, dtype=torch.long)
    mask = torch.zeros((batch_size, max_len), dtype=torch.long)
    for i, ids in enumerate(input_ids_list):
        ids = ids[:max_len]
        seq_len = len(ids)
        pad_len = max_len - seq_len
        padded[i, pad_len:] = torch.tensor(ids, dtype=torch.long)
        mask[i, pad_len:] = 1
    return padded, mask, torch.tensor(labels, dtype=torch.long)


def extract_features(backbone, loader, device):
    backbone.eval()
    all_features = []
    all_labels = []
    with torch.no_grad():
        for input_ids, attention_mask, labels in tqdm(loader, desc="Extracting features"):
            input_ids, attention_mask = input_ids.to(device), attention_mask.to(device)
            hidden_states, _, _ = backbone(input_ids, attention_mask=attention_mask)
            last_idx = attention_mask.sum(dim=1) - 1
            batch_idx = torch.arange(hidden_states.size(0), device=hidden_states.device)
            pooled = hidden_states[batch_idx, last_idx]
            all_features.append(pooled.cpu())
            all_labels.append(labels)
    return torch.cat(all_features, dim=0), torch.cat(all_labels, dim=0)


def train_epoch(classifier, features, labels, optimizer, criterion, device):
    classifier.train()
    features, labels = features.to(device), labels.to(device)
    optimizer.zero_grad()
    outputs = classifier(features)
    loss = criterion(outputs, labels)
    loss.backward()
    optimizer.step()
    _, preds = outputs.max(1)
    acc = preds.eq(labels).sum().item() / labels.size(0)
    return loss.item(), acc


def evaluate_epoch(classifier, features, labels, criterion, device):
    classifier.eval()
    with torch.no_grad():
        features, labels = features.to(device), labels.to(device)
        outputs = classifier(features)
        loss = criterion(outputs, labels)
        _, preds = outputs.max(1)
        acc = preds.eq(labels).sum().item() / labels.size(0)
    return loss.item(), acc


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    tok = get_tokenizer()
    train_df = load_csv("train")
    val_df = load_csv("val")
    test_df = load_csv("test")

    y_train = torch.tensor([CLASS_TO_IDX[c] for c in train_df["label"]], dtype=torch.long)
    y_val = torch.tensor([CLASS_TO_IDX[c] for c in val_df["label"]], dtype=torch.long)
    y_test = torch.tensor([CLASS_TO_IDX[c] for c in test_df["label"]], dtype=torch.long)

    train_ds = TokenizedDataset(train_df["text"].tolist(), y_train, tok)
    val_ds = TokenizedDataset(val_df["text"].tolist(), y_val, tok)
    test_ds = TokenizedDataset(test_df["text"].tolist(), y_test, tok)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_for_backbone, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_for_backbone, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_for_backbone, num_workers=0)

    print("Loading pre-trained MiniMind backbone (frozen)...")
    model = MiniMindClassifier(num_classes=len(CLASSES), freeze_backbone=True)
    load_pretrained_backbone(model, CKPT_PATH)
    model.to(device)

    cache_path = os.path.join(ARTIFACTS_DIR, "schemeb_features.pt")
    t0 = time.perf_counter()

    if os.path.exists(cache_path):
        print("Loading cached features...")
        cached = torch.load(cache_path, map_location="cpu", weights_only=True)
        train_features, train_labels = cached["train_features"], cached["train_labels"]
        val_features, val_labels = cached["val_features"], cached["val_labels"]
        test_features, test_labels = cached["test_features"], cached["test_labels"]
        extract_time = 0
    else:
        print("\nExtracting training features...")
        train_features, train_labels = extract_features(model.backbone, train_loader, device)
        print("Extracting validation features...")
        val_features, val_labels = extract_features(model.backbone, val_loader, device)
        print("Extracting test features...")
        test_features, test_labels = extract_features(model.backbone, test_loader, device)
        extract_time = time.perf_counter() - t0
        print(f"Feature extraction done in {extract_time:.1f}s")
        torch.save({
            "train_features": train_features,
            "train_labels": train_labels,
            "val_features": val_features,
            "val_labels": val_labels,
            "test_features": test_features,
            "test_labels": test_labels,
        }, cache_path)
        print(f"Cached to {cache_path}")
    print(f"Train features: {train_features.shape}, Val: {val_features.shape}, Test: {test_features.shape}")

    # Train classifier head
    classifier = nn.Linear(768, len(CLASSES)).to(device)
    nn.init.xavier_uniform_(classifier.weight)
    nn.init.zeros_(classifier.bias)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(classifier.parameters(), lr=LR)

    mon = ResourceMonitor("pytorch_schemeb")
    mon.start()

    best_val_acc = 0
    patience = 5
    stale = 0
    print(f"\nTraining classifier head ({sum(p.numel() for p in classifier.parameters()):,} params)...")
    for epoch in range(1, NUM_EPOCHS + 1):
        train_loss, train_acc = train_epoch(classifier, train_features, train_labels, optimizer, criterion, device)
        val_loss, val_acc = evaluate_epoch(classifier, val_features, val_labels, criterion, device)
        print(f"Epoch {epoch:2d}/{NUM_EPOCHS} | Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | Val Loss: {val_loss:.4f} Acc: {val_acc:.4f}")
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(classifier.state_dict(), os.path.join(ARTIFACTS_DIR, "pytorch_schemeb_head.pt"))
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                print(f"Early stopping at epoch {epoch}")
                break

    mon.stop()
    info = mon.summary()
    print(f"Training time: {info['train_time_s']}s, Peak CPU: {info['peak_cpu_mb']} MB")

    classifier.load_state_dict(torch.load(os.path.join(ARTIFACTS_DIR, "pytorch_schemeb_head.pt"), map_location=device, weights_only=True))
    classifier.eval()

    with torch.no_grad():
        test_features = test_features.to(device)
        outputs = classifier(test_features)
        _, preds = outputs.max(1)
        all_preds = preds.cpu().tolist()
        all_labels = test_labels.tolist()

    metrics = evaluate(all_labels, all_preds)
    print(f"\nTest accuracy: {metrics['accuracy']:.4f}, F1 (macro): {metrics['f1_macro']:.4f}")
    print(metrics["classification_report"])

    cm_path = os.path.join(ARTIFACTS_DIR, "confusion_matrix_torch_b.png")
    plot_confusion_matrix(np.array(metrics["confusion_matrix"]), CLASSES, "PyTorch (Scheme B) - Confusion Matrix", cm_path)

    # Inference latency
    single_times = []
    with torch.no_grad():
        sample = test_features[:1].to(device)
        for _ in range(50):
            t0 = time.perf_counter()
            classifier(sample)
            single_times.append(time.perf_counter() - t0)
    avg_single = np.mean(single_times[10:]) * 1000
    print(f"Single inference: {avg_single:.4f}ms")

    info["model_size_mb"] = sum(p.numel() for p in classifier.parameters()) * 4 / 1024 / 1024
    info["test_accuracy"] = round(metrics["accuracy"], 4)
    info["f1_macro"] = round(metrics["f1_macro"], 4)
    info["inference_latency_ms"] = round(avg_single, 4)
    info["feature_extraction_time_s"] = round(extract_time, 2)

    with open(os.path.join(ARTIFACTS_DIR, "pytorch_schemeb_metrics.json"), "w") as f:
        json.dump(info, f, indent=2)
    print("Metrics saved:", json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
