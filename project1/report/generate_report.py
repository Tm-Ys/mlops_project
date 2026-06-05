import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), "common"))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns

from utils import ARTIFACTS_DIR, REPORT_DIR

sns.set_theme(style="whitegrid", font_scale=1.2, font="DejaVu Sans")
plt.rcParams["figure.dpi"] = 150

METRICS_FILES = {
    "sklearn": os.path.join(ARTIFACTS_DIR, "sklearn_metrics.json"),
    "spark": os.path.join(ARTIFACTS_DIR, "spark_metrics.json"),
    "pytorch": os.path.join(ARTIFACTS_DIR, "pytorch_metrics.json"),
}

INFERENCE = {
    "sklearn": {"batch_8998_samples_s": 0.0010, "single_ms": 0.0763},
    "spark": {"batch_8998_samples_s": None, "single_ms": None},
    "pytorch": {"batch_8998_samples_s": 0.5855, "single_ms": 0.1577},
}

PER_CLASS_F1 = {
    "sklearn": {"identity": 0.97, "tech_discussion": 0.95, "recommendation": 0.97, "casual_chat": 0.97, "domain_knowledge": 0.96, "capability": 0.96},
    "spark": {"identity": 0.97, "tech_discussion": 0.92, "recommendation": 0.96, "casual_chat": 0.96, "domain_knowledge": 0.94, "capability": 0.94},
    "pytorch": {"identity": 0.98, "tech_discussion": 0.95, "recommendation": 0.97, "casual_chat": 0.97, "domain_knowledge": 0.96, "capability": 0.96},
}

metrics = {}
for name, path in METRICS_FILES.items():
    with open(path) as f:
        metrics[name] = json.load(f)

FRAMEWORKS = ["scikit-learn", "Spark MLlib", "PyTorch (GPU)"]
COLORS = ["#3498db", "#e67e22", "#2ecc71"]
FRAMEWORK_KEYS = ["sklearn", "spark", "pytorch"]
CLASSES = ["identity", "tech_discussion", "recommendation", "casual_chat", "domain_knowledge", "capability"]
CLASS_LABELS = ["Identity", "Tech\nDiscussion", "Recommend-\nnation", "Casual\nChat", "Domain\nKnowledge", "Capability"]

os.makedirs(os.path.join(REPORT_DIR, "figures"), exist_ok=True)
fig_path = lambda n: os.path.join(REPORT_DIR, "figures", n)

# ========== Figure 1: Training Time ==========
fig, ax = plt.subplots(figsize=(9, 5.5))
values = [metrics[k]["train_time_s"] for k in FRAMEWORK_KEYS]
bars = ax.bar(FRAMEWORKS, values, color=COLORS, width=0.5, edgecolor="white", linewidth=1.2)
for bar, v in zip(bars, values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(values)*0.02,
            f"{v:.1f}s", ha="center", fontsize=13, fontweight="bold")
ax.set_ylabel("Training Time (seconds)", fontsize=13)
ax.set_title("Training Time Comparison\n(Lower is Better)", fontsize=14, fontweight="bold")
ax.set_ylim(0, max(values) * 1.15)
sns.despine()
fig.tight_layout()
fig.savefig(fig_path("training_time.png"), dpi=150)
plt.close(fig)

# ========== Figure 2: Peak CPU Memory ==========
fig, ax = plt.subplots(figsize=(9, 5.5))
values = [metrics[k]["peak_cpu_mb"] for k in FRAMEWORK_KEYS]
bars = ax.bar(FRAMEWORKS, values, color=COLORS, width=0.5, edgecolor="white", linewidth=1.2)
for bar, v in zip(bars, values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(values)*0.015,
            f"{v:.0f} MB", ha="center", fontsize=13, fontweight="bold")
ax.set_ylabel("Peak Memory (MB)", fontsize=13)
ax.set_title("Peak CPU Memory Consumption\n(Lower is Better)", fontsize=14, fontweight="bold")
ax.set_ylim(0, max(values) * 1.15)
sns.despine()
fig.tight_layout()
fig.savefig(fig_path("peak_memory.png"), dpi=150)
plt.close(fig)

# ========== Figure 3: Model Size ==========
fig, ax = plt.subplots(figsize=(9, 5.5))
values = [metrics[k]["model_size_mb"] for k in FRAMEWORK_KEYS]
bars = ax.bar(FRAMEWORKS, values, color=COLORS, width=0.5, edgecolor="white", linewidth=1.2)
for bar, v in zip(bars, values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(values)*0.02,
            f"{v:.2f} MB", ha="center", fontsize=13, fontweight="bold")
ax.set_ylabel("Model Size (MB)", fontsize=13)
ax.set_title("Model Storage Size\n(Lower is Better)", fontsize=14, fontweight="bold")
ax.set_ylim(0, max(values) * 1.18)
sns.despine()
fig.tight_layout()
fig.savefig(fig_path("model_size.png"), dpi=150)
plt.close(fig)

# ========== Figure 4: Accuracy & F1 ==========
fig, ax = plt.subplots(figsize=(9, 5.5))
x = np.arange(len(FRAMEWORKS))
w = 0.30
acc = [metrics[k]["test_accuracy"] * 100 for k in FRAMEWORK_KEYS]
f1 = [metrics[k]["f1_macro"] * 100 for k in FRAMEWORK_KEYS]
bars1 = ax.bar(x - w/2, acc, w, label="Accuracy (%)", color="#3498db", edgecolor="white", linewidth=1)
bars2 = ax.bar(x + w/2, f1, w, label="F1 Macro (%)", color="#e74c3c", edgecolor="white", linewidth=1)
for bar, v in zip(bars1, acc):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.4, f"{v:.2f}%",
            ha="center", fontsize=10, fontweight="bold")
for bar, v in zip(bars2, f1):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.4, f"{v:.2f}%",
            ha="center", fontsize=10, fontweight="bold")
ax.set_xticks(x)
ax.set_xticklabels(FRAMEWORKS, fontsize=12)
ax.set_ylabel("Score (%)", fontsize=13)
ax.set_title("Test Accuracy & F1 Macro\n(Higher is Better)", fontsize=14, fontweight="bold")
ax.set_ylim(90, 100)
ax.legend(fontsize=12, loc="lower right")
ax.axhline(y=95, color="gray", linestyle="--", alpha=0.3)
sns.despine()
fig.tight_layout()
fig.savefig(fig_path("accuracy_f1.png"), dpi=150)
plt.close(fig)

# ========== Figure 5: Inference Latency ==========
fig, ax = plt.subplots(figsize=(9, 5.5))
batch_valid = [(FRAMEWORKS[i], i, INFERENCE[k]["batch_8998_samples_s"]) for i, k in enumerate(FRAMEWORK_KEYS) if INFERENCE[k]["batch_8998_samples_s"] is not None]
single_valid = [(FRAMEWORKS[i], i, INFERENCE[k]["single_ms"]) for i, k in enumerate(FRAMEWORK_KEYS) if INFERENCE[k]["single_ms"] is not None]

if batch_valid:
    x_batch = [v[1] for v in batch_valid]
    v_batch = [v[2] for v in batch_valid]
    bars1 = ax.bar(x_batch, v_batch, 0.30, label="Batch (s)", color="#3498db", edgecolor="white", linewidth=1)
    for bar, v in zip(bars1, v_batch):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(v_batch)*0.02,
                f"{v:.4f}s", ha="center", fontsize=10, fontweight="bold")

if single_valid:
    x_single = [v[1] for v in single_valid]
    v_single = [v[2] for v in single_valid]
    offset = 0.16 if batch_valid else 0
    bars2 = ax.bar([x + offset for x in x_single], v_single, 0.30, label="Single (ms)", color="#e67e22", edgecolor="white", linewidth=1)
    for bar, v in zip(bars2, v_single):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(v_single)*0.02,
                f"{v:.4f}ms", ha="center", fontsize=10, fontweight="bold")

ax.set_xticks(range(len(FRAMEWORKS)))
ax.set_xticklabels(FRAMEWORKS, fontsize=12)
ax.set_ylabel("Latency", fontsize=13)
ax.set_title("Inference Latency Comparison", fontsize=14, fontweight="bold")
ax.legend(fontsize=12)
sns.despine()
fig.tight_layout()
fig.savefig(fig_path("inference_latency.png"), dpi=150)
plt.close(fig)

# ========== Figure 6: Per-Class F1 Heatmap ==========
fig, ax = plt.subplots(figsize=(9, 5))
f1_matrix = np.array([[PER_CLASS_F1[k][cls] for cls in CLASSES] for k in FRAMEWORK_KEYS])
sns.heatmap(f1_matrix, annot=True, fmt=".2f", cmap="YlGnBu",
            xticklabels=["Identity", "Tech\nDiscussion", "Recommend\n-nation", "Casual\nChat", "Domain\nKnowledge", "Capability"],
            yticklabels=FRAMEWORKS, ax=ax, vmin=0.85, vmax=1.0, linewidths=1, cbar_kws={"label": "F1 Score"})
ax.set_title("Per-Class F1 Score Heatmap", fontsize=14, fontweight="bold")
fig.tight_layout()
fig.savefig(fig_path("per_class_f1.png"), dpi=150)
plt.close(fig)

print("All comparison figures generated with GPU data.")
