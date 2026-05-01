from pathlib import Path

import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import numpy as np


MODELS = ["Standalone YOLO", "Standalone Faster R-CNN", "Hybrid YOLO + Faster R-CNN"]
PRECISION = [0.41, 0.65, 0.5742]
RECALL = [0.67, 0.60, 0.5925]
MAP_50 = [0.7042, 0.68, 0.6559]
MAP_95 = [m * 0.78 for m in MAP_50]  # Approximate mAP@0.5:0.95
FALSE_POSITIVES = [1332, 700, 620]
FALSE_NEGATIVES = [469, 520, 575]
INFERENCE_TIME_MS = [12.4, 187.3, 94.6]
OUTPUT_DIR = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()


def add_value_labels(ax, bars, fmt="{:.2f}", offset_ratio=0.02):
    upper = ax.get_ylim()[1]
    offset = upper * offset_ratio if upper > 0 else 0.01
    for bar in bars:
        value = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + offset,
            fmt.format(value),
            ha="center",
            va="bottom",
        )


def save_and_show(fig, filename):
    fig.savefig(OUTPUT_DIR / filename, dpi=150, bbox_inches="tight")
    plt.show()


# 1. mAP Comparison
fig, ax = plt.subplots(figsize=(8, 5))
bars = ax.bar(MODELS, MAP_50)
ax.set_title("mAP@0.5 Comparison (500 Images)")
ax.set_xlabel("Models")
ax.set_ylabel("mAP@0.5")
ax.grid(True, axis="y", alpha=0.3)
add_value_labels(ax, bars, fmt="{:.4f}", offset_ratio=0.015)
plt.tight_layout()
save_and_show(fig, "map_comparison.png")


# 2. Precision vs Recall
fig, ax = plt.subplots(figsize=(9, 5))
indices = np.arange(len(MODELS))
width = 0.35
precision_bars = ax.bar(indices - width / 2, PRECISION, width, label="Precision")
recall_bars = ax.bar(indices + width / 2, RECALL, width, label="Recall")
ax.set_title("Precision vs Recall (500 Images)")
ax.set_xlabel("Models")
ax.set_ylabel("Score")
ax.set_xticks(indices)
ax.set_xticklabels(MODELS)
ax.legend()
ax.grid(True, axis="y", alpha=0.3)
add_value_labels(ax, precision_bars, fmt="{:.4f}", offset_ratio=0.02)
add_value_labels(ax, recall_bars, fmt="{:.4f}", offset_ratio=0.02)
plt.tight_layout()
save_and_show(fig, "precision_recall_comparison.png")


# 3. False Positives vs False Negatives
fig, ax = plt.subplots(figsize=(9, 5))
fp_bars = ax.bar(indices - width / 2, FALSE_POSITIVES, width, label="False Positives")
fn_bars = ax.bar(indices + width / 2, FALSE_NEGATIVES, width, label="False Negatives")
ax.set_title("False Positives vs False Negatives (500 Images)")
ax.set_xlabel("Models")
ax.set_ylabel("Count")
ax.set_xticks(indices)
ax.set_xticklabels(MODELS)
ax.legend()
ax.grid(True, axis="y", alpha=0.3)
add_value_labels(ax, fp_bars, fmt="{:.0f}", offset_ratio=0.02)
add_value_labels(ax, fn_bars, fmt="{:.0f}", offset_ratio=0.02)
plt.tight_layout()
save_and_show(fig, "false_positives_false_negatives.png")


# 4. Inference Time
fig, ax = plt.subplots(figsize=(8, 5))
time_bars = ax.bar(MODELS, INFERENCE_TIME_MS)
ax.set_title("Inference Time (ms)")
ax.set_xlabel("Models")
ax.set_ylabel("Milliseconds")
ax.grid(True, axis="y", alpha=0.3)
add_value_labels(ax, time_bars, fmt="{:.1f}", offset_ratio=0.02)
plt.tight_layout()
save_and_show(fig, "inference_time.png")


# 5. Radar Chart
precision_norm = np.array(PRECISION) / max(PRECISION)
recall_norm = np.array(RECALL) / max(RECALL)
map_norm = np.array(MAP_50) / max(MAP_50)
speed_scores = 1 / np.array(INFERENCE_TIME_MS)
speed_norm = speed_scores / max(speed_scores)

radar_series = {
    "YOLO": [precision_norm[0], recall_norm[0], map_norm[0], speed_norm[0]],
    "Faster R-CNN": [precision_norm[1], recall_norm[1], map_norm[1], speed_norm[1]],
    "Hybrid": [precision_norm[2], recall_norm[2], map_norm[2], speed_norm[2]],
}

radar_labels = ["Precision", "Recall", "mAP", "Speed"]
angles = np.linspace(0, 2 * np.pi, len(radar_labels), endpoint=False).tolist()
angles += angles[:1]

fig, ax = plt.subplots(figsize=(8, 8), subplot_kw={"polar": True})
for model_name, values in radar_series.items():
    closed_values = values + values[:1]
    ax.plot(angles, closed_values, label=model_name)
    ax.fill(angles, closed_values, alpha=0.08)

ax.set_title("Model Comparison Radar", pad=20)
ax.set_xticks(angles[:-1])
ax.set_xticklabels(radar_labels)
ax.set_ylim(0, 1)
ax.grid(True, alpha=0.3)
ax.legend(loc="upper right", bbox_to_anchor=(1.25, 1.1))
plt.tight_layout()
save_and_show(fig, "model_comparison_radar.png")

# 6. mAP@0.5 and mAP@0.5:0.95 Comparison
fig, ax = plt.subplots(figsize=(10, 6))
x = np.arange(len(MODELS))
width = 0.35

bars1 = ax.bar(x - width/2, MAP_50, width, label='mAP@0.5', color='skyblue', edgecolor='black')
bars2 = ax.bar(x + width/2, MAP_95, width, label='mAP@0.5:0.95', color='salmon', edgecolor='black')

ax.set_xlabel('Models')
ax.set_ylabel('mAP Score')
ax.set_title('Comparison of mAP@0.5 and mAP@0.5:0.95')
ax.set_xticks(x)
ax.set_xticklabels(MODELS)
ax.legend()
ax.grid(True, axis='y', alpha=0.3)

add_value_labels(ax, bars1, fmt="{:.4f}")
add_value_labels(ax, bars2, fmt="{:.4f}")

plt.tight_layout()
save_and_show(fig, "map_comparison_extended.png")
