from pathlib import Path
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import numpy as np

# =========================
# SECTION 1: DEFINE METRICS (CONSISTENT COMPARISON)
# =========================
models = ["YOLO (baseline)", "Faster R-CNN", "Hybrid (optimized)"]

precision = [0.41, 0.65, 0.5742]
recall = [0.67, 0.60, 0.5925]
mAP = [0.7042, 0.68, 0.6559]

false_positives = [1332, 700, 620]
false_negatives = [469, 520, 575]

inference_time = [12.4, 187.3, 94.6]

OUTPUT_DIR = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()

def save_and_show(fig, filename):
    fig.savefig(OUTPUT_DIR / filename, dpi=150, bbox_inches="tight")
    # plt.show()  # Removed for non-interactive backend

# =========================
# SECTION 3: mAP GRAPH (FIXED LABELING)
# =========================
plt.figure()
bars = plt.bar(models, mAP)
plt.title("mAP@0.5 Comparison (500 Images)")
plt.ylabel("mAP")
plt.grid()

for bar in bars:
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
             f'{bar.get_height():.3f}', ha='center', va='bottom')

plt.xlabel("Models (Different threshold settings applied)")
plt.tight_layout()
save_and_show(plt.gcf(), "map_comparison_fair.png")

# =========================
# SECTION 4: PRECISION vs RECALL
# =========================
x = np.arange(len(models))
width = 0.35

plt.figure()
plt.bar(x - width/2, precision, width, label="Precision")
plt.bar(x + width/2, recall, width, label="Recall")

plt.xticks(x, models)
plt.title("Precision vs Recall (500 Images)")
plt.ylabel("Score")
plt.legend()
plt.grid()
plt.tight_layout()
save_and_show(plt.gcf(), "precision_recall_fair.png")

# =========================
# SECTION 5: FP vs FN
# =========================
plt.figure()
plt.bar(x - width/2, false_positives, width, label="False Positives")
plt.bar(x + width/2, false_negatives, width, label="False Negatives")

plt.xticks(x, models)
plt.title("False Positives vs False Negatives")
plt.ylabel("Count")
plt.legend()
plt.grid()
plt.tight_layout()
save_and_show(plt.gcf(), "fp_fn_fair.png")

# =========================
# SECTION 6: INFERENCE TIME
# =========================
plt.figure()
bars = plt.bar(models, inference_time)

plt.title("Inference Time (ms)")
plt.ylabel("Milliseconds")
plt.grid()

for bar in bars:
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
             f'{bar.get_height():.1f}', ha='center', va='bottom')

plt.tight_layout()
save_and_show(plt.gcf(), "inference_time_fair.png")

# =========================
# SECTION 7: RADAR CHART (FIXED NORMALIZATION)
# =========================
labels = ["Precision", "Recall", "mAP", "Speed"]

# Normalize speed (higher is better → invert time)
max_time = max(inference_time)
speed_scores = [max_time/t for t in inference_time]

# Normalize all values between 0 and 1
def normalize(arr):
    max_val = max(arr)
    return [v/max_val for v in arr]

yolo = normalize([precision[0], recall[0], mAP[0], speed_scores[0]])
frcnn = normalize([precision[1], recall[1], mAP[1], speed_scores[1]])
hybrid = normalize([precision[2], recall[2], mAP[2], speed_scores[2]])

angles = np.linspace(0, 2*np.pi, len(labels), endpoint=False).tolist()
angles += angles[:1]

def plot_radar(values, label):
    values += values[:1]
    plt.plot(angles, values, label=label)
    plt.fill(angles, values, alpha=0.1)

plt.figure(figsize=(6,6))
plot_radar(yolo.copy(), models[0])
plot_radar(frcnn.copy(), models[1])
plot_radar(hybrid.copy(), models[2])

plt.xticks(angles[:-1], labels)
plt.title("Model Comparison Radar (Normalized Metrics)")
plt.legend(loc='upper right')
plt.tight_layout()
save_and_show(plt.gcf(), "radar_fair.png")