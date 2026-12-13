import numpy as np
from config.config import PipelineConfig
from src.detection import compute_backgrounds, detect_cells
from src.preprocessing.peaks import show_bbox_log, count_log_peaks
from src.io import load_stack
from src.postprocessing.rafinement import raf_proximite
from src.visualization.visualization import visualize_detections

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


tif_path = r"C:\Users\paula\Documents\[1] School\[0] X\[3] 3A\Computer Vision\data\_1_MMStack_A1_1.ome.tif"

cfg = PipelineConfig()
cfg.spatial.keep_threshold = 0.4319865828347951   # your old single-frame threshold
cfg.spatial.keep_threshold = 0.0   # your old single-frame threshold

stack = load_stack(tif_path, channel=0, n_channels=1)
backgrounds = compute_backgrounds(stack)  # replaces np.median(stack, axis=0)

# detections = []
# refdets = []

# for t in range(50):
#     dets = detect_cells(stack[t], backgrounds[t], cfg, return_stages=False)
#     detections += dets
#     dets2 = raf_proximite(dets, cfg.spatial)
#     refdets += dets2

t = 5
dets, stages = detect_cells(stack[t], backgrounds[t], cfg, return_stages=True)
dets = raf_proximite(dets, cfg.spatial)
visualize_detections(stack[t], dets, title=f"Frame {t}")

def visualize_debug_stages(frame, detections, stages):
    _, axes = plt.subplots(2, 2, figsize=(14, 14))

    axes[0, 0].imshow(frame, cmap="gray")
    
    for det in detections:
        x, y, w, h = det["bbox"]
        cx, cy = det["centroid"]
        axes[0, 0].add_patch(Rectangle((x, y), w, h, linewidth=1.2, edgecolor="lime", facecolor="none"))
        axes[0, 0].plot(cx, cy, "ro", markersize=3)
        axes[0, 0].text(x, y - 4, f"{int(det['area'])}px", color="yellow", fontsize=7)

    axes[0, 0].set_title(f"1. Final Detections ({len(detections)} cells)")

    axes[0, 1].imshow(stages["abs_diff"], cmap="gray")
    axes[0, 1].set_title("2. Background Subtraction (|Frame - Median|)")

    axes[1, 0].imshow(stages["grad_norm"], cmap="gray")
    axes[1, 0].set_title("3. Normalized Sobel Gradient")

    axes[1, 1].imshow(stages["mask"], cmap="gray")
    axes[1, 1].set_title("4. Binary Mask (After Morphology & Hole Fill)")

    for ax in axes.flat:
        ax.axis("off")

    plt.tight_layout()
    plt.show()

visualize_debug_stages(stack[t], dets, stages)

# plt.hist([d["bbox_area"] for d in detections if d["bbox_area"] <= 10000], bins=40, alpha=0.5, label='x')
# plt.hist([d["bbox_area"] for d in dets if d["bbox_area"] <= 10000], bins, alpha=0.5, label='y')
# plt.legend(loc='upper right')
# plt.show()

# plt.hist([d["hull_area"] for d in detections if d["hull_area"] <= 10000], bins=40, alpha=0.5, label='x')
# plt.hist(4*[d["hull_area"] for d in refdets if d["hull_area"] <= 10000], bins=40, alpha=0.5, label='x')
# plt.show()

# --- optional: your old peak-debugging block ---
# det = dets[129]
# log_crop = show_bbox_log(stages.grad_norm, det.bbox, sigma=4.0)
# count_log_peaks(log_crop, stack[t], det.contour, det.bbox, polarity="positive", plot=True)