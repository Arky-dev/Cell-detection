"""Plotting only: nothing here changes the data."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

from src.detection import Detection

_STAT_FIELDS = [
    ("confidence", "Confidence", ".3f"),
    ("raw_confidence", "Raw conf.", ".3f"),
    ("temporal_confidence", "Temporal conf.", ".3f"),
    ("hull_area", "Hull area", ".0f"),
    ("bbox_area", "BBox area", ".0f"),
    ("contact", "Hull contact", ".3f"),
    ("hull_circ", "Hull circularity", ".3f"),
    ("edge", "Edge strength", ".3f"),
    ("snr", "SNR", ".2f"),
    ("peaks", "Peaks", "d"),
    ("count", "Neighbour count", "d"),
]


def format_det_stats(idx: int, det: Detection) -> str:
    lines = [f"Cell #{idx}"]
    for key, label, fmt in _STAT_FIELDS:
        val = getattr(det, key, None)
        if val is not None:
            lines.append(f"{label}: {val:{fmt}}")
    if det.scores:
        lines.append("scores: " + " ".join(f"{k}={v:.2f}" for k, v in det.scores.items()))
    cx, cy = det.centroid
    x, y, w, h = det.bbox
    lines.append(f"Centroid: ({cx:.1f}, {cy:.1f})")
    lines.append(f"BBox: x={x}, y={y}, w={w}, h={h}")
    return "\n".join(lines)


def visualize_detections(frame: np.ndarray, detections: list[Detection], title: str = "Detections"):
    """Frame + boxes; hover a box to see all of its statistics."""
    fig, ax = plt.subplots(figsize=(10, 10))
    ax.imshow(frame, cmap="gray")
    img_h, img_w = frame.shape[:2]

    patches = []
    for det in detections:
        x, y, w, h = det.bbox
        cx, cy = det.centroid
        rect = Rectangle((x, y), w, h, linewidth=1.2, edgecolor="lime", facecolor="none")
        ax.add_patch(rect)
        patches.append(rect)
        ax.plot(cx, cy, "ro", markersize=3)
        ax.text(x, y - 4, f"{int(det.bbox_area)}px", color="yellow", fontsize=7)
        ax.text(x, y + h + 12, f"{det.confidence:.2f}", color="yellow", fontsize=7)

    annot = ax.annotate(
        "", xy=(0, 0), xytext=(14, 14), textcoords="offset points", fontsize=8.5, family="monospace",
        color="white", zorder=20,
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#141414", edgecolor="cyan", alpha=0.92, lw=1.2),
        arrowprops=dict(arrowstyle="->", color="cyan", lw=1.0),
    )
    annot.set_visible(False)
    hovered = [None]

    def _reset(i):
        patches[i].set_edgecolor("lime")
        patches[i].set_linewidth(1.2)

    def on_hover(event):
        if event.inaxes != ax or event.xdata is None or event.ydata is None:
            if hovered[0] is not None:
                _reset(hovered[0])
                hovered[0] = None
                annot.set_visible(False)
                fig.canvas.draw_idle()
            return
        mx, my = event.xdata, event.ydata
        cands = []
        for i, d in enumerate(detections):
            x, y, w, h = d.bbox
            if x <= mx <= x + w and y <= my <= y + h:
                cands.append(((mx - d.centroid[0]) ** 2 + (my - d.centroid[1]) ** 2, i))
        new = min(cands)[1] if cands else None
        if new == hovered[0]:
            return
        if hovered[0] is not None:
            _reset(hovered[0])
        hovered[0] = new
        if new is None:
            annot.set_visible(False)
        else:
            d = detections[new]
            cx, cy = d.centroid
            patches[new].set_edgecolor("cyan")
            patches[new].set_linewidth(2.2)
            ox = -14 if cx > img_w * 0.65 else 14
            oy = -14 if cy < img_h * 0.25 else 14
            annot.set_position((ox, oy))
            annot.set_ha("right" if ox < 0 else "left")
            annot.set_va("top" if oy < 0 else "bottom")
            annot.xy = (cx, cy)
            annot.set_text(format_det_stats(new, d))
            annot.set_visible(True)
        fig.canvas.draw_idle()

    fig.canvas.mpl_connect("motion_notify_event", on_hover)
    ax.set_title(f"{title} - {len(detections)} cells")
    ax.axis("off")
    plt.tight_layout()
    plt.show()
    return fig, ax


def visualize_refinement_on_frame(frame, raw_dets, refined_dets, high_conf_thresh: float, title="Temporal refinement"):
    """Colour-code what the temporal stage did.

    lime = kept as is, cyan = rescued, red dashed = rejected, orange dotted = bridged (synthetic).
    `raw_dets` must be the exact list given to refine_temporal for this frame (matching uses `src`).
    `high_conf_thresh` should be TemporalConfig.high_conf_thresh.
    """
    by_src = {d.src: d for d in refined_dets if not d.interpolated}
    fig, ax = plt.subplots(figsize=(10, 10))
    ax.imshow(frame, cmap="gray")
    n_kept = n_rescued = n_rejected = 0

    for i, det in enumerate(raw_dets):
        x, y, w, h = det.bbox
        raw_c = det.confidence
        ref = by_src.get(i)
        if ref is None:
            color, ls, label = "red", "--", f"REJECTED | raw:{raw_c:.2f}"
            n_rejected += 1
        else:
            if raw_c >= high_conf_thresh:
                color, tag = "lime", "KEPT"
                n_kept += 1
            else:
                color, tag = "cyan", "RESCUED"
                n_rescued += 1
            ls = "-"
            label = f"{tag} | raw:{raw_c:.2f} -> {ref.confidence:.2f} (tmp:{ref.temporal_confidence:.2f})"
        ax.add_patch(Rectangle((x, y), w, h, linewidth=1.4, edgecolor=color, linestyle=ls, facecolor="none"))
        ax.plot(*det.centroid, "o", color=color, markersize=3)
        ax.text(x, y - 4, label, color=color, fontsize=7,
                bbox=dict(facecolor="black", alpha=0.5, pad=1, edgecolor="none"))

    n_bridged = 0
    for d in refined_dets:
        if d.interpolated:
            x, y, w, h = d.bbox
            ax.add_patch(Rectangle((x, y), w, h, linewidth=1.4, edgecolor="orange", linestyle=":", facecolor="none"))
            ax.text(x, y - 4, f"BRIDGED | {d.confidence:.2f}", color="orange", fontsize=7,
                    bbox=dict(facecolor="black", alpha=0.5, pad=1, edgecolor="none"))
            n_bridged += 1

    ax.set_title(f"{title} - kept {n_kept} | rescued {n_rescued} | rejected {n_rejected} | bridged {n_bridged}")
    ax.axis("off")
    plt.tight_layout()
    plt.show()