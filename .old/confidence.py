import cv2
import numpy as np
import tqdm
import pickle
import scipy

from scipy.ndimage import binary_fill_holes
from scipy.spatial.distance import cdist
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from src.preprocessing.segmentation import binarize_glissante
from src.io import load_stack
from test import show_bbox_log, count_log_peaks

from src.scoring import _ramp, _gaussian_score



def hull_contact_and_circularity(
    contour: np.ndarray, touch_tol: float = 2.0
) -> tuple[float, float, float]:
    """Return (hull_contact, hull_circularity, hull_area)."""
    pts = contour.reshape(-1, 2).astype(np.float32)
    if len(pts) < 5:
        return 0.0, 0.0, 0.0

    hull = cv2.convexHull(pts)
    hull_pts = hull.reshape(-1, 2)

    hull_area = float(cv2.contourArea(hull))
    hull_perim = cv2.arcLength(hull, closed=True)
    if hull_perim == 0 or hull_area == 0:
        return 0.0, 0.0, 0.0

    hull_circularity = min(float((4.0 * np.pi * hull_area) / (hull_perim ** 2)), 1.0)

    # Densify hull and contour
    closed_hull = np.vstack([hull_pts, hull_pts[0]])
    diffs = np.diff(closed_hull, axis=0)
    cum_len = np.concatenate([[0.0], np.cumsum(np.hypot(diffs[:, 0], diffs[:, 1]))])
    even_s = np.linspace(0, hull_perim, max(int(round(hull_perim)), 20), endpoint=False)
    hull_samples = np.column_stack([
        np.interp(even_s, cum_len, closed_hull[:, 0]),
        np.interp(even_s, cum_len, closed_hull[:, 1]),
    ])

    closed_cnt = np.vstack([pts, pts[0]])
    c_diffs = np.diff(closed_cnt, axis=0)
    c_cum = np.concatenate([[0.0], np.cumsum(np.hypot(c_diffs[:, 0], c_diffs[:, 1]))])
    cnt_perim = c_cum[-1]
    c_even_s = np.linspace(0, cnt_perim, max(int(round(cnt_perim)), 20), endpoint=False)
    cnt_samples = np.column_stack([
        np.interp(c_even_s, c_cum, closed_cnt[:, 0]),
        np.interp(c_even_s, c_cum, closed_cnt[:, 1]),
    ])

    touching_count = 0
    tol_sq = touch_tol ** 2
    for i in range(0, len(hull_samples), 512):
        chunk = hull_samples[i : i + 512]
        d2 = np.sum((chunk[:, None, :] - cnt_samples[None, :, :]) ** 2, axis=-1)
        touching_count += int(np.sum(np.min(d2, axis=1) <= tol_sq))

    return float(touching_count / len(hull_samples)), hull_circularity, hull_area


def detect_cells_scored(
    frame: np.ndarray,
    background: np.ndarray,
    hull_area_prior: tuple[float, float] = (3093.0, 1204.0), 
    bbox_area_prior: tuple[float, float, float] = (3841.0, 1069.0, 621.0),
    low_conf_thresh: float = 0.25,
    etapes: bool = False,
):
    
    signed = frame.astype(np.float32) - background
    abs_diff = np.abs(signed)
    diff = abs_diff

    # log_sigmas = np.geomspace(4.0, 45.0, num=6)
    # log_stack = np.stack([
    #     cv2.Laplacian(cv2.GaussianBlur(signed_diff, (0, 0), sigmaX=s), cv2.CV_32F, ksize=3) * (s ** 2)
    #     for s in log_sigmas
    # ], axis=0)

    # sobelx = cv2.Sobel(diff, cv2.CV_64F, 1, 0, ksize=3)
    # sobely = cv2.Sobel(diff, cv2.CV_64F, 0, 1, ksize=3)
    # mag = cv2.magnitude(sobelx, sobely)
    sm = cv2.GaussianBlur(abs_diff, (0, 0), 1.0)          # try 0.7 to 1.5; your σ=2 was probably too strong
    mag = cv2.magnitude(cv2.Scharr(sm, cv2.CV_32F, 1, 0), cv2.Scharr(sm, cv2.CV_32F, 0, 1))
    grad_norm = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    binary = binarize_glissante(grad_norm)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    filled = binary_fill_holes(closed > 0).astype(np.uint8) * 255
    mask = cv2.morphologyEx(filled, cv2.MORPH_OPEN, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    detections = []

    mean_hull, std_hull = hull_area_prior
    mean_bbox, std_bbox_lo, std_bbox_hi = bbox_area_prior

    for cnt in contours:
        
        if cv2.contourArea(cnt) < 150:
            continue

        contact, hull_circ, hull_area = hull_contact_and_circularity(cnt, touch_tol=2.0)
        if hull_area <= 0:
            continue

        bbox = cv2.boundingRect(cnt)
        bbox_area = float(bbox[2] * bbox[3])

        s_hull_area = _gaussian_score(hull_area, mean_hull, std_hull)
        s_bbox_area = _gaussian_score(bbox_area, mean_bbox, std_bbox_lo, std_bbox_hi)
        s_contact = _ramp(contact, low=0.5140275728830904, high=0.7931280860290733)
        s_circ = _ramp(hull_circ, low=0.5603371661520448, high=0.9029088891712335)

        pts = cnt.reshape(-1, 2)
        edge_strength = float(np.mean(grad_norm[pts[:, 1], pts[:, 0]])) / 255.0
        s_edge = _ramp(edge_strength, low=0.15, high=0.55)

        log_crop = show_bbox_log(grad_norm, bbox, sigma=4.0)
        n_peaks, peaks = count_log_peaks(log_crop, frame, cnt, bbox, polarity="positive", plot=False)
        peak_score = _ramp(np.exp(-0.5404798600376985*(n_peaks-1)), low=0.0, high=1.0) if s_circ < 0.8261089588500332 else 1

        confidence = (
            (s_edge ** 0.0)
            * (s_hull_area ** 0.50315885094502)
            * (s_bbox_area ** 0.09005503778215973)
            * (s_contact ** 0.6662171653053798)
            * (s_circ ** 0.8656870353545201)
            * (peak_score ** 0.1414312880258628)
        )

        if confidence < low_conf_thresh:
            continue

        M = cv2.moments(cnt)
        if M["m00"] == 0:
            continue

        detections.append({
            "centroid": (M["m10"] / M["m00"], M["m01"] / M["m00"]),
            "bbox": bbox,
            "contour" : cnt,
            "area": hull_area,
            "hull_area": hull_area,
            "bbox_area": bbox_area,
            "contact": contact,
            "hull_circ": hull_circ,
            "confidence": float(confidence),
            "peaks" : n_peaks,
        })

    if etapes:
        return detections, {"diff": diff, "grad_norm": grad_norm, "mask": mask}
    return detections


def refine_by_closeness(dets, threshold = 0.0):

    detections = []

    coords = [det["centroid"] for det in dets]
    tree = scipy.spatial.cKDTree(coords) 

    for det in dets :
        count = 0
        distances, indices = tree.query(det["centroid"], k=10)
        for idx, index in enumerate(indices[1:]):
            if dets[index]["bbox_area"] >= 300 and dets[index]["bbox_area"] <= 50000:
                if distances[idx+1] < min(dets[index]["bbox"][2], dets[index]["bbox"][3]) + min(det["bbox"][2], det["bbox"][3]):
                    count +=1
        det['confidence'] *= min(1, np.exp(-0.2888882565112791*(count-1)))
        det["count"] = count
        if det['confidence'] >= threshold:
            detections.append(det)

    return detections



def refine_by_closeness(dets, threshold=0.0, k_decay=0.2888882565112791):
    
    if len(dets) == 0:
        return []
    
    coords = np.array([d["centroid"] for d in dets])
    tree = cKDTree(coords)
    out = []

    for i, det in enumerate(dets):
        r = 2.0 * max(det["bbox"][2], det["bbox"][3])
        count = 0
        for j in tree.query_ball_point(coords[i], r):
            if j == i:
                continue
            nb = dets[j]
            if 300 <= nb["bbox_area"] <= 50000:
                d = np.hypot(*(coords[i] - coords[j]))
                if d < min(nb["bbox"][2:]) + min(det["bbox"][2:]):
                    count += 1
        
        new = dict(det)
        new["confidence"] = det["confidence"] * min(1.0, np.exp(-k_decay * (count - 1)))
        new["count"] = count
        if new["confidence"] >= threshold:
            out.append(new)
    
    return out



def refine_detections_temporally(
    detections_per_frame: list[list[dict]],
    window: int = 2,
    high_conf_thresh: float = 0.48,   # acceptance threshold after temporal rescue
    min_rescue_raw: float = 0.12,     # minimum raw score at frame t to be eligible for rescue
    max_step_dist: float = 45.0,      # generous step radius per frame for migrating cells
    spatial_sigma: float = 35.0,      # gentle spatial decay so moving cells aren't penalized
    area_rel_sigma: float = 0.60,     # gentle area decay so deforming shapes aren't penalized
    time_decay: float = 0.94,         # per-frame decay (0.94 at dt=1, 0.88 at dt=2)
    fill_gaps: bool = True,           # synthesize 1-frame bridge detections when t-1 & t+1 match
) -> list[list[dict]]:
    """
    High-recall, trajectory-independent temporal refinement over [t - window, t + window].
    - Keeps all detections already >= high_conf_thresh on frame t.
    - Rescues weak/deforming detections on frame t using clear neighbors in [t-2, t+2]
      without diluting their score with frame t's own low confidence.
    - Optionally bridges 1-frame dropouts where a clear cell is seen at both t-1 and t+1.
    """
    n_frames = len(detections_per_frame)
    refined_per_frame: list[list[dict]] = []

    coords_list = [
        np.array([d["centroid"] for d in dets], dtype=np.float32) if dets else np.empty((0, 2), dtype=np.float32)
        for dets in detections_per_frame
    ]
    raw_confs = [
        np.array([d["confidence"] for d in dets], dtype=np.float32) if dets else np.empty((0,), dtype=np.float32)
        for dets in detections_per_frame
    ]
    hull_areas = [
        np.array([d["hull_area"] for d in dets], dtype=np.float32) if dets else np.empty((0,), dtype=np.float32)
        for dets in detections_per_frame
    ]

    for t in range(n_frames):
        dets_t = detections_per_frame[t]
        n_t = len(dets_t)

        best_before = np.zeros(n_t, dtype=np.float32)
        best_after = np.zeros(n_t, dtype=np.float32)

        # Track which detections in t-1 and t+1 are already accounted for (used if fill_gaps=True)
        used_prev = set()
        used_next = set()

        if n_t > 0:
            for dt in range(-window, window + 1):
                if dt == 0:
                    continue
                nb = t + dt
                if not (0 <= nb < n_frames) or len(detections_per_frame[nb]) == 0:
                    continue

                step = abs(dt)
                dist_mat = cdist(coords_list[t], coords_list[nb])
                row_ind, col_ind = linear_sum_assignment(dist_mat)

                for r, c in zip(row_ind, col_ind):
                    dist = dist_mat[r, c]
                    if dist > step * max_step_dist:
                        continue

                    if dt == -1:
                        used_prev.add(int(c))
                    elif dt == 1:
                        used_next.add(int(c))

                    w_space = np.exp(-0.5 * (dist / (step * spatial_sigma)) ** 2)
                    rel_area_diff = abs(hull_areas[t][r] - hull_areas[nb][c]) / (
                        max(hull_areas[t][r], hull_areas[nb][c]) + 1e-8
                    )
                    w_area = np.exp(-0.5 * (rel_area_diff / area_rel_sigma) ** 2)
                    w_time = time_decay ** step

                    support = float(raw_confs[nb][c] * w_space * w_area * w_time)
                    if dt < 0 and support > best_before[r]:
                        best_before[r] = support
                    elif dt > 0 and support > best_after[r]:
                        best_after[r] = support

        # Combine before/after support:
        # - Bracketed on both sides (before & after): full average of best_before and best_after
        # - Visible on one side only (e.g., entering/exiting or clarifying): 92% of strongest neighbor
        has_both = (best_before > 0) & (best_after > 0)
        bracket_score = np.where(has_both, 0.5 * (best_before + best_after), 0.0)
        onesided_score = 0.92 * np.maximum(best_before, best_after)
        temporal_confs = np.maximum(bracket_score, onesided_score)

        # Only rescue candidates above `min_rescue_raw` so background speckles stay excluded
        eligible_rescue = np.where(raw_confs[t] >= min_rescue_raw, temporal_confs, 0.0)
        final_confs = np.maximum(raw_confs[t], eligible_rescue)

        kept = []
        for idx, det in enumerate(dets_t):
            if final_confs[idx] >= high_conf_thresh:
                det_copy = dict(det)
                det_copy["raw_confidence"] = float(raw_confs[t][idx])
                det_copy["temporal_confidence"] = float(temporal_confs[idx])
                det_copy["confidence"] = float(final_confs[idx])
                det_copy["interpolated"] = False
                kept.append(det_copy)

        # Optional: bridge 1-frame complete dropouts where a clear cell is at both t-1 and t+1
        if fill_gaps and 0 < t < n_frames - 1:
            cand_prev = [
                i for i in range(len(detections_per_frame[t - 1]))
                if i not in used_prev and raw_confs[t - 1][i] >= high_conf_thresh
            ]
            cand_next = [
                j for j in range(len(detections_per_frame[t + 1]))
                if j not in used_next and raw_confs[t + 1][j] >= high_conf_thresh
            ]

            if cand_prev and cand_next:
                gap_dists = cdist(coords_list[t - 1][cand_prev], coords_list[t + 1][cand_next])
                r_ind, c_ind = linear_sum_assignment(gap_dists)

                for r, c in zip(r_ind, c_ind):
                    if gap_dists[r, c] > 2.0 * max_step_dist:
                        continue

                    i_prev, j_next = cand_prev[r], cand_next[c]
                    d_prev = detections_per_frame[t - 1][i_prev]
                    d_next = detections_per_frame[t + 1][j_next]

                    rel_area_diff = abs(d_prev["hull_area"] - d_next["hull_area"]) / (
                        max(d_prev["hull_area"], d_next["hull_area"]) + 1e-8
                    )
                    if rel_area_diff > 0.55:
                        continue

                    cx = 0.5 * (d_prev["centroid"][0] + d_next["centroid"][0])
                    cy = 0.5 * (d_prev["centroid"][1] + d_next["centroid"][1])
                    bx = int(round(0.5 * (d_prev["bbox"][0] + d_next["bbox"][0])))
                    by = int(round(0.5 * (d_prev["bbox"][1] + d_next["bbox"][1])))
                    bw = int(round(0.5 * (d_prev["bbox"][2] + d_next["bbox"][2])))
                    bh = int(round(0.5 * (d_prev["bbox"][3] + d_next["bbox"][3])))
                    interp_hull = 0.5 * (d_prev["hull_area"] + d_next["hull_area"])
                    bridge_conf = float(0.5 * (d_prev["confidence"] + d_next["confidence"]) * time_decay)

                    if bridge_conf >= high_conf_thresh:
                        rect_cnt = np.array(
                            [[[bx, by]], [[bx + bw, by]], [[bx + bw, by + bh]], [[bx, by + bh]]],
                            dtype=np.int32,
                        )
                        kept.append({
                            "centroid": (cx, cy),
                            "bbox": (bx, by, bw, bh),
                            "contour": rect_cnt,
                            "area": interp_hull,
                            "hull_area": interp_hull,
                            "bbox_area": float(bw * bh),
                            "contact": 0.5 * (d_prev["contact"] + d_next["contact"]),
                            "hull_circ": 0.5 * (d_prev["hull_circ"] + d_next["hull_circ"]),
                            "peaks": 1,
                            "raw_confidence": 0.0,
                            "temporal_confidence": bridge_conf,
                            "confidence": bridge_conf,
                            "interpolated": True,
                        })

        refined_per_frame.append(kept)

    return refined_per_frame



def _format_det_stats(idx: int, det: dict) -> str:
    """Format all statistics in a detection dictionary into a clean multi-line string."""
    lines = [f"Cell #{idx}"]

    # Preferred display order for known keys
    priority_keys = [
        ("confidence", "Confidence", ".3f"),
        ("raw_confidence", "Raw conf.", ".3f"),
        ("hull_area", "Hull area", ".0f"),
        ("bbox_area", "BBox area", ".0f"),
        ("area", "Area", ".0f"),
        ("contact", "Hull contact", ".3f"),
        ("hull_circ", "Hull circularity", ".3f"),
        ("peaks", "Number of peaks", ".3f"),
        ("count", "Neightbour count", ".3f")
    ]

    shown = {"bbox", "centroid"}
    for key, label, fmt in priority_keys:
        if key in det:
            lines.append(f"{label}: {det[key]:{fmt}}")
            shown.add(key)

    cx, cy = det["centroid"]
    x, y, w, h = det["bbox"]
    lines.append(f"Centroid: ({cx:.1f}, {cy:.1f})")
    lines.append(f"BBox: x={x}, y={y}, w={w}, h={h}")

    # for key, val in det.items():
    #     if key not in shown:
    #         if isinstance(val, float):
    #             lines.append(f"{key}: {val:.3f}")
    #         else:
    #             lines.append(f"{key}: {val}")

    return "\n".join(lines)


def visualize_detections(frame, detections, title="Détections de l'image"):
    fig, ax = plt.subplots(figsize=(10, 10))
    ax.imshow(frame, cmap="gray")
    img_h, img_w = frame.shape[:2]

    patches = []
    for det in detections:
        x, y, w, h = det["bbox"]
        cx, cy = det["centroid"]
        area = int(det.get("bbox_area", w * h))
        confidence = det["confidence"]

        rect = Rectangle((x, y), w, h, linewidth=1.2, edgecolor="lime", facecolor="none")
        ax.add_patch(rect)
        patches.append(rect)

        ax.plot(cx, cy, "ro", markersize=3)
        ax.text(x, y - 4, f"{area}px", color="yellow", fontsize=7)
        ax.text(x, y + h + 12, f"{confidence:.2f}", color="yellow", fontsize=7)

    # Hover tooltip annotation (hidden until cursor enters a bounding box)
    annot = ax.annotate(
        "",
        xy=(0, 0),
        xytext=(14, 14),
        textcoords="offset points",
        fontsize=8.5,
        family="monospace",
        color="white",
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#141414", edgecolor="cyan", alpha=0.92, lw=1.2),
        arrowprops=dict(arrowstyle="->", color="cyan", lw=1.0),
        zorder=20,
    )
    annot.set_visible(False)

    hovered_idx = [None]  # mutable state to avoid redrawing when cursor stays on the same cell

    def on_hover(event):
        if event.inaxes != ax or event.xdata is None or event.ydata is None:
            if hovered_idx[0] is not None:
                patches[hovered_idx[0]].set_edgecolor("lime")
                patches[hovered_idx[0]].set_linewidth(1.2)
                hovered_idx[0] = None
                annot.set_visible(False)
                fig.canvas.draw_idle()
            return

        mx, my = event.xdata, event.ydata

        # Find all boxes containing the cursor; if overlapping, pick the closest centroid
        candidates = []
        for i, det in enumerate(detections):
            x, y, w, h = det["bbox"]
            if x <= mx <= x + w and y <= my <= y + h:
                cx, cy = det["centroid"]
                dist_sq = (mx - cx) ** 2 + (my - cy) ** 2
                candidates.append((dist_sq, i))

        new_idx = min(candidates)[1] if candidates else None

        if new_idx == hovered_idx[0]:
            return

        # Reset previous highlight
        if hovered_idx[0] is not None:
            patches[hovered_idx[0]].set_edgecolor("lime")
            patches[hovered_idx[0]].set_linewidth(1.2)

        hovered_idx[0] = new_idx

        if new_idx is not None:
            det = detections[new_idx]
            cx, cy = det["centroid"]
            patches[new_idx].set_edgecolor("cyan")
            patches[new_idx].set_linewidth(2.2)

            # Flip tooltip direction near right or top image borders so it never clips
            offset_x = -14 if cx > img_w * 0.65 else 14
            offset_y = -14 if cy < img_h * 0.25 else 14
            annot.set_position((offset_x, offset_y))
            annot.set_ha("right" if offset_x < 0 else "left")
            annot.set_va("top" if offset_y < 0 else "bottom")

            annot.xy = (cx, cy)
            annot.set_text(_format_det_stats(new_idx, det))
            annot.set_visible(True)
        else:
            annot.set_visible(False)

        fig.canvas.draw_idle()

    fig.canvas.mpl_connect("motion_notify_event", on_hover)

    ax.set_title(f"{title} — {len(detections)} cellules trouvées")
    ax.axis("off")
    plt.tight_layout()
    plt.show()
    return fig, ax



def visualize_refinement_on_frame(
    frame: np.ndarray,
    raw_dets: list[dict],
    refined_dets: list[dict],
    high_conf_thresh: float = 0.60,
    title: str = "Temporal Refinement",
):
    """Plot raw vs. temporally refined detections with color-coded outcomes."""
    # Match refined detections back to raw detections by centroid
    refined_by_centroid = {
        (round(d["centroid"][0], 2), round(d["centroid"][1], 2)): d for d in refined_dets
    }

    fig, ax = plt.subplots(figsize=(10, 10))
    ax.imshow(frame, cmap="gray")

    n_direct = n_rescued = n_rejected = 0

    for det in raw_dets:
        x, y, w, h = det["bbox"]
        cx, cy = det["centroid"]
        key = (round(cx, 2), round(cy, 2))
        raw_c = det["confidence"]

        if key in refined_by_centroid:
            ref_det = refined_by_centroid[key]
            final_c = ref_det["confidence"]
            temp_c = ref_det["temporal_confidence"]

            if raw_c >= high_conf_thresh:
                color, ls, tag = "lime", "-", "KEPT"
                n_direct += 1
            else:
                color, ls, tag = "cyan", "-", "RESCUED"
                n_rescued += 1

            label = f"{tag} | raw:{raw_c:.2f} -> final:{final_c:.2f} (tmp:{temp_c:.2f})"
        else:
            color, ls, tag = "red", "--", "REJECTED"
            n_rejected += 1
            label = f"{tag} | raw:{raw_c:.2f}"

        ax.add_patch(
            Rectangle((x, y), w, h, linewidth=1.4, edgecolor=color, linestyle=ls, facecolor="none")
        )
        ax.plot(cx, cy, "o", color=color, markersize=3)
        ax.text(x, y - 4, label, color=color, fontsize=7, bbox=dict(facecolor="black", alpha=0.5, pad=1, edgecolor="none"))

    ax.set_title(
        f"{title} — Kept: {n_direct} (lime) | Rescued: {n_rescued} (cyan) | Rejected: {n_rejected} (red)"
    )
    ax.axis("off")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    tif_path = r"C:\Users\paula\Documents\[1] School\[0] X\[3] 3A\Computer Vision\data\_1_MMStack_A1_1.ome.tif"

    stack = load_stack(tif_path, channel=0, n_channels=1)
    background = np.median(stack, axis=0).astype(np.float32)

    # truc = np.abs(np.abs(stack[1]-stack[0])-np.mean(np.abs(stack[1]-stack[0])))
    # for i in range(1,40):
    #     truc += np.abs(np.abs(stack[i+1]-stack[i])-np.mean(np.abs(stack[i+1]-stack[i])))
    # truc = truc/10

    # visualize_detections(truc, [])

    stackno = 0
    dets, stages = detect_cells_scored(
        stack[stackno],
        background,
        low_conf_thresh=0.0,
        etapes=True,
    )
    # log_crop = show_bbox_log(stack[0], (312, 1191, 86, 101), sigma=4.0)
    # n_peaks, peaks = count_log_peaks(log_crop, stack[0], dets[41]["cnt"], bbox, polarity="positive", plot=True)
    # n_peaks, peaks = count_log_peaks(log_crop, polarity="auto", min_rel_height=0.35, plot=True)

    dets = refine_by_closeness(dets, threshold=0.0)
    visualize_detections(stack[stackno], dets)

    det = dets[36]
    log_crop = show_bbox_log(stages["grad_norm"], det["bbox"], sigma=4.0)
    n_peaks, peaks = count_log_peaks(log_crop, stack[stackno], det["contour"], det["bbox"], polarity="positive", plot=True, same_polarity_thresh=0.1)

    # visualize_debug_stages(stack[0], dets, stages)

    # all_detections = [refine_by_closeness(detect_cells_scored(frame,background,low_conf_thresh=0.0,etapes=False), threshold=0.4319865828347951) for frame in tqdm.tqdm(stack)]

    # with open(r'C:\Users\paula\Documents\[1] School\[0] X\[3] 3A\Computer Vision\Cell detection\optimized_detections.pkl', 'wb') as handle:
    #     pickle.dump(all_detections, handle, protocol=pickle.HIGHEST_PROTOCOL)
    
    # tracks = track_cells(all_detections, max_dist=35.0, max_missed=2, min_track_len=5)
    # tracks = track_cells(all_detections, max_dist=35.0, max_missed=2, min_track_len=5)
    # save_tracking_video(stack, tracks, output_path=r"C:\Users\paula\Documents\[1] School\[0] X\[3] 3A\Computer Vision\data\tracked.mp4", fps=5, tail_length=144)


    # target_frame = 4
    # window = 2
    # start = max(0, target_frame - window)
    # end = min(len(stack), target_frame + window + 1)
    # local_idx = target_frame - start

    # raw_window_dets = [
    #     refine_by_closeness(detect_cells_scored(f, background, low_conf_thresh=0.0), threshold=0.1)
    #     for f in tqdm.tqdm(stack)
    # ]

    # # 3. Second pass: temporal refinement across the window
    # clean_detections = refine_detections_temporally(
    #     raw_window_dets,
    #     window=2,
    #     high_conf_thresh=0.48,  # lower to 0.42 if you want even higher recall
    #     min_rescue_raw=0.12,
    #     fill_gaps=True,
    # )

    # with open(r'C:\Users\paula\Documents\[1] School\[0] X\[3] 3A\Computer Vision\Cell detection\optimized_detections_timed_t01.pkl', 'wb') as handle:
    #     pickle.dump(clean_detections, handle, protocol=pickle.HIGHEST_PROTOCOL)

    # raw_t = raw_window_dets[local_idx]
    # refined_t = refined_window_dets[local_idx]

    # # 4. Print numerical comparison for `target_frame`
    # refined_lookup = {
    #     (round(d["centroid"][0], 2), round(d["centroid"][1], 2)): d for d in refined_t
    # }
    # print(f"Frame {target_frame}: {len(raw_t)} raw candidates -> {len(refined_t)} accepted\n")
    # for i, det in enumerate(raw_t):
    #     key = (round(det["centroid"][0], 2), round(det["centroid"][1], 2))
    #     if key in refined_lookup:
    #         r = refined_lookup[key]
    #         status = "KEPT" if r["raw_confidence"] >= high_thresh else "RESCUED"
    #         print(
    #             f"  Cell #{i:02d} [{status:8s}] | peaks={det['peaks']} | "
    #             f"raw={r['raw_confidence']:.3f} | temporal={r['temporal_confidence']:.3f} | final={r['confidence']:.3f}"
    #         )
    #     else:
    #         print(
    #             f"  Cell #{i:02d} [REJECTED] | peaks={det['peaks']} | "
    #             f"raw={det['confidence']:.3f} (< {high_thresh:.2f} after temporal check)"
    #         )

    # # 5. Visualize the result
    # visualize_refinement_on_frame(
    #     stack[target_frame],
    #     raw_t,
    #     refined_t,
    #     high_conf_thresh=high_thresh,
    #     title=f"Frame {target_frame}",
    # )