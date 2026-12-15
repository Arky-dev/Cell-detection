import cv2
import numpy as np
from scipy.ndimage import maximum_filter
import matplotlib.pyplot as plt


def show_bbox_log(frame, bbox, sigma):

    x, y, w, h = bbox
    img_h, img_w = frame.shape[:2]

    pad = int(np.ceil(3 * sigma))
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(img_w, x + w + pad), min(img_h, y + h + pad)

    patch = frame[y0:y1, x0:x1].astype(np.float32)
    blurred = cv2.GaussianBlur(patch, (0, 0), sigmaX=sigma)
    lap_patch = cv2.Laplacian(blurred, cv2.CV_32F, ksize=3)

    log_crop = lap_patch[y - y0 : y - y0 + h, x - x0 : x - x0 + w]

    return log_crop


def count_log_peaks(log_crop, frame, contour, bbox, polarity = "auto", min_distance = None, min_rel_height = 0.5, hull_dilate_px = 2,  same_polarity_thresh = 0.1,  plot = True):

    x, y, w, h = bbox
    shifted_cnt = contour - [x, y]
    orig_crop = frame if frame.shape[:2] == (h, w) else frame[y : y + h, x : x + w]

    contour_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.drawContours(contour_mask, [shifted_cnt], -1, 1, thickness=-1)

    hull = cv2.convexHull(shifted_cnt)
    hull_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.drawContours(hull_mask, [hull], -1, 1, thickness=-1)

    if hull_dilate_px > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * hull_dilate_px + 1, 2 * hull_dilate_px + 1))
        valid_mask = cv2.dilate(hull_mask, k) > 0
    else:
        valid_mask = hull_mask > 0

    r_cnt = float(cv2.distanceTransform(contour_mask, cv2.DIST_L2, 5).max())
    r_hull = float(cv2.distanceTransform(hull_mask, cv2.DIST_L2, 5).max())
    r_ref = max(r_cnt, 0.5 * r_hull)
    if r_ref <= 0:
        return 0, np.empty((0, 2), dtype=int)

    if min_distance is None:
        min_distance = max(4, int(round(0.65 * r_ref)))

    if polarity == "auto":
        hull_vals = log_crop[valid_mask]
        polarity = "positive" if np.max(hull_vals) >= abs(np.min(hull_vals)) else "negative"

    response = np.maximum(log_crop if polarity == "positive" else -log_crop, 0.0)

    max_val = float(response[valid_mask].max())
    if max_val <= 0:
        return 0, np.empty((0, 2), dtype=int)

    local_max = (
        (response == maximum_filter(response, size=2 * min_distance + 1))
        & valid_mask
        & (response >= min_rel_height * max_val)
    )
    peaks_yx = np.argwhere(local_max)
    if len(peaks_yx) == 0:
        return 0, np.empty((0, 2), dtype=int)

    strengths = response[peaks_yx[:, 0], peaks_yx[:, 1]]
    peaks_yx = peaks_yx[np.argsort(strengths)[::-1]]

    border_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.drawContours(border_mask, [shifted_cnt], -1, 1, thickness=2)
    border_val = float(np.median(orig_crop[border_mask > 0]))

    p1_y, p1_x = peaks_yx[0]
    interior_val = float(np.mean(orig_crop[max(0, p1_y - 1) : min(h, p1_y + 2), max(0, p1_x - 1) : min(w, p1_x + 2)]))

    kept_peaks = [peaks_yx[0]]
    rejected_peaks = []
    for py, px in peaks_yx[1:]:
        y0, y1 = max(0, py - 1), min(h, py + 2)
        x0, x1 = max(0, px - 1), min(w, px + 2)
        peak_val = float(np.mean(orig_crop[y0:y1, x0:x1]))

        is_on_border = border_mask[py, px] > 0
        closer_to_border = (
            abs(border_val - interior_val) > 2.0
            and abs(peak_val - border_val) < abs(peak_val - interior_val)
        )
        if is_on_border or closer_to_border:
            rejected_peaks.append([py, px])
        else:
            kept_peaks.append([py, px])

    _, comp_labels = cv2.connectedComponents(
        (response > same_polarity_thresh * max_val).astype(np.uint8),
        connectivity=8,
    )
    unique_peaks = []
    seen_components = set()
    for py, px in kept_peaks:
        comp_id = int(comp_labels[py, px])
        if comp_id != 0 and comp_id in seen_components:
            continue
        seen_components.add(comp_id)
        unique_peaks.append([py, px])

    peaks_yx = np.array(unique_peaks, dtype=int).reshape(-1, 2)
    rejected_yx = np.array(rejected_peaks, dtype=int).reshape(-1, 2)

    if plot:
        _, ax = plt.subplots(figsize=(4.5, 4.5))
        vmax = max(float(np.max(np.abs(log_crop))), 1e-6)
        ax.imshow(log_crop, cmap="RdBu_r", vmin=-vmax, vmax=vmax)

        pts = shifted_cnt.reshape(-1, 2)
        closed_pts = np.vstack([pts, pts[0]])
        ax.plot(closed_pts[:, 0], closed_pts[:, 1], color="lime", lw=1.4)
        ax.contour(valid_mask.astype(float), levels=[0.5], colors="cyan", linestyles="--", linewidths=0.9)

        if len(rejected_yx) > 0:
            ax.plot(rejected_yx[:, 1], rejected_yx[:, 0], "rx", markersize=8, markeredgewidth=1.8)

        if len(peaks_yx) > 0:
            ax.plot(peaks_yx[:, 1], peaks_yx[:, 0], "yo", markersize=8, markeredgecolor="black")
            for i, (py, px) in enumerate(peaks_yx):
                ax.text(px + 2, py - 2, f"#{i+1} ({response[py, px]/max_val:.2f})", color="yellow", fontsize=8)

        ax.set_title(
            f"{len(peaks_yx)} peak(s) ({polarity}) | border={border_val:.0f}, interior={interior_val:.0f}",
            fontsize=9,
        )
        ax.axis("off")
        plt.tight_layout()
        plt.show()

    return len(peaks_yx), peaks_yx