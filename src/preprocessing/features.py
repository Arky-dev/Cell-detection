import cv2
import numpy as np


def ramp(val, low, high):
    
    return float(np.clip((val - low) / (high - low + 1e-8), 0.0, 1.0))


def gaussian_score(val, mean, std_low, std_high = None):
    
    if std_high is None:
        std_high = std_low
    std = std_low if val <= mean else std_high
    return float(np.exp(-0.5 * ((val - mean) / (std + 1e-8)) ** 2))


def _resample_closed(pts: np.ndarray, n_min: int = 20) -> tuple[np.ndarray, float]:
    
    closed = np.vstack([pts, pts[0]])
    seg = np.hypot(*np.diff(closed, axis=0).T)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    perim = float(cum[-1])
    s = np.linspace(0, perim, max(int(round(perim)), n_min), endpoint=False)
    return np.column_stack([np.interp(s, cum, closed[:, 0]), np.interp(s, cum, closed[:, 1])]), perim


def hull_contact_and_circularity(contour, tolerance = 2.0):

    pts = contour.reshape(-1, 2).astype(np.float32)
    if len(pts) < 5:
        return 0.0, 0.0, 0.0

    hull = cv2.convexHull(pts)
    hull_area = float(cv2.contourArea(hull))
    hull_perim = float(cv2.arcLength(hull, closed=True))
    if hull_perim == 0 or hull_area == 0:
        return 0.0, 0.0, 0.0
    hull_circ = min(4.0 * np.pi * hull_area / hull_perim ** 2, 1.0)

    hull_samples, _ = _resample_closed(hull.reshape(-1, 2))
    cnt_samples, _ = _resample_closed(pts)

    tol_sq = tolerance ** 2
    touching = 0
    for i in range(0, len(hull_samples), 512):
        chunk = hull_samples[i:i + 512]
        d2 = np.sum((chunk[:, None, :] - cnt_samples[None, :, :]) ** 2, axis=-1)
        touching += int(np.sum(d2.min(axis=1) <= tol_sq))
    return float(touching / len(hull_samples)), float(hull_circ), hull_area


def contour_edge_strength(grad_norm, cnt):

    pts = cnt.reshape(-1, 2)
    return float(np.mean(grad_norm[pts[:, 1], pts[:, 0]])) / 255.0


def estimate_noise_sigma(signed_diff):

    med = np.median(signed_diff)
    return float(1.4826 * np.median(np.abs(signed_diff - med)))


def contour_snr(abs_diff: np.ndarray, cnt: np.ndarray, noise_sigma: float, ring: int = 8) -> float:
    """(mean |diff| inside contour - mean |diff| in a surrounding ring) / noise_sigma.

    Independent of cell size, which is what separates a small real cell from speckle.
    The ring may include a neighbouring cell; that only lowers the SNR (conservative).
    """
    H, W = abs_diff.shape
    x, y, w, h = cv2.boundingRect(cnt)
    m = ring + 1
    x0, y0 = max(x - m, 0), max(y - m, 0)
    x1, y1 = min(x + w + m, W), min(y + h + m, H)
    crop = abs_diff[y0:y1, x0:x1]

    mask = np.zeros(crop.shape, np.uint8)
    shifted = (cnt - np.array([[x0, y0]])).astype(np.int32)
    cv2.drawContours(mask, [shifted], -1, 255, thickness=-1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * ring + 1, 2 * ring + 1))
    ring_mask = (cv2.dilate(mask, kernel) > 0) & (mask == 0)
    if not mask.any() or not ring_mask.any():
        return 0.0
    inside = float(crop[mask > 0].mean())
    outside = float(crop[ring_mask].mean())
    return (inside - outside) / (noise_sigma + 1e-8)