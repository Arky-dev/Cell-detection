"""
Fichier de détection par image
"""
from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy.ndimage import binary_fill_holes, binary_propagation

from config.config import PipelineConfig, ScoringConfig, SegmentationConfig
from src.preprocessing.features import contour_edge_strength, contour_snr, estimate_noise_sigma, gaussian_score, hull_contact_and_circularity, ramp
from src.preprocessing.segmentation import binarize_glissante 
from src.preprocessing.peaks import show_bbox_log, count_log_peaks


@dataclass(eq=False)
class Detection:
    centroid: tuple
    bbox: tuple 
    contour: np.ndarray
    hull_area: float
    bbox_area: float
    contact: float
    hull_circ: float
    edge: float = 0.0
    snr: float = 0.0
    peaks: int = 1
    confidence: float = 0.0
    raw_confidence: float | None = None
    temporal_confidence: float | None = None 
    count: int = 0 
    interpolated: bool = False 
    src: int = -1 
    scores: dict = field(default_factory=dict)

    @property
    def area(self) -> float: # a laisser pour pouvoir faire des tests
        return self.hull_area
    
    def __getitem__(self, key): # ca continue de marcher comme un dictionnaire
        return getattr(self, key)

    def get(self, key, default=None):
        return getattr(self, key, default)



def compute_backgrounds(stack):
    
    bg = np.median(stack, axis=0).astype(np.float32)
    return [bg] * len(stack)


@dataclass
class Stages:
    signed_diff: np.ndarray
    abs_diff: np.ndarray
    grad_norm: np.ndarray
    mask: np.ndarray

    def __getitem__(self, key): # ca continue de marcher comme un dictionnaire
        return getattr(self, key)



def segment_frame(frame, background) -> Stages:

    signed = frame.astype(np.float32) - background
    abs_diff = np.abs(signed)
    diff = np.clip(abs_diff, 0, 255).astype(np.uint8)
    # diff = cv2.GaussianBlur(diff, (0, 0), sigmaX=2.0)

    # sobelx = cv2.Sobel(diff, cv2.CV_64F, 1, 0, ksize=3)
    # sobely = cv2.Sobel(diff, cv2.CV_64F, 0, 1, ksize=3)
    # mag = cv2.magnitude(sobelx, sobely)
    sm = cv2.GaussianBlur(abs_diff, (0, 0), 1.0)          # try 0.7 to 1.5; your σ=2 was probably too strong
    mag = cv2.magnitude(cv2.Scharr(sm, cv2.CV_32F, 1, 0), cv2.Scharr(sm, cv2.CV_32F, 0, 1))
    grad_norm = np.clip(mag / (np.percentile(mag, 99.5) + 1e-8) * 255, 0, 255).astype(np.uint8)

    binary = binarize_glissante(grad_norm)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, k)
    filled = binary_fill_holes(closed > 0).astype(np.uint8) * 255
    mask = cv2.morphologyEx(filled, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))

    return Stages(signed, abs_diff, grad_norm, mask)


def _segment_frame(
    frame: np.ndarray,
    background: np.ndarray,
    blur_sigma: float = 1.0,
    edge_gain: float = 1.0,         # >1.0 = stricter edges (fewer false positives), <1.0 = more sensitive
    min_interior_snr: float = 2.5,  # rejects hollow loops enclosing empty background
) -> Stages:
    signed = frame.astype(np.float32) - background
    abs_diff = np.abs(signed)

    # 1. Light denoise and gradient on `signed` (avoids abs() double-edge artifacts)
    signed_smooth = cv2.GaussianBlur(signed, (0, 0), sigmaX=blur_sigma)
    gx = cv2.Scharr(signed_smooth, cv2.CV_32F, 1, 0) / 16.0
    gy = cv2.Scharr(signed_smooth, cv2.CV_32F, 0, 1) / 16.0
    mag = cv2.magnitude(gx, gy)

    # Stable noise-referenced gradient map (no per-frame min-max flicker)
    noise_grad = max(float(1.4826 * np.median(mag)), 1.5)
    grad_norm = np.clip((mag / noise_grad) * 18.0, 0, 255).astype(np.uint8)

    # 2. Contrast-gated Otsu on gradients (prevents Otsu from thresholding empty noise frames)
    otsu_thresh, _ = cv2.threshold(grad_norm, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    min_valid_thresh = 3.5 * 18.0  # minimum 3.5x background gradient noise floor
    thresh = max(float(otsu_thresh), min_valid_thresh) * edge_gain
    edges = (grad_norm >= thresh).astype(np.uint8) * 255

    # 3. Tight morphology so masks hug real membranes without bridging gaps
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, k)
    filled = binary_fill_holes(closed > 0).astype(np.uint8)
    opened = cv2.morphologyEx(filled, cv2.MORPH_OPEN, k)

    # 4. Verify each filled component against actual image signal (rejects hallucinated fills)
    noise_int = max(float(1.4826 * np.median(np.abs(signed_smooth))), 2.0)
    int_snr = np.abs(signed_smooth) / noise_int

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(opened, connectivity=8)
    clean_mask = np.zeros_like(opened, dtype=np.uint8)

    for lbl in range(1, num_labels):
        if stats[lbl, cv2.CC_STAT_AREA] < 100:
            continue
        comp = labels == lbl
        # Must show genuine intensity departure from background inside the filled region
        if float(np.percentile(int_snr[comp], 75)) >= min_interior_snr:
            clean_mask[comp] = 255

    return Stages(signed, abs_diff, grad_norm, clean_mask)




def potentiels_candidats(frame, background, cfg: PipelineConfig, return_stages = False):

    etapes = segment_frame(frame, background)
    noise_sigma = estimate_noise_sigma(etapes.signed_diff)
    contours, _ = cv2.findContours(etapes.mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    candidats = []

    for cnt in contours:

        if cv2.contourArea(cnt) < cfg.seg.min_contour_area:
            continue

        contact, hull_circ, hull_area = hull_contact_and_circularity(cnt, cfg.scoring.touch_tol)
        if hull_area <= 0:
            continue

        M = cv2.moments(cnt)
        if M["m00"] == 0:
            continue

        bbox = cv2.boundingRect(cnt)
        log_crop = show_bbox_log(etapes.grad_norm, bbox, sigma=cfg.scoring.log_sigma)
        n_peaks, _ = count_log_peaks(log_crop, frame, cnt, bbox, polarity="positive", plot=False)

        candidats.append({
            "centroid": (M["m10"] / M["m00"], M["m01"] / M["m00"]),
            "bbox": bbox,
            "contour": cnt,
            "hull_area": hull_area,
            "bbox_area": float(bbox[2] * bbox[3]),
            "contact": contact,
            "hull_circ": hull_circ,
            "edge": contour_edge_strength(etapes.grad_norm, cnt),
            "snr": contour_snr(etapes.abs_diff, cnt, noise_sigma),
            "peaks": int(n_peaks),
        })
    
    return (candidats, etapes) if return_stages else candidats



def score_individuel(det, sc):
    
    scores = {
        "hull_area": gaussian_score(det["hull_area"], *sc.hull_gauss),
        "bbox_area": gaussian_score(det["bbox_area"], *sc.bbox_gauss),
        "contact": ramp(det["contact"], *sc.contact_range),
        "circ": ramp(det["hull_circ"], *sc.circ_range),
        "edge": ramp(det["edge"], *sc.edge_range),
        "snr": ramp(det["snr"], *sc.snr_range),
    }
    if scores["circ"] < sc.peak_circ_thresh:
        scores["peaks"] = float(np.exp(-sc.peak_decay * (det["peaks"] - 1))) if det["peaks"] > 1 else 1.0
    else:
        scores["peaks"] = 1.0
    return scores


def score_cumul(scores, exposants, mini = 0.0):

    conf = 1.0
    for key, w in exposants.items():
        if w == 0:
            continue
        conf *= max(scores[key], mini) ** w
    return float(conf)


def detections(candidates, sc):

    dets = []
    for det in candidates:
        scores = score_individuel(det, sc)
        conf = score_cumul(scores, sc.exponents, sc.score_floor)
        if conf < sc.low_conf_thresh:
            continue
        dets.append(Detection(**det, confidence=conf, scores=scores))
    return dets


def detect_cells(frame, background, cfg, return_stages = False):

    out = potentiels_candidats(frame, background, cfg, return_stages=return_stages)
    if return_stages:
        cands, st = out
        return detections(cands, cfg.scoring), st
    return detections(out, cfg.scoring)