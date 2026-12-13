from dataclasses import replace

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

from config.config import SpatialConfig, TemporalConfig
from src.detection import Detection


def raf_proximite(dets, cfg):

    if len(dets) == 0:
        return []

    coords = np.array([d.centroid for d in dets], dtype=float)
    mins = np.array([min(d.bbox[2], d.bbox[3]) for d in dets], dtype=float)
    areas = np.array([d.bbox_area for d in dets], dtype=float)
    usable = (areas >= cfg.min_neighbor_bbox_area) & (areas <= cfg.max_neighbor_bbox_area)

    tree = cKDTree(coords)
    max_min = mins.max()

    out = []
    for i, det in enumerate(dets):
        count = 0
        
        for j in tree.query_ball_point(coords[i], r=mins[i] + max_min):
            if j == i or not usable[j]:
                continue
            if np.hypot(*(coords[i] - coords[j])) < mins[j] + mins[i]:
                count += 1
        
        factor = min(1.0, float(np.exp(-cfg.k_decay * (count - 1))))
        new = replace(det, confidence=det.confidence * factor, count=count)

        if new.confidence >= cfg.keep_threshold:
            out.append(new)
    
    return out



def _gated_assignment(dist: np.ndarray, gate: float):
    """Hungarian matching where pairs farther than `gate` can never be chosen.

    (Gating AFTER the assignment lets a far pair steal a good partner.)
    """
    big = 1e6
    cost = np.where(dist > gate, big, dist)
    rows, cols = linear_sum_assignment(cost)
    ok = cost[rows, cols] < big
    return rows[ok], cols[ok]


def _frame_arrays(frames: list[list[Detection]]):
    coords = [np.array([d.centroid for d in f], dtype=np.float32).reshape(-1, 2) for f in frames]
    confs = [np.array([d.confidence for d in f], dtype=np.float32) for f in frames]
    areas = [np.array([d.hull_area for d in f], dtype=np.float32) for f in frames]
    return coords, confs, areas


def _neighbor_support(t, frames, coords, confs, areas, cfg: TemporalConfig):
    """For each detection at t: best weighted confidence from frames before / after.

    Returns (best_before, best_after, used_prev, used_next); used_* are indices in
    frames[t-1] / frames[t+1] already matched to something at t.
    """
    n_t = len(frames[t])
    before = np.zeros(n_t, np.float32)
    after = np.zeros(n_t, np.float32)
    used_prev: set[int] = set()
    used_next: set[int] = set()
    if n_t == 0:
        return before, after, used_prev, used_next

    n_frames = len(frames)
    for dt in range(-cfg.window, cfg.window + 1):
        nb = t + dt
        if dt == 0 or not (0 <= nb < n_frames) or len(frames[nb]) == 0:
            continue
        step = abs(dt)
        dist = cdist(coords[t], coords[nb])
        rows, cols = _gated_assignment(dist, step * cfg.max_step_dist)

        for r, c in zip(rows, cols):
            if dt == -1:
                used_prev.add(int(c))
            elif dt == 1:
                used_next.add(int(c))
            w_space = np.exp(-0.5 * (dist[r, c] / (step * cfg.spatial_sigma)) ** 2)
            rel = abs(areas[t][r] - areas[nb][c]) / (max(areas[t][r], areas[nb][c]) + 1e-8)
            w_area = np.exp(-0.5 * (rel / cfg.area_rel_sigma) ** 2)
            support = float(confs[nb][c] * w_space * w_area * cfg.time_decay ** step)
            if dt < 0:
                before[r] = max(before[r], support)
            else:
                after[r] = max(after[r], support)
    return before, after, used_prev, used_next


def _combine_support(before, after, raw, cfg: TemporalConfig):
    """Merge before/after support into (temporal_conf, final_conf)."""
    both = (before > 0) & (after > 0)
    bracket = np.where(both, 0.5 * (before + after), 0.0)
    one_sided = cfg.one_sided_factor * np.maximum(before, after)
    one_sided = np.where(raw < cfg.two_sided_below, 0.0, one_sided)   # weak raw -> need both sides
    temporal = np.maximum(bracket, one_sided)
    if cfg.max_boost is not None:
        temporal = np.minimum(temporal, raw + cfg.max_boost)
    rescue = np.where(raw >= cfg.min_rescue_raw, temporal, 0.0)
    return temporal, np.maximum(raw, rescue)


def _bridge_gaps(t, frames, coords, confs, used_prev, used_next, kept, cfg: TemporalConfig):
    """Synthesize detections at t where a clear cell exists at t-1 and t+1 but is missing at t."""
    cand_prev = [i for i in range(len(frames[t - 1]))
                 if i not in used_prev and confs[t - 1][i] >= cfg.high_conf_thresh]
    cand_next = [j for j in range(len(frames[t + 1]))
                 if j not in used_next and confs[t + 1][j] >= cfg.high_conf_thresh]
    if not cand_prev or not cand_next:
        return []

    gap = cdist(coords[t - 1][cand_prev], coords[t + 1][cand_next])
    rows, cols = _gated_assignment(gap, 2.0 * cfg.max_step_dist)

    bridged = []
    for r, c in zip(rows, cols):
        a, b = frames[t - 1][cand_prev[r]], frames[t + 1][cand_next[c]]
        rel = abs(a.hull_area - b.hull_area) / (max(a.hull_area, b.hull_area) + 1e-8)
        if rel > cfg.gap_area_rel_max:
            continue
        conf = 0.5 * (a.confidence + b.confidence) * cfg.time_decay
        if conf < cfg.high_conf_thresh:
            continue

        cx = 0.5 * (a.centroid[0] + b.centroid[0])
        cy = 0.5 * (a.centroid[1] + b.centroid[1])
        if any(np.hypot(cx - k.centroid[0], cy - k.centroid[1]) < cfg.bridge_dedup_dist for k in kept):
            continue

        bx, by, bw, bh = (int(round(0.5 * (u + v))) for u, v in zip(a.bbox, b.bbox))
        rect = np.array([[[bx, by]], [[bx + bw, by]], [[bx + bw, by + bh]], [[bx, by + bh]]], dtype=np.int32)
        bridged.append(Detection(
            centroid=(cx, cy), bbox=(bx, by, bw, bh), contour=rect,
            hull_area=0.5 * (a.hull_area + b.hull_area), bbox_area=float(bw * bh),
            contact=0.5 * (a.contact + b.contact), hull_circ=0.5 * (a.hull_circ + b.hull_circ),
            edge=0.5 * (a.edge + b.edge), snr=0.5 * (a.snr + b.snr), peaks=1,
            confidence=float(conf), raw_confidence=0.0, temporal_confidence=float(conf),
            interpolated=True, src=-1,
        ))
    return bridged


def refine_temporal(frame_detections, cfg):
    
    coords, confs, areas = _frame_arrays(frame_detections)
    n = len(frame_detections)
    out = []

    for t in range(n):
        before, after, used_prev, used_next = _neighbor_support(t, frame_detections, coords, confs, areas, cfg)
        raw = confs[t]
        temporal, final = _combine_support(before, after, raw, cfg)

        kept = [
            replace(d, raw_confidence=float(raw[i]), temporal_confidence=float(temporal[i]),
                    confidence=float(final[i]), interpolated=False, src=i)
            for i, d in enumerate(frame_detections[t]) if final[i] >= cfg.high_conf_thresh
        ]
        if cfg.fill_gaps and 0 < t < n - 1:
            kept += _bridge_gaps(t, frame_detections, coords, confs, used_prev, used_next, kept, cfg)
        out.append(kept)
    return out