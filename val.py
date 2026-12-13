import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from src.io import load_detections


def load_points_csv(path) -> dict[int, list[tuple[float, float]]]:

    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]
    out: dict[int, list[tuple[float, float]]] = defaultdict(list)
    for x, y, s in zip(df["x"], df["y"], df["slice"]):
        out[int(s) - 1].append((float(x), float(y)))
    return dict(out)


def _edges(points, dets, match: str, max_dist: float) -> list[list[int]]:
    if match == "contour":
        import cv2
    edges = []
    for px, py in points:
        e = []
        for j, d in enumerate(dets):
            if match == "bbox":
                x, y, w, h = d["bbox"]
                ok = x <= px < x + w and y <= py < y + h
            elif match == "contour":
                ok = cv2.pointPolygonTest(d["contour"], (float(px), float(py)), False) >= 0
            elif match == "distance":
                cx, cy = d["centroid"]
                ok = np.hypot(px - cx, py - cy) <= max_dist
            else:
                raise ValueError(f"unknown match mode: {match}")
            if ok:
                e.append(j)
        edges.append(e)
    return edges


def one_to_one_matching(points, dets, match="bbox", max_dist=20.0) -> dict[int, int]:
    """Maximum one-to-one matching. Returns {det_index: point_index}."""
    edges = _edges(points, dets, match, max_dist)
    det_to_point: dict[int, int] = {}

    def augment(i: int, seen: set[int]) -> bool:
        for j in edges[i]:
            if j in seen:
                continue
            seen.add(j)
            if j not in det_to_point or augment(det_to_point[j], seen):
                det_to_point[j] = i
                return True
        return False

    for i in range(len(points)):
        augment(i, set())
    return det_to_point


def _metrics(tp: int, fp: int, fn: int) -> dict:
    p = tp / (tp + fp) if tp + fp else None
    r = tp / (tp + fn) if tp + fn else None
    f1 = None if p is None or r is None else (2 * p * r / (p + r) if p + r else 0.0)
    return {"TP": tp, "FP": fp, "FN": fn, "precision": p, "recall": r, "F1": f1}


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #
def evaluate(frames, ref, eval_frames, match="bbox", max_dist=20.0, min_conf=0.0):
    """Return (rows, overall, tp_dets, fp_dets, fn_points).

    tp_dets / fp_dets : list of (frame_idx, detection)
    fn_points         : list of (frame_idx, (x, y))
    """
    rows, tot = [], [0, 0, 0]
    tp_dets, fp_dets, fn_points = [], [], []
    for t in eval_frames:
        dets = [d for d in (frames[t] if t < len(frames) else []) if d["confidence"] >= min_conf]
        pts = ref.get(t, [])
        m = one_to_one_matching(pts, dets, match, max_dist)
        tp = len(m)
        fp, fn = len(dets) - tp, len(pts) - tp

        matched_pts = set(m.values())
        tp_dets += [(t, d) for j, d in enumerate(dets) if j in m]
        fp_dets += [(t, d) for j, d in enumerate(dets) if j not in m]
        fn_points += [(t, pts[i]) for i in range(len(pts)) if i not in matched_pts]

        tot[0] += tp; tot[1] += fp; tot[2] += fn
        rows.append({"frame": t + 1, **_metrics(tp, fp, fn)})
    return rows, _metrics(*tot), tp_dets, fp_dets, fn_points


def sweep(frames, ref, eval_frames, thresholds, **kw):
    """Global metrics vs. a minimum-confidence filter applied to the saved detections.

    For a faithful sweep, run the pipeline with a LOW TemporalConfig.high_conf_thresh (e.g. 0.2)
    so the pickle still contains the weak detections; bridging depends on that threshold.
    """
    print(f"{'thr':>6} {'TP':>6} {'FP':>6} {'FN':>6} {'prec':>7} {'rec':>7} {'F1':>7}")
    best = (None, -1.0)
    for thr in thresholds:
        _, o, *_ = evaluate(frames, ref, eval_frames, min_conf=thr, **kw)
        f = lambda v: "   -   " if v is None else f"{v:7.3f}"
        print(f"{thr:6.2f} {o['TP']:6d} {o['FP']:6d} {o['FN']:6d} {f(o['precision'])} {f(o['recall'])} {f(o['F1'])}")
        if o["F1"] is not None and o["F1"] > best[1]:
            best = (thr, o["F1"])
    print(f"best F1 = {best[1]:.3f} at threshold {best[0]}")


# --------------------------------------------------------------------------- #
# Diagnostics: what do the false positives look like compared to true positives?
# --------------------------------------------------------------------------- #
def _vals(dets, key):
    out = []
    for _, d in dets:
        v = d.get(key)
        if v is not None:
            out.append(float(v))
    return np.array(out)


def describe_errors(tp_dets, fp_dets, keys=("confidence", "hull_area", "snr", "contact", "hull_circ", "peaks", "count", "edge", "raw_confidence", "temporal_confidence")):
    print(f"\n{'feature':<12} | {'TP  p10 / med / p90':<28} | FP  p10 / med / p90")
    for k in keys:
        a, b = _vals(tp_dets, k), _vals(fp_dets, k)
        if len(a) == 0 or len(b) == 0:
            continue
        fa = " / ".join(f"{v:8.2f}" for v in np.percentile(a, [10, 50, 90]))
        fb = " / ".join(f"{v:8.2f}" for v in np.percentile(b, [10, 50, 90]))
        print(f"{k:<12} | {fa:<28} | {fb}")


def write_errors_csv(path, fp_dets, fn_points):
    cols = ["kind", "frame", "x", "y", "confidence", "hull_area", "snr", "peaks", "count", "interpolated"]
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for t, d in fp_dets:
            cx, cy = d["centroid"]
            w.writerow({"kind": "FP", "frame": t + 1, "x": round(cx, 1), "y": round(cy, 1),
                        **{k: d.get(k) for k in cols[4:]}})
        for t, (x, y) in fn_points:
            w.writerow({"kind": "FN", "frame": t + 1, "x": round(x, 1), "y": round(y, 1)})


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
def run_validation(pkl_path, csv_path, out_prefix, n_annotated=100, skip_frames=(),
                   match="bbox", max_dist=20.0, min_conf=0.0, do_sweep=False):
    frames, cfg = load_detections(pkl_path)

    frames = [[d for d in f if d["temporal_confidence"] is None or d["temporal_confidence"] >= 0.3] for f in frames]
    ref = load_points_csv(csv_path)

    skip = set(skip_frames)
    eval_frames = [t for t in range(n_annotated) if t not in skip]
    n_pts = sum(len(ref.get(t, [])) for t in eval_frames)
    n_missing = sum(1 for t in eval_frames if t not in ref)
    print(f"{len(frames)} frames of detections; evaluating {len(eval_frames)} frames, {n_pts} reference points")
    if n_missing:
        print(f"warning: {n_missing} evaluated frames have no reference point at all "
              f"(all their detections count as FP). Add them to skip_frames if they were simply not annotated.")

    kw = dict(match=match, max_dist=max_dist)
    rows, overall, tp_dets, fp_dets, fn_points = evaluate(frames, ref, eval_frames, min_conf=min_conf, **kw)

    with open(f"{out_prefix}_validation.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["frame", "TP", "FP", "FN", "precision", "recall", "F1"])
        w.writeheader()
        w.writerows(rows)
        w.writerow({"frame": "GLOBAL", **overall})
    write_errors_csv(f"{out_prefix}_errors.csv", fp_dets, fn_points)

    print("GLOBAL:", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in overall.items()})
    describe_errors(tp_dets, fp_dets)
    if do_sweep:
        print()
        sweep(frames, ref, eval_frames, np.arange(0.2, 0.95, 0.05), **kw)
    return overall


if __name__ == "__main__":

    BASE = Path(r"C:\Users\paula\Documents\[1] School\[0] X\[3] 3A\Computer Vision")

    PKL_PATH   = BASE / "Cell detection" / "results" / "A1_1_detections.pkl"  
    CSV_PATH   = BASE / "data" / "pointageA1_1.csv" 
    OUT_PREFIX = str(BASE / "data" / "validation_A1_1") 

    N_ANNOTATED = 100  
    SKIP_FRAMES = [77] 
    MATCH       = "bbox"     # "bbox" (old behaviour) | "contour" | "distance"
    MAX_DIST    = 20.0       # only used when MATCH == "distance"
    MIN_CONF    = 0.0  
    DO_SWEEP    = False 

    run_validation(PKL_PATH, CSV_PATH, OUT_PREFIX, N_ANNOTATED, SKIP_FRAMES,
                   MATCH, MAX_DIST, MIN_CONF, DO_SWEEP)