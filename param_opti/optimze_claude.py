"""
Hyperparameter optimisation of the cell-confidence function.

Needs:  pip install optuna numpy scipy
Input:  the pickle of detections produced with low_conf_thresh=0.0 / threshold=0.0
        (list of frames, each a list of dicts)
Scoring: your validate() function.
"""
import json
import pickle
from pathlib import Path

import numpy as np
import optuna
import scipy.spatial

# ----------------------------------------------------------------------------
# CONFIG
# ----------------------------------------------------------------------------
PROJECT_DIR = Path(__file__).resolve().parent.parent
PICKLE_PATH = Path(r"C:\Users\paula\Documents\[1] School\[0] X\[3] 3A\Computer Vision"
                   r"\Cell detection\all_detections_score_0thresh.pkl")
CSV_PATH = PROJECT_DIR / "data" / "pointageA1_1.csv"
OUT_JSON = PROJECT_DIR / "data" /"best_params.json"

N_FRAMES_POINTEES = 100
TRAIN_FRACTION = 0.7      # contiguous block of annotated frames used for optimisation
                          # (set to 1.0 to use everything, with no held-out check)
N_TRIALS = 1500
BETA = 1.0                # F-beta: 1 = F1, >1 favours recall, <1 favours precision
SEED = 0

# >>> adapt to the real module/file names containing your functions <<<
from validation import validate, load_points_csv


# ----------------------------------------------------------------------------
# Scoring primitives (re-implemented; replace with yours if they differ)
# ----------------------------------------------------------------------------
def gaussian_score(x, mean, std_lo, std_hi=None):
    """Gaussian bump, optionally asymmetric (std_lo below the mean, std_hi above)."""
    std_hi = std_lo if std_hi is None else std_hi
    std = np.where(x < mean, std_lo, std_hi)
    return np.exp(-0.5 * ((x - mean) / np.maximum(std, 1e-6)) ** 2)


def ramp(x, low, high):
    """0 below `low`, 1 above `high`, linear in between."""
    return np.clip((x - low) / np.maximum(high - low, 1e-6), 0.0, 1.0)


def _compute_frame_counts(dets):
    """Fallback if detections were saved before refine_by_closeness() added 'count'."""
    if not dets:
        return []
    if "count" in dets[0]:
        return [d["count"] for d in dets]
    coords = np.asarray([d["centroid"] for d in dets], dtype=np.float64)
    tree = scipy.spatial.cKDTree(coords)
    k = min(10, len(dets))
    counts = []
    for det in dets:
        count = 0
        if k > 1:
            distances, indices = tree.query(det["centroid"], k=k)
            for dist, idx in zip(distances[1:], indices[1:]):
                nb = dets[idx]
                if 300 <= nb["bbox_area"] <= 50000:
                    if dist < min(nb["bbox"][2], nb["bbox"][3]) + min(det["bbox"][2], det["bbox"][3]):
                        count += 1
        counts.append(count)
    return counts


# ----------------------------------------------------------------------------
# Data: flatten all detections into arrays for fast vectorised re-scoring
# ----------------------------------------------------------------------------
class Data:
    def __init__(self, all_detections):
        self.n_frames = len(all_detections)
        frames, bboxes = [], []
        cols = {k: [] for k in ("hull_area", "bbox_area", "contact", "hull_circ", "peaks", "count")}
        for f, dets in enumerate(all_detections):
            counts = _compute_frame_counts(dets)
            for d, c in zip(dets, counts):
                frames.append(f)
                bboxes.append(tuple(map(float, d["bbox"])))
                for k in ("hull_area", "bbox_area", "contact", "hull_circ", "peaks"):
                    cols[k].append(d[k])
                cols["count"].append(c)
        self.frames = np.asarray(frames)
        self.bboxes = bboxes
        for k, v in cols.items():
            setattr(self, k, np.asarray(v, dtype=np.float64))
        # detections are stored frame by frame -> contiguous slices per frame
        self.starts = np.searchsorted(self.frames, np.arange(self.n_frames + 1))


# ----------------------------------------------------------------------------
# Parametrised confidence
# ----------------------------------------------------------------------------
BASELINE = dict(
    hull_mean=2000.0, hull_std=1200.0,
    bbox_mean=2700.0, bbox_std_lo=500.0, bbox_std_hi=1000.0,
    contact_lo=0.35, contact_w=0.40,          # ramp 0.35 -> 0.75
    circ_lo=0.35, circ_w=0.45,                # ramp 0.35 -> 0.80
    circ_gate=0.92, peak_decay=0.22,
    w_hull=0.1, w_bbox=0.1, w_contact=0.2, w_circ=0.6, w_peak=1.0,
    count_decay=0.2,
)


def confidence(D: Data, p: dict) -> np.ndarray:
    s_hull = gaussian_score(D.hull_area, p["hull_mean"], p["hull_std"])
    s_bbox = gaussian_score(D.bbox_area, p["bbox_mean"], p["bbox_std_lo"], p["bbox_std_hi"])
    s_contact = ramp(D.contact, p["contact_lo"], p["contact_lo"] + p["contact_w"])
    s_circ = ramp(D.hull_circ, p["circ_lo"], p["circ_lo"] + p["circ_w"])
    peak = np.clip(np.exp(-p["peak_decay"] * (D.peaks - 1)), 0.0, 1.0)
    peak = np.where(s_circ < p["circ_gate"], peak, 1.0)

    # Multiplicative weighted geometric combination (all terms in [0, 1])
    conf = (
        (s_hull ** p["w_hull"])
        * (s_bbox ** p["w_bbox"])
        * (s_contact ** p["w_contact"])
        * (s_circ ** p["w_circ"])
        * (peak ** p["w_peak"])
    )
    # Factor applied in refine_by_closeness (stored "count")
    conf = conf * np.minimum(1.0, np.exp(-p["count_decay"] * (D.count - 1)))
    return conf


# ----------------------------------------------------------------------------
# Evaluation through validate()
# ----------------------------------------------------------------------------
def _get(m, *names):
    for n in names:
        if n in m:
            val = m[n]
            return 0.0 if val is None else float(val)
    raise KeyError(f"None of {names} found in metrics dict with keys {list(m)}")


def fbeta(m, beta=BETA):
    p = _get(m, "precision", "Precision", "prec")
    r = _get(m, "recall", "Recall", "rappel")
    if p + r == 0:
        return 0.0
    b2 = beta ** 2
    return (1 + b2) * p * r / (b2 * p + r)


def evaluate(D: Data, conf: np.ndarray, thr: float, frames, ref):
    """Run validate() restricted to the given annotated frames."""
    if not frames:
        return {"TP": 0, "FP": 0, "FN": 0, "precision": 0.0, "recall": 0.0, "F1": 0.0}
    keep = conf >= thr
    dets = [[] for _ in range(D.n_frames)]
    for f in frames:
        a, b = D.starts[f], D.starts[f + 1]
        idx = np.flatnonzero(keep[a:b]) + a
        dets[f] = [{"bbox": D.bboxes[i]} for i in idx]
    _, m = validate(dets, ref, n_frames=max(frames) + 1)
    return m


# ----------------------------------------------------------------------------
# Search space
# ----------------------------------------------------------------------------
def suggest(trial: optuna.Trial):
    p = dict(
        hull_mean=trial.suggest_float("hull_mean", 1000, 3500),
        hull_std=trial.suggest_float("hull_std", 300, 3000, log=True),
        bbox_mean=trial.suggest_float("bbox_mean", 1200, 4500),
        bbox_std_lo=trial.suggest_float("bbox_std_lo", 200, 2500, log=True),
        bbox_std_hi=trial.suggest_float("bbox_std_hi", 300, 4000, log=True),
        contact_lo=trial.suggest_float("contact_lo", 0.0, 0.7),
        contact_w=trial.suggest_float("contact_w", 0.05, 0.6),
        circ_lo=trial.suggest_float("circ_lo", 0.0, 0.7),
        circ_w=trial.suggest_float("circ_w", 0.05, 0.7),
        circ_gate=trial.suggest_float("circ_gate", 0.5, 1.0),
        peak_decay=trial.suggest_float("peak_decay", 0.01, 1.5, log=True),
        w_hull=trial.suggest_float("w_hull", 0.0, 1.0),
        w_bbox=trial.suggest_float("w_bbox", 0.0, 1.0),
        w_contact=trial.suggest_float("w_contact", 0.0, 1.0),
        w_circ=trial.suggest_float("w_circ", 0.0, 1.0),
        w_peak=trial.suggest_float("w_peak", 0.0, 1.0),
        count_decay=trial.suggest_float("count_decay", 0.0, 1.0),
    )
    thr = trial.suggest_float("threshold", 0.0, 0.999)
    return p, thr


def best_threshold(D, p, frames, ref, grid=np.linspace(0.0, 0.99, 200)):
    """Fair baseline: sweep the threshold for a fixed parameter set."""
    conf = confidence(D, p)
    best = max(((fbeta(evaluate(D, conf, t, frames, ref)), t) for t in grid), key=lambda x: x[0])
    return float(best[1])


def report(name, D, p, thr, frames, ref):
    if not frames:
        return
    m = evaluate(D, confidence(D, p), thr, frames, ref)
    print(f"  {name:<6} ({len(frames):3d} frames): {m}   F{BETA:g} = {fbeta(m):.4f}")


# ----------------------------------------------------------------------------
def main():
    with open(PICKLE_PATH, "rb") as h:
        all_detections = pickle.load(h)
    D = Data(all_detections)

    points = load_points_csv(CSV_PATH)
    reference_points = {f: p for f, p in points.items() if f < N_FRAMES_POINTEES}

    # Only evaluate on annotated frames (un-annotated ones would count every detection as FP;
    # frame 77 is skipped inside validate())
    annotated = sorted(f for f in reference_points if f < D.n_frames and f != 77)
    cut = int(round(TRAIN_FRACTION * len(annotated)))
    train, test = annotated[:cut], annotated[cut:]     # contiguous split: neighbouring frames are
    ref_train = {f: reference_points[f] for f in train}  # highly correlated, so don't interleave
    ref_test = {f: reference_points[f] for f in test}
    ref_all = {f: reference_points[f] for f in annotated}
    print(f"{len(annotated)} annotated frames -> {len(train)} train / {len(test)} test, "
          f"{len(D.bboxes)} candidate detections")

    def objective(trial):
        p, thr = suggest(trial)
        m = evaluate(D, confidence(D, p), thr, train, ref_train)
        return fbeta(m)

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=SEED, multivariate=True, n_startup_trials=150),
    )
    # Start from your current parameters so the result can't be worse than the baseline
    base_thr = best_threshold(D, BASELINE, train, ref_train)
    study.enqueue_trial({**BASELINE, "threshold": base_thr})

    def cb(study, trial):
        if (trial.number + 1) % 100 == 0:
            print(f"  trial {trial.number + 1:5d}  best train F{BETA:g} = {study.best_value:.4f}")

    study.optimize(objective, n_trials=N_TRIALS, callbacks=[cb])

    best = dict(study.best_params)
    best_thr = best.pop("threshold")

    print("\n=== Baseline (your current params, best threshold on train = "
          f"{base_thr:.3f}) ===")
    report("train", D, BASELINE, base_thr, train, ref_train)
    report("test", D, BASELINE, base_thr, test, ref_test)
    report("all", D, BASELINE, base_thr, annotated, ref_all)

    print(f"\n=== Optimised (threshold = {best_thr:.4f}) ===")
    report("train", D, best, best_thr, train, ref_train)
    report("test", D, best, best_thr, test, ref_test)
    report("all", D, best, best_thr, annotated, ref_all)

    print("\nBest parameters:")
    for k, v in best.items():
        print(f"  {k:<12} = {v:.4f}")
    OUT_JSON.write_text(json.dumps({"params": best, "threshold": best_thr}, indent=2))
    print(f"\nSaved to {OUT_JSON.resolve()}")

    print(f"""
Paste into detect_cells_scored():
    hull_area_prior = ({best['hull_mean']:.1f}, {best['hull_std']:.1f})
    bbox_area_prior = ({best['bbox_mean']:.1f}, {best['bbox_std_lo']:.1f}, {best['bbox_std_hi']:.1f})
    s_contact = _ramp(contact,   low={best['contact_lo']:.3f}, high={best['contact_lo'] + best['contact_w']:.3f})
    s_circ    = _ramp(hull_circ, low={best['circ_lo']:.3f}, high={best['circ_lo'] + best['circ_w']:.3f})
    peak_score = _ramp(np.exp(-{best['peak_decay']:.3f}*(n_peaks-1)), 0.0, 1.0) if s_circ < {best['circ_gate']:.3f} else 1
    confidence = (
        (s_hull_area ** {best['w_hull']:.3f})
        * (s_bbox_area ** {best['w_bbox']:.3f})
        * (s_contact ** {best['w_contact']:.3f})
        * (s_circ ** {best['w_circ']:.3f})
        * (peak_score ** {best['w_peak']:.3f})
    )
In refine_by_closeness():
    det['confidence'] *= min(1, np.exp(-{best['count_decay']:.3f}*(count-1)));  threshold = {best_thr:.4f}
""")


if __name__ == "__main__":
    main()