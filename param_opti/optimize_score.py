import json
import pickle
from pathlib import Path

import numpy as np
import scipy.spatial

# ---------------------------------------------------------------------------
# 1. Import your validation function and ground-truth reference_points
#    Replace `your_validation_module` with the actual filename (without .py)
# ---------------------------------------------------------------------------
from validation import validate, load_points_csv

PROJECT_DIR = Path(__file__).resolve().parent.parent 

csv_path = PROJECT_DIR / "data" / "pointageA1_1.csv"
points = load_points_csv(csv_path)

n_frames_pointees = 100
if n_frames_pointees is None:
    n_frames_pointees = max(points, default=-1) + 1

reference_points = {f: p for f, p in points.items() if f <= n_frames_pointees}

PKL_PATH = Path(
    r"C:\Users\paula\Documents\[1] School\[0] X\[3] 3A\Computer Vision\Cell detection\all_detections_score_0thresh.pkl"
)
OUTPUT_PARAMS_PATH = PKL_PATH.with_name("optimized_cell_params.json")

N_TRIALS = 400
N_FOLDS = 5
F_BETA = 1.0  # 1.0 = F1; >1.0 favors recall, <1.0 favors precision
RANDOM_SEED = 42


# ---------------------------------------------------------------------------
# 2. Data Preparation & Vectorized Scoring
# ---------------------------------------------------------------------------
def ensure_neighbor_counts(all_detections: list[list[dict]]) -> list[list[dict]]:
    """Uses existing det['count'] from refine_by_closeness, or computes it once if missing."""
    prepared = []
    for dets in all_detections:
        if not dets:
            prepared.append([])
            continue
        if "count" in dets[0]:
            prepared.append(dets)
            continue

        coords = np.array([d["centroid"] for d in dets], dtype=np.float64)
        tree = scipy.spatial.cKDTree(coords)
        k = min(10, len(dets))
        frame_out = []
        for det in dets:
            d = det.copy()
            count = 0
            if k > 1:
                distances, indices = tree.query(det["centroid"], k=k)
                for dist, idx in zip(distances[1:], indices[1:]):
                    nb = dets[idx]
                    if 300 <= nb["bbox_area"] <= 50000:
                        if dist < min(nb["bbox"][2], nb["bbox"][3]) + min(det["bbox"][2], det["bbox"][3]):
                            count += 1
            d["count"] = count
            frame_out.append(d)
        prepared.append(frame_out)
    return prepared


def build_feature_cache(
    all_detections: list[list[dict]],
    annotated_frames: list[int],
) -> dict[int, dict[str, np.ndarray]]:
    """Extracts contiguous NumPy feature arrays for annotated frames for fast scoring."""
    cache = {}
    for idx in annotated_frames:
        dets = all_detections[idx] if idx < len(all_detections) else []
        if not dets:
            cache[idx] = {
                "hull_area": np.empty(0, dtype=np.float64),
                "bbox_area": np.empty(0, dtype=np.float64),
                "contact": np.empty(0, dtype=np.float64),
                "hull_circ": np.empty(0, dtype=np.float64),
                "peaks": np.empty(0, dtype=np.float64),
                "count": np.empty(0, dtype=np.float64),
            }
        else:
            cache[idx] = {
                "hull_area": np.array([d["hull_area"] for d in dets], dtype=np.float64),
                "bbox_area": np.array([d["bbox_area"] for d in dets], dtype=np.float64),
                "contact": np.array([d["contact"] for d in dets], dtype=np.float64),
                "hull_circ": np.array([d["hull_circ"] for d in dets], dtype=np.float64),
                "peaks": np.array([d["peaks"] for d in dets], dtype=np.float64),
                "count": np.array([d["count"] for d in dets], dtype=np.float64),
            }
    return cache


def compute_frame_confidences(feats: dict[str, np.ndarray], params: dict) -> np.ndarray:
    """Vectorized confidence calculation matching detect_cells_scored + refine_by_closeness."""
    if len(feats["hull_area"]) == 0:
        return np.empty(0, dtype=np.float64)

    s_hull = np.exp(-0.5 * ((feats["hull_area"] - params["mean_hull"]) / max(params["std_hull"], 1e-6)) ** 2)

    std_bbox = np.where(feats["bbox_area"] < params["mean_bbox"], params["std_bbox_lo"], params["std_bbox_hi"])
    s_bbox = np.exp(-0.5 * ((feats["bbox_area"] - params["mean_bbox"]) / np.maximum(std_bbox, 1e-6)) ** 2)

    s_contact = np.clip(
        (feats["contact"] - params["contact_low"]) / max(params["contact_high"] - params["contact_low"], 1e-6),
        0.0,
        1.0,
    )
    s_circ = np.clip(
        (feats["hull_circ"] - params["circ_low"]) / max(params["circ_high"] - params["circ_low"], 1e-6),
        0.0,
        1.0,
    )

    peak_raw = np.clip(np.exp(-params["peak_decay"] * (feats["peaks"] - 1.0)), 0.0, 1.0)
    s_peak = np.where(s_circ < params["circ_bypass"], peak_raw, 1.0)

    conf = (
        (np.maximum(s_hull, 1e-6) ** params["w_hull"])
        * (np.maximum(s_bbox, 1e-6) ** params["w_bbox"])
        * (np.maximum(s_contact, 1e-6) ** params["w_contact"])
        * (np.maximum(s_circ, 1e-6) ** params["w_circ"])
        * (np.maximum(s_peak, 1e-6) ** params["w_peak"])
    )

    conf *= np.minimum(1.0, np.exp(-params["close_decay"] * (feats["count"] - 1.0)))
    return conf


def score_detections(
    all_detections: list[list[dict]],
    params: dict,
    allowed_frames: set[int] | None = None,
) -> list[list[dict]]:
    """
    Rebuilds detection dicts with updated confidences.
    Pass allowed_frames=set(reference_points.keys()) when calling validate()
    so unannotated frames are not counted as False Positives.
    """
    scored_frames = []
    for frame_idx, dets in enumerate(all_detections):
        if allowed_frames is not None and frame_idx not in allowed_frames:
            scored_frames.append([])
            continue
        if not dets:
            scored_frames.append([])
            continue

        feats = {
            "hull_area": np.array([d["hull_area"] for d in dets], dtype=np.float64),
            "bbox_area": np.array([d["bbox_area"] for d in dets], dtype=np.float64),
            "contact": np.array([d["contact"] for d in dets], dtype=np.float64),
            "hull_circ": np.array([d["hull_circ"] for d in dets], dtype=np.float64),
            "peaks": np.array([d["peaks"] for d in dets], dtype=np.float64),
            "count": np.array([d["count"] for d in dets], dtype=np.float64),
        }
        confs = compute_frame_confidences(feats, params)

        frame_out = []
        for det, c in zip(dets, confs):
            d = det.copy()
            d["confidence"] = float(c)
            frame_out.append(d)
        scored_frames.append(frame_out)
    return scored_frames


def apply_threshold(scored_frames: list[list[dict]], threshold: float) -> list[list[dict]]:
    return [[d for d in frame if d["confidence"] >= threshold] for frame in scored_frames]


# ---------------------------------------------------------------------------
# 3. Metric, K-Fold Split, and Threshold Sweep Helpers
# ---------------------------------------------------------------------------
def _extract_counts_and_pr(metrics: dict) -> tuple[int, int, int, float, float]:
    lower = {k.lower(): v for k, v in metrics.items()}
    tp = int(lower.get("tp", 0))
    fp = int(lower.get("fp", 0))
    fn = int(lower.get("fn", 0))
    p = float(lower.get("precision", lower.get("p", 0.0)))
    r = float(lower.get("recall", lower.get("r", 0.0)))
    return tp, fp, fn, p, r


def _f_beta(precision: float, recall: float, beta: float = 1.0) -> float:
    denom = (beta ** 2) * precision + recall
    return 0.0 if denom == 0.0 else (1.0 + beta ** 2) * precision * recall / denom


def make_kfold_splits(
    annotated_frames: list[int],
    n_folds: int = 5,
    seed: int = 42,
) -> list[tuple[list[int], list[int]]]:
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(annotated_frames).tolist()
    k = min(n_folds, len(shuffled))
    folds = [shuffled[i::k] for i in range(k)]
    splits = []
    for i in range(k):
        val_f = sorted(folds[i])
        val_set = set(val_f)
        train_f = sorted(f for f in shuffled if f not in val_set)
        splits.append((train_f, val_f))
    return splits


def eval_subset_with_validate(
    all_detections: list[list[dict]],
    confs_by_frame: dict[int, np.ndarray],
    frame_subset: list[int],
    ref_points: dict[int, list],
    n_frames: int,
    threshold: float,
) -> dict:
    """Filters pre-scored confidences on frame_subset and scores via validate()."""
    filtered_per_frame: list[list[dict]] = [[] for _ in range(n_frames)]
    sub_ref: dict[int, list] = {}

    for idx in frame_subset:
        sub_ref[idx] = ref_points[idx]
        confs = confs_by_frame[idx]
        if len(confs) > 0:
            dets = all_detections[idx]
            keep = np.flatnonzero(confs >= threshold)
            filtered_per_frame[idx] = [dets[int(j)] for j in keep]

    _, totals = validate(filtered_per_frame, sub_ref, n_frames=n_frames)
    return totals


def find_best_threshold_on_frames(
    all_detections: list[list[dict]],
    confs_by_frame: dict[int, np.ndarray],
    train_frames: list[int],
    ref_points: dict[int, list],
    n_frames: int,
    beta: float = 1.0,
) -> tuple[float, float]:
    """Two-stage coarse-to-fine threshold sweep anchored around GT cell count."""
    train_confs = np.concatenate([confs_by_frame[i] for i in train_frames if len(confs_by_frame[i]) > 0])
    if len(train_confs) == 0:
        return 0.0, 0.5

    n_gt = sum(len(ref_points[i]) for i in train_frames)
    sorted_confs = np.sort(train_confs)[::-1]
    n_total = len(sorted_confs)

    k_min = min(n_total - 1, max(1, int(0.20 * n_gt)))
    k_max = min(n_total - 1, max(k_min + 1, int(3.50 * n_gt)))

    cache: dict[float, float] = {}

    def score_at_k(k_idx: int) -> float:
        th = float(sorted_confs[k_idx])
        if th not in cache:
            totals = eval_subset_with_validate(
                all_detections, confs_by_frame, train_frames, ref_points, n_frames, th
            )
            _, _, _, p, r = _extract_counts_and_pr(totals)
            cache[th] = _f_beta(p, r, beta=beta)
        return cache[th]

    coarse_ks = np.unique(np.linspace(k_min, k_max, num=28, dtype=int))
    best_k = int(coarse_ks[0])
    best_score = -1.0
    for k in coarse_ks:
        sc = score_at_k(int(k))
        if sc > best_score:
            best_score = sc
            best_k = int(k)

    step = max(1, (k_max - k_min) // 22)
    fine_ks = np.unique(np.linspace(max(k_min, best_k - step), min(k_max, best_k + step), num=14, dtype=int))
    for k in fine_ks:
        score_at_k(int(k))

    best_th = max(cache.keys(), key=lambda t: cache[t])
    return cache[best_th], best_th


# ---------------------------------------------------------------------------
# 4. Hyperparameter Optimization (weights strictly in [0.0, 1.0])
# ---------------------------------------------------------------------------
DEFAULT_PARAMS = {
    "mean_hull": 2000.0,
    "std_hull": 1200.0,
    "mean_bbox": 2700.0,
    "std_bbox_lo": 500.0,
    "std_bbox_hi": 1000.0,
    "contact_low": 0.35,
    "contact_high": 0.75,
    "circ_low": 0.35,
    "circ_high": 0.80,
    "circ_bypass": 0.92,
    "peak_decay": 0.22,
    "close_decay": 0.20,
    "w_hull": 0.1,
    "w_bbox": 0.1,
    "w_contact": 0.2,
    "w_circ": 0.6,
    "w_peak": 1.0,
}


def sample_params(rng: np.random.Generator, trial=None) -> dict:
    def uniform(name: str, low: float, high: float) -> float:
        if trial is not None:
            return trial.suggest_float(name, low, high)
        return float(rng.uniform(low, high))

    contact_low = uniform("contact_low", 0.05, 0.65)
    circ_low = uniform("circ_low", 0.05, 0.65)

    return {
        "mean_hull": uniform("mean_hull", 600.0, 4000.0),
        "std_hull": uniform("std_hull", 200.0, 2000.0),
        "mean_bbox": uniform("mean_bbox", 800.0, 5000.0),
        "std_bbox_lo": uniform("std_bbox_lo", 150.0, 1500.0),
        "std_bbox_hi": uniform("std_bbox_hi", 200.0, 2000.0),
        "contact_low": contact_low,
        "contact_high": uniform("contact_high", contact_low + 0.05, 0.98),
        "circ_low": circ_low,
        "circ_high": uniform("circ_high", circ_low + 0.05, 0.99),
        "circ_bypass": uniform("circ_bypass", 0.75, 0.99),
        "peak_decay": uniform("peak_decay", 0.05, 0.80),
        "close_decay": uniform("close_decay", 0.0, 0.60),
        # Strictly bounded in [0.0, 1.0]
        "w_hull": uniform("w_hull", 0.0, 1.0),
        "w_bbox": uniform("w_bbox", 0.0, 1.0),
        "w_contact": uniform("w_contact", 0.0, 1.0),
        "w_circ": uniform("w_circ", 0.0, 1.0),
        "w_peak": uniform("w_peak", 0.0, 1.0),
    }


def evaluate_cv(
    all_detections: list[list[dict]],
    feat_cache: dict[int, dict[str, np.ndarray]],
    splits: list[tuple[list[int], list[int]]],
    ref_points: dict[int, list],
    n_frames: int,
    params: dict,
    beta: float = 1.0,
) -> tuple[float, float, dict]:
    """Computes out-of-fold Precision, Recall, and F-beta across all annotated frames."""
    confs_by_frame = {idx: compute_frame_confidences(feats, params) for idx, feats in feat_cache.items()}

    oof_tp = 0
    oof_fp = 0
    oof_fn = 0
    fold_thresholds = []

    for train_f, val_f in splits:
        _, th = find_best_threshold_on_frames(
            all_detections, confs_by_frame, train_f, ref_points, n_frames, beta=beta
        )
        fold_thresholds.append(th)
        val_totals = eval_subset_with_validate(
            all_detections, confs_by_frame, val_f, ref_points, n_frames, th
        )
        tp, fp, fn, _, _ = _extract_counts_and_pr(val_totals)
        oof_tp += tp
        oof_fp += fp
        oof_fn += fn

    oof_p = oof_tp / max(oof_tp + oof_fp, 1)
    oof_r = oof_tp / max(oof_tp + oof_fn, 1)
    oof_f = _f_beta(oof_p, oof_r, beta=beta)
    median_th = float(np.median(fold_thresholds))

    oof_metrics = {
        "TP": oof_tp,
        "FP": oof_fp,
        "FN": oof_fn,
        "precision": oof_p,
        "recall": oof_r,
        f"F{beta:g}": oof_f,
    }
    return oof_f, median_th, oof_metrics


def run_optimization(
    all_detections: list[list[dict]],
    feat_cache: dict[int, dict[str, np.ndarray]],
    splits: list[tuple[list[int], list[int]]],
    ref_points: dict[int, list],
    n_frames: int,
    n_trials: int = 400,
    beta: float = 1.0,
    seed: int = 42,
) -> tuple[dict, float, dict]:
    rng = np.random.default_rng(seed)

    try:
        import optuna

        optuna.logging.set_verbosity(optuna.logging.WARNING)

        def objective(trial: optuna.Trial) -> float:
            params = sample_params(rng, trial=trial)
            oof_f, med_th, oof_metrics = evaluate_cv(
                all_detections, feat_cache, splits, ref_points, n_frames, params, beta=beta
            )
            trial.set_user_attr("median_threshold", med_th)
            trial.set_user_attr("oof_metrics", oof_metrics)
            return oof_f

        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
        study.enqueue_trial(DEFAULT_PARAMS)
        study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

        best_params = dict(study.best_params)
        best_th = float(study.best_trial.user_attrs["median_threshold"])
        best_oof = dict(study.best_trial.user_attrs["oof_metrics"])
        return best_params, best_th, best_oof

    except ImportError:
        print("Optuna not installed; running random search fallback (pip install optuna for TPE search).")
        best_score = -1.0
        best_params = dict(DEFAULT_PARAMS)
        best_th = 0.5
        best_oof = {}

        for i in range(n_trials):
            params = dict(DEFAULT_PARAMS) if i == 0 else sample_params(rng)
            oof_f, med_th, oof_metrics = evaluate_cv(
                all_detections, feat_cache, splits, ref_points, n_frames, params, beta=beta
            )
            if oof_f > best_score:
                best_score = oof_f
                best_params = params
                best_th = med_th
                best_oof = oof_metrics
                print(f"[Trial {i + 1}/{n_trials}] New best OOF F{beta:g}: {best_score:.4f} (thresh={med_th:.4f})")

        return best_params, best_th, best_oof


# ---------------------------------------------------------------------------
# 5. Main Execution
# ---------------------------------------------------------------------------
def main() -> None:
    with open(PKL_PATH, "rb") as f:
        raw_detections = pickle.load(f)

    all_detections = ensure_neighbor_counts(raw_detections)
    n_frames = max(len(all_detections), max(reference_points, default=-1) + 1)

    # Only frames present in reference_points (excluding frame 77) have ground truth
    annotated_frames = sorted(idx for idx in reference_points.keys() if idx != 77)
    annotated_set = set(annotated_frames)
    feat_cache = build_feature_cache(all_detections, annotated_frames)
    splits = make_kfold_splits(annotated_frames, n_folds=N_FOLDS, seed=RANDOM_SEED)

    # 1. Baseline check on annotated frames using DEFAULT_PARAMS
    base_oof_f, base_th, base_oof = evaluate_cv(
        all_detections, feat_cache, splits, reference_points, n_frames, DEFAULT_PARAMS, beta=F_BETA
    )
    print(f"Baseline OOF ({N_FOLDS}-fold CV, thresh={base_th:.5f}): {base_oof}")

    # 2. Run 5-fold cross-validated optimization
    best_params, best_threshold, best_oof = run_optimization(
        all_detections,
        feat_cache,
        splits,
        reference_points,
        n_frames=n_frames,
        n_trials=N_TRIALS,
        beta=F_BETA,
        seed=RANDOM_SEED,
    )

    # 3. Score all annotated frames directly via validate() (masking unannotated frames)
    annotated_scored = score_detections(all_detections, best_params, allowed_frames=annotated_set)
    annotated_filtered = apply_threshold(annotated_scored, best_threshold)
    _, annotated_totals = validate(annotated_filtered, reference_points, n_frames=n_frames)

    print("\n--- Optimization Complete ---")
    print(f"Optimal Threshold       : {best_threshold:.5f}")
    print(f"Out-of-Fold CV Metrics  : {best_oof}")
    print(f"All Annotated Frames    : {annotated_totals}")
    print("\nBest Parameters:")
    print(json.dumps(best_params, indent=2))

    # 4. Also produce full-stack detections (all frames, including unannotated) for tracking
    full_stack_scored = score_detections(all_detections, best_params, allowed_frames=None)
    full_stack_filtered = apply_threshold(full_stack_scored, best_threshold)
    total_stack_dets = sum(len(f) for f in full_stack_filtered)
    print(f"\nTotal detections across all {len(full_stack_filtered)} stack frames: {total_stack_dets}")

    payload = {
        "threshold": best_threshold,
        "params": best_params,
        "oof_cv_metrics": best_oof,
        "annotated_frames_metrics": annotated_totals,
    }
    with open(OUTPUT_PARAMS_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"Saved optimal parameters to: {OUTPUT_PARAMS_PATH}")


if __name__ == "__main__":
    main()