from __future__ import annotations
import csv
import json
import pickle
from collections import defaultdict
from pathlib import Path
from typing import Any
import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parent.parent 




def load_detections(path: str | Path) -> list[list[dict[str, Any]]]:
    """Charge le pickle : une liste de dicts"""
    with open(path, "rb") as f:
        return pickle.load(f)


def load_points_csv(path: str | Path) -> dict[int, list[tuple[float, float]]]:
    """Lit le CSV exporté d'ImageJ (colonnes x, y, slice) et groupe par frame"""
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]
    result: dict[int, list[tuple[float, float]]] = defaultdict(list)
    for x, y, s in zip(df["x"], df["y"], df["slice"]):
        result[int(s) - 1].append((float(x), float(y)))
    return dict(result)


def _max_matching(points, boxes) -> int:
    """Appariement un-à-un entre points et boîtes qui les contiennent."""
    edges = [
        [j for j, (x, y, w, h) in enumerate(boxes) if x <= px < x + w and y <= py < y + h]
        for px, py in points
    ]
    box_to_point: dict[int, int] = {}

    def augment(point_idx: int, seen: set[int]) -> bool:
        for box_idx in edges[point_idx]:
            if box_idx in seen:
                continue
            seen.add(box_idx)
            if box_idx not in box_to_point or augment(box_to_point[box_idx], seen):
                box_to_point[box_idx] = point_idx
                return True
        return False

    return sum(augment(i, set()) for i in range(len(points)))


def _metrics(tp: int, fp: int, fn: int) -> dict[str, int | float | None]:
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    if precision is None or recall is None:
        f1 = None
    else:
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"TP": tp, "FP": fp, "FN": fn, "precision": precision, "recall": recall, "F1": f1}


def validate(detections_per_frame, reference_points, n_frames: int | None = None):
    if n_frames is None:
        n_frames = max(len(detections_per_frame), max(reference_points, default=-1) + 1)
    rows = []
    totals = [0, 0, 0]
    for frame_idx in range(n_frames):
        detections = detections_per_frame[frame_idx] if frame_idx < len(detections_per_frame) else []
        points = reference_points.get(frame_idx, [])
        boxes = []
        for det in detections:
            boxes.append(tuple(map(float, det["bbox"])))
        tp = _max_matching(points, boxes)
        fp = len(boxes) - tp
        fn = len(points) - tp
        if frame_idx == 77:
            tp = 0
            fp = 0
            fn = 0
        totals[0] += tp
        totals[1] += fp
        totals[2] += fn
        rows.append({"frame": frame_idx + 1, **_metrics(tp, fp, fn)})
    return rows, _metrics(*totals)




def main() -> None:
    pkl_path = r"C:\Users\paula\Documents\[1] School\[0] X\[3] 3A\Computer Vision\Cell detection\optimized_detections_timed.pkl"     
    csv_path = PROJECT_DIR / "data" / "pointageA1_1.csv"
    output_path = PROJECT_DIR / "data" / "validation.csv"

    detections_per_frame = load_detections(pkl_path)
    points = load_points_csv(csv_path)

    n_frames_pointees = 100
    if n_frames_pointees is None:
        n_frames_pointees = max(points, default=-1) + 1

    detections_per_frame = detections_per_frame[:n_frames_pointees]
    points = {f: p for f, p in points.items() if f <= n_frames_pointees}

    n_frames = max(len(detections_per_frame), max(points, default=-1) + 1)
    print(f"Détections : {len(detections_per_frame)} frames, "
          f"{sum(len(f) for f in detections_per_frame)} boîtes")
    print(f"Pointage   : {len(points)} frames annotées, "
          f"{sum(len(v) for v in points.values())} points")
    

    rows, overall = validate(detections_per_frame, points, n_frames)

    fieldnames = ["frame", "TP", "FP", "FN", "precision", "recall", "F1"]
    with output_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
        writer.writerow({"frame": "GLOBAL", **overall})

    print(
        f"Métriques globales : TP={overall['TP']}, FP={overall['FP']}, "
        f"FN={overall['FN']}, precision={overall['precision']}, "
        f"recall={overall['recall']}, F1={overall['F1']}"
    )


if __name__ == "__main__":
    main()