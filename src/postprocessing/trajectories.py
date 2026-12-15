
import numpy as np
from scipy.spatial.distance import cdist
import pickle
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import matplotlib.cm as cm
import cv2
from collections import defaultdict
import imageio.v2 as imageio
import os
from src.io import load_stack
from scipy.optimize import linear_sum_assignment
from pathlib import Path

def _get(cell, key):
    if isinstance(cell, dict):
        return cell[key]
    return getattr(cell, key)


def associer_lap(cells_t, cells_next, frame_gaps,
                 predicted=None,
                 max_distance=40,
                 alpha=0.9,
                 beta=0.1,
                 cost_unmatched=0.9,
                 gap_penalty=0.03):
   
    n, m = len(cells_t), len(cells_next)
    if n == 0 or m == 0:
        return []

    pos_last = np.array([_get(c, "centroid") for c in cells_t], dtype=float)
    pos_next = np.array([_get(c, "centroid") for c in cells_next], dtype=float)
    area_t = np.array([_get(c, "area") for c in cells_t], dtype=float)
    area_next = np.array([_get(c, "area") for c in cells_next], dtype=float)

    gaps = np.asarray(frame_gaps, dtype=float)[:, None]
    max_d = max_distance * gaps

    dist_last = cdist(pos_last, pos_next)
    pos_ref = pos_last if predicted is None else np.asarray(predicted, dtype=float)
    dist_ref = cdist(pos_ref, pos_next)

    spatial_cost = dist_ref / max_d
    area_cost = np.abs(area_t[:, None] - area_next[None, :]) / (
        area_t[:, None] + area_next[None, :]
    )

    C = alpha * spatial_cost + beta * area_cost + gap_penalty * (gaps - 1)

    BIG = 1e6
    C = np.where(dist_last > max_d, BIG, C)

    N = n + m
    M = np.full((N, N), BIG)
    M[:n, :m] = C                                   # trajectoire i -> cellule j
    M[np.arange(n), m + np.arange(n)] = cost_unmatched   # trajectoire i sans cellule
    M[n + np.arange(m), np.arange(m)] = cost_unmatched   # cellule j sans trajectoire
    M[n:, m:] = 0.0                                 # fantôme <-> fantôme

    rows, cols = linear_sum_assignment(M)

    return [(int(i), int(j)) for i, j in zip(rows, cols)
            if i < n and j < m and C[i, j] < BIG]


def predire_position(traj, t, n_vel, damping):
    """Dernière position + vitesse moyenne récente * écart de frames * damping."""
    pos = np.array(traj["positions"], dtype=float)
    frames = traj["frames"]
    last = pos[-1]
    if damping <= 0 or len(pos) < 2:
        return last

    k = min(n_vel, len(pos) - 1)
    dt = frames[-1] - frames[-1 - k]
    if dt <= 0:
        return last
    v = (pos[-1] - pos[-1 - k]) / dt         
    return last + damping * v * (t - frames[-1])


def full_trajectory(all_detections,
                    max_missing=2,
                    max_distance=40,
                    cost_unmatched=0.7,
                    velocity_damping=0.4,
                    n_vel=2):

    trajectories = []
    next_id = 0

    for i, cell in enumerate(all_detections[0]):
        trajectories.append({
            "id": next_id,
            "parent_id": None,
            "positions": [_get(cell, "centroid")],
            "frames": [0],
            "cells": [(0, i)]
        })
        next_id += 1

    for t in range(1, len(all_detections)):
        cells_next = all_detections[t]

        active = [tr for tr in trajectories
                  if t - tr["frames"][-1] <= max_missing + 1]

        candidate_cells = []
        frame_gaps = []
        predicted = []
        for tr in active:
            last_frame, last_index = tr["cells"][-1]
            candidate_cells.append(all_detections[last_frame][last_index])
            frame_gaps.append(t - last_frame)
            predicted.append(predire_position(tr, t, n_vel, velocity_damping))

        matches = associer_lap(
            candidate_cells, cells_next, frame_gaps,
            predicted=np.array(predicted) if predicted else None,
            max_distance=max_distance,
            cost_unmatched=cost_unmatched,
        )

        matched_cells = set()
        for i, j in matches:
            tr = active[i]
            tr["positions"].append(_get(cells_next[j], "centroid"))
            tr["frames"].append(t)
            tr["cells"].append((t, j))
            matched_cells.add(j)

        for j, cell in enumerate(cells_next):
            if j not in matched_cells:
                trajectories.append({
                    "id": next_id,
                    "parent_id": None,
                    "positions": [_get(cell, "centroid")],
                    "frames": [t],
                    "cells": [(t, j)]
                })
                next_id += 1

    return trajectories




def visualize_trajectories(stack, trajectories, min_length=5, output="trajectories.mp4", fps=10, line_width=2, cell_radius=3):
    trajectories = [traj for traj in trajectories if len(traj["frames"]) >= min_length]
    n = len(trajectories)
    colors = {}
    rng = np.random.default_rng(42)
    for traj in trajectories:
        color = rng.integers(50, 256, size=3)
        colors[traj["id"]] = tuple(map(int, color))

    events = defaultdict(list)
    for traj in trajectories:
        frames = traj["frames"]
        positions = np.array(traj["positions"], dtype=int)
        color = colors[traj["id"]]
        events[frames[0]].append(("point", positions[0], color, traj["id"]))
        for k in range(1, len(frames)):
            events[frames[k]].append(("segment", positions[k-1], positions[k], color))

    children_by_parent = defaultdict(list)
    for traj in trajectories:
        if traj.get("parent_id") is not None:
            children_by_parent[traj["parent_id"]].append(traj)

    height, width = stack[0].shape[:2]
    if stack.dtype != np.uint8:
        vmin, vmax = np.min(stack), np.max(stack)
        stack_8bit = np.clip((stack.astype(np.float32) - vmin) * (255.0 / (vmax - vmin)), 0, 255).astype(np.uint8) if vmax > vmin else np.zeros(stack.shape, dtype=np.uint8)
    else:
        stack_8bit = stack

    extension = os.path.splitext(output)[1].lower()
    is_folder = extension == ""
    is_gif = extension == ".gif"

    if is_folder:
        os.makedirs(output, exist_ok=True)
    elif is_gif:
        writer = imageio.get_writer(output, mode="I", fps=fps, loop=0)
    else:
        writer = cv2.VideoWriter(output, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

    try:
        for t in range(len(stack)):
            frame = stack_8bit[t]
            if frame.ndim == 2:
                frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)

            overlay = np.zeros((height, width, 3), dtype=np.uint8)

            for traj in trajectories:
                frames = np.array(traj["frames"])
                positions = np.array(traj["positions"], dtype=int)
                mask = frames <= t
                if not np.any(mask):
                    continue
                last_idx = np.where(mask)[0][-1]
                last_frame = frames[last_idx]
                if t - last_frame > 2:
                    continue
                visible_positions = positions[mask]
                color = colors[traj["id"]]
                for k in range(1, len(visible_positions)):
                    cv2.line(overlay, tuple(visible_positions[k-1]), tuple(visible_positions[k]), color, line_width, cv2.LINE_AA)
                for pos in visible_positions:
                    cv2.circle(overlay, tuple(pos), cell_radius, color, -1, cv2.LINE_AA)
                x, y = visible_positions[0]
                cv2.putText(overlay, str(traj["id"]), (x+5, y-5), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2, cv2.LINE_AA)

            result = cv2.addWeighted(frame, 1.0, overlay, 0.85, 0)
            cv2.putText(result, f"Frame {t}", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

            if is_folder:
                filename = os.path.join(output, f"frame_{t:04d}.png")
                cv2.imwrite(filename, result)
            elif is_gif:
                writer.append_data(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))
            else:
                writer.write(result)


    finally:
        if not is_folder:
            if is_gif:
                writer.close()
            else:
                writer.release()

    if is_folder:
        print(f"\nImages sauvegardées dans : {output}")
    else:
        print(f"\nVidéo sauvegardée : {output}")




if __name__ == "__main__":
    BASE = Path(__file__).resolve().parent
    tif_path   = BASE / "data" / "_1_MMStack_A1_1.ome.tif"
    stack = load_stack(tif_path, channel=0, n_channels=1)
    with open("results/A2_1_detections.pkl", "rb") as f:
        all_detections = pickle.load(f)["detections"]
    trajectories = full_trajectory(all_detections, max_missing=2)
    visualize_trajectories(
        stack,
        trajectories,
        min_length=20,
        output="trajectories",
        fps=1
    )
    





