import os
import pickle
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2
import numpy as np

import tqdm

from config.config import PipelineConfig
from src.detection import compute_backgrounds, detect_cells
from src.io import detections_to_csv, save_detections, load_stack, save_trajectories_mdf
from src.postprocessing.rafinement import raf_proximite, refine_temporal
from src.visualization.visualization import visualize_detections, visualize_refinement_on_frame
from src.postprocessing.trajectories import full_trajectory, visualize_trajectories  


_W: dict = {}   # NE PAS TOUCHER


def _init_worker(stack_path, bg_path, bg_index, cfg):
    cv2.setNumThreads(1)   # avoid N workers x M OpenCV threads fighting for the CPU
    _W["stack"] = np.load(stack_path, mmap_mode="r")   # memory-mapped: shared via the OS cache, not copied
    _W["bg"] = np.load(bg_path, mmap_mode="r")
    _W["bg_index"] = bg_index
    _W["cfg"] = cfg


def _process_frame(t: int):
    cfg = _W["cfg"]
    frame = np.array(_W["stack"][t])
    background = np.array(_W["bg"][_W["bg_index"][t]], dtype=np.float32)
    return raf_proximite(detect_cells(frame, background, cfg), cfg.spatial)


def run(stack, cfg: PipelineConfig, n_workers: int | None = 1):
    """Return (raw_per_frame, clean_per_frame).

    n_workers = 1    -> sequential (easiest to debug)
    n_workers = None -> all CPU cores minus one
    """
    backgrounds = compute_backgrounds(stack)

    if n_workers is None:
        n_workers = max(1, (os.cpu_count() or 2) - 1)

    if n_workers == 1:
        raw = [
            raf_proximite(detect_cells(frame, bg, cfg), cfg.spatial)
            for frame, bg in zip(tqdm.tqdm(stack, desc="detect"), backgrounds)
        ]
    else:
        # backgrounds are shared objects when global/rolling: store each distinct one once
        uniq, bg_index, seen = [], [], {}
        for b in backgrounds:
            if id(b) not in seen:
                seen[id(b)] = len(uniq)
                uniq.append(b)
            bg_index.append(seen[id(b)])

        with tempfile.TemporaryDirectory() as tmp:
            stack_path = os.path.join(tmp, "stack.npy")
            bg_path = os.path.join(tmp, "bg.npy")
            np.save(stack_path, np.asarray(stack))
            np.save(bg_path, np.stack(uniq).astype(np.float32))

            with ProcessPoolExecutor(
                max_workers=n_workers,
                initializer=_init_worker,
                initargs=(stack_path, bg_path, bg_index, cfg),
            ) as ex:
                raw = list(tqdm.tqdm(ex.map(_process_frame, range(len(stack)), chunksize=1),
                                     total=len(stack), desc=f"detect x{n_workers}"))

    clean = refine_temporal(raw, cfg.temporal)
    return raw, clean


def run_tracking(detections, track_kwargs=None):
    return full_trajectory(detections, **(track_kwargs or {}))


def run_video(tif_path, out_prefix, cfg: PipelineConfig | None = None,
              channel=0, n_channels=1, preview_frame=None, n_workers=1,
              track=True, track_kwargs=None,
              visualize_tracks=True, min_length=20,
              track_output=None, track_fps=1, base_name_traj = "trajectories.mp4"):
    cfg = cfg or PipelineConfig()
    os.makedirs(os.path.dirname(os.path.abspath(out_prefix)), exist_ok=True)

    stack = load_stack(str(tif_path), channel=channel, n_channels=n_channels)
    raw, clean = run(stack, cfg, n_workers)

    det_pkl = f"{out_prefix}_detections.pkl"
    save_detections(det_pkl, clean, cfg)
    detections_to_csv(f"{out_prefix}_detections.csv", clean)
    cfg.save(f"{out_prefix}_config.json")

    n_total = sum(len(f) for f in clean)
    n_bridged = sum(d.interpolated for f in clean for d in f)
    print(f"{len(clean)} frames, {n_total} detections ({n_bridged} bridged), "
          f"{n_total / max(len(clean), 1):.1f} per frame")

    if preview_frame is not None:
        t = preview_frame
        visualize_refinement_on_frame(stack[t], raw[t], clean[t], cfg.temporal.high_conf_thresh,
                                      title=f"Frame {t}")
        visualize_detections(stack[t], clean[t], title=f"Final detections, frame {t}")

    trajectories = None
    if track:
        trajectories = run_tracking(clean, track_kwargs)   

        with open(f"{out_prefix}_trajectories.pkl", "wb") as f:
            pickle.dump({"trajectories": trajectories, "track_kwargs": track_kwargs}, f)

        n_long = sum(len(tr["frames"]) >= min_length for tr in trajectories)
        long_trajectories = [traj for traj in trajectories if len(traj["frames"]) >= min_length]
        print(f"{len(trajectories)} trajectoires ({n_long} d'au moins {min_length} frames)")

        if visualize_tracks:
            visualize_trajectories(
                stack,
                trajectories,
                min_length=min_length,
                output=track_output or f"{out_prefix}_{base_name_traj}",   # sans extension = dossier d'images
                fps=track_fps,
            )

            # Export for ImageJ / MTrackJ
        tracking_dir = os.path.join(
            os.path.dirname(os.path.abspath(tif_path)),
            "Cell_tracking_results"
        )
        os.makedirs(tracking_dir, exist_ok=True)

        mdf_path = os.path.join(
            tracking_dir,
            f"{Path(tif_path).stem}_trajectories.mdf"
        )

        save_trajectories_mdf(long_trajectories, mdf_path)
        print(f"MTrackJ file saved: {mdf_path}")

    return stack, raw, clean, trajectories



if __name__ == "__main__":

    BASE = Path(__file__).resolve().parent.parent
    TIF_PATH   = BASE / "data" / "_1_MMStack_A1_1.ome.tif"
    OUT_PREFIX = str(BASE / "Cell detection" / "results" / "A1_1")

    cfg = PipelineConfig()
    # cfg = PipelineConfig.load(r"small_cells.json")   # or load a JSON config
    # cfg.spatial.keep_threshold = 0.43                # old behaviour (disables most temporal rescue)
    # cfg.temporal.high_conf_thresh = 0.2              # use this before validate.py's sweep

    PREVIEW_FRAME = 80
    N_WORKERS = 2 # None ça met à nombre de coeurs -1

    TRACK_KWARGS = dict(
        max_missing=2,
        max_distance=40,
        cost_unmatched=0.9,
        velocity_damping=0.4,
        n_vel=3,
    )

    stack, raw, clean, trajectories = run_video(
        TIF_PATH, OUT_PREFIX, cfg,
        preview_frame=PREVIEW_FRAME,
        n_workers=N_WORKERS,
        track=True,
        track_kwargs=TRACK_KWARGS,
        visualize_tracks=True,
        min_length=20,
        track_fps=1,
        base_name_traj = "trajectories"
    )