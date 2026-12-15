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
    _W["stack"] = np.load(stack_path, mmap_mode="r")   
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
              track_output=None, track_fps=1, base_name_traj="trajectories.mp4",
              stats=True):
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
        tracking_dir = os.path.dirname(os.path.abspath(out_prefix))
        os.makedirs(tracking_dir, exist_ok=True)

        mdf_path = os.path.join(
            tracking_dir,
            f"{Path(tif_path).stem}_trajectories.mdf"
        )

        save_trajectories_mdf(long_trajectories, mdf_path)
        print(f"MTrackJ file saved: {mdf_path}")

    if stats:
        print_stats(raw, clean, trajectories, min_length=min_length)

    return stack, raw, clean, trajectories



def print_stats(raw, clean, trajectories=None, min_length=20):
    """Affiche un résumé statistique de la détection et du tracking."""
    n_frames = len(clean)
    per_frame = np.array([len(f) for f in clean])
    per_frame_raw = np.array([len(f) for f in raw])
    n_total = int(per_frame.sum())
    n_raw = int(per_frame_raw.sum())
    n_bridged = sum(d.interpolated for f in clean for d in f)

    print("\n" + "=" * 50)
    print("STATISTIQUES")
    print("=" * 50)

    # --- Détection ---
    print("[Détection]")
    print(f"  Frames                         : {n_frames}")
    print(f"  Cellules/frame (moy ± écart)   : {per_frame.mean():.1f} ± {per_frame.std():.1f}")
    print(f"  Cellules/frame (min / médiane / max) : "
          f"{per_frame.min()} / {np.median(per_frame):.0f} / {per_frame.max()}")
    print(f"  Frames sans aucune détection   : {int((per_frame == 0).sum())}")
    print(f"  Détections brutes -> finales   : {n_raw} -> {n_total} "
          f"({100 * n_total / max(n_raw, 1):.1f} % conservées)")
    print(f"  Détections interpolées (bridged): {n_bridged} "
          f"({100 * n_bridged / max(n_total, 1):.1f} %)")

    # --- Tracking ---
    if trajectories is None:
        print("=" * 50)
        return

    lengths = np.array([len(tr["frames"]) for tr in trajectories])
    long_trs = [tr for tr in trajectories if len(tr["frames"]) >= min_length]
    long_len = np.array([len(tr["frames"]) for tr in long_trs])

    print(f"[Tracking] (longue = au moins {min_length} frames)")
    print(f"  Trajectoires totales           : {len(trajectories)}")
    print(f"  Trajectoires longues           : {len(long_trs)} "
          f"({100 * len(long_trs) / max(len(trajectories), 1):.1f} %)")
    if len(trajectories):
        print(f"  Longueur moyenne (toutes)      : {lengths.mean():.1f} frames")
    if len(long_trs):
        print(f"  Longueur moyenne (longues)     : {long_len.mean():.1f} ± {long_len.std():.1f} frames")
        print(f"  Longueur min / médiane / max   : "
              f"{long_len.min()} / {np.median(long_len):.0f} / {long_len.max()}")
        print(f"  Longues couvrant toute la vidéo: {int((long_len >= n_frames).sum())}")

        gaps = [(max(tr["frames"]) - min(tr["frames"]) + 1) - len(tr["frames"]) for tr in long_trs]
        print(f"  Trous moyens par longue traj.  : {np.mean(gaps):.2f} frames")

        n_in_long = int(long_len.sum())
        print(f"  Détections dans une longue traj.: {n_in_long}/{n_total} "
              f"({100 * n_in_long / max(n_total, 1):.1f} %)")
        print(f"  Longues trajectoires actives/frame (moy): {n_in_long / max(n_frames, 1):.1f}")
    print("=" * 50)



if __name__ == "__main__":

    BASE = Path(__file__).resolve().parent
    TIF_PATH   = BASE / "data" / "_1_MMStack_A1_1.ome.tif"
    OUT_PREFIX = str(BASE / "results" / "A1_1")

    cfg = PipelineConfig()

    PREVIEW_FRAME = 80
    N_WORKERS = None # None ça met à nombre de coeurs -1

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
        base_name_traj = "trajectories", 
        stats = True
    )
