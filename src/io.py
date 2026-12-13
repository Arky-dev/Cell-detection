import numpy as np
import tifffile as tiff
import csv
import pickle

from config.config import PipelineConfig
from src.detection import Detection


def save_detections(path: str, frames: list[list[Detection]], cfg: PipelineConfig) -> None:
    """Pickle detections together with the exact config that produced them."""
    payload = {"config": cfg.to_dict(), "detections": frames}
    with open(path, "wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)


def load_detections(path: str) -> tuple[list[list[Detection]], PipelineConfig | None]:
    """Return (detections_per_frame, config). Also accepts old pickles that hold a bare list."""
    with open(path, "rb") as f:
        payload = pickle.load(f)
    if isinstance(payload, dict) and "detections" in payload:
        return payload["detections"], PipelineConfig.from_dict(payload["config"])
    return payload, None


def detections_to_csv(path: str, frames: list[list[Detection]]) -> None:
    """One row per detection: t, x, y, confidence, hull_area, interpolated. Handy for R / Excel / the biologists."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["t", "x", "y", "confidence", "hull_area", "interpolated"])
        for t, dets in enumerate(frames):
            for d in dets:
                w.writerow([t, f"{d.centroid[0]:.2f}", f"{d.centroid[1]:.2f}",
                            f"{d.confidence:.4f}", f"{d.hull_area:.1f}", int(d.interpolated)])


# def save_detections_mdf(mdf_path, frame_detections)



def load_stack(filepath, channel=0, n_channels=1):

    with tiff.TiffFile(filepath, is_ome=False, is_mmstack=False) as tif:
        pages = tif.pages[channel::n_channels]
        raw_stack = np.stack([p.asarray() for p in pages], axis=0)

    p_low, p_high = np.percentile(raw_stack[:, ::4, ::4], (1, 99.8))

    vals = np.arange(65536, dtype=np.float32)
    lut = np.clip((vals - p_low) / (p_high - p_low + 1e-8) * 255, 0, 255).astype(np.uint8)

    return lut[raw_stack]


def save_trajectories_mdf(trajectories, output_path):
    """Export trajectories to MTrackJ (.mdf) format."""
    with open(output_path, "w") as f:
        f.write("MTrackJ 1.2.0 Data File\n")
        f.write("Assembly 1\n")
        f.write("Cluster 1\n")

        for track_id, tr in enumerate(trajectories, start=1):
            frames = tr["frames"]
            positions = tr["positions"]

            f.write(f"Track {track_id}\n")

            for point_id, (frame, pos) in enumerate(zip(frames, positions), start=1):
                x, y = pos[:2]
                # ImageJ uses 1-based frame indexing
                t = frame + 1
                f.write(f"Point {point_id} {x} {y} 1 {t} 1\n")

        f.write("End of MTrackJ Data File\n")