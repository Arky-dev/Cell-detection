# Cell tracker

This project is a classical computer-vision pipeline that detects cells in time-lapse microscopy stacks and reconstructs their trajectories. 
It is developed for the BIOC biology labs at École Polytechnique, to replace the manual pointing of cells frame by frame.

**Authors:** Paul Avérous, Nadège Sigaud  
**Input:** a TIF stack (e.g. 144 frames of 2048 × 2048)  
**Output:** trajectories as `(x, y, t)` lists (importable in ImageJ)

See the report (`rapport_CV.pdf`) for the method, the validation protocol and the results.

## Pipeline

1. **Preprocessing:** median background subtraction, smoothed gradient (Gaussian + Scharr).
2. **Detection:** local Otsu binarization with a vote between tilings, morphology (closing, hole filling, opening), contours.
3. **Scoring:** shape features (hull contact, hull circularity, areas), peak count (LoG), combined in a confidence score.
4. **Refinement:** spatial (penalty for many neighbours) and temporal (support neighboring frames).
5. **Post-processing:** linking of detections across frames.

## Project structure

| File | Role |
|---|---|
| `config/config.py` | All parameters, grouped in dataclasses (`seg`, `scoring`, `spatial`, `temporal`) |
| `preprocessing/segmentation.py` | local binarization (`binarize_glissante`) |
| `preprocessing/features.py` | Hull contact, circularity, SNR calculations |
| `preprocessing/peaks.py` | LoG peak counting (detection of merged cells) |
| `detection.py` | Detection and evaluation of cells |
| `refinement.py` | Spatial and temporal refinement |
| `io.py` | Save/load detections (pickle) and load image stack |
| `visualization/visualization.py` | Interactive plots (Generated bu AI) |
| `pipeline.py` | Runs the whole detection pipeline on one stack |

## Requirements

Python 3.10 or later, and:

```
numpy  scipy  opencv-python  matplotlib  pandas  tqdm, tifffile
```

## Usage

To run the pipeline on a stack of images, just modify the path in `pipeline.py`. Note that this will use the default configuration.
To use a custom configuration (and adapt the program to different cell sizes), you can use `config-helper` to find a good approximation of the spread on the size of cells.

## Configuration

Every parameter you would want to adapt is in `config.py`. To change them, just edit the parameters in `config/config.py`.
You can also load parameters from a `json` file.

Parameters that depend on the cell size or the zoom level, and so should be adapted to each stack:

- `seg.min_contour_area` (pixels)
- `scoring.hull_gauss` and `scoring.bbox_gauss` (mean and standard deviation of the cell size, estimaed using `config-helper`)
- `temporal.max_step_dist` (maximal displacement of a cell between two frames, in pixels)

Note : `scoring.hull_gauss` and `scoring.bbox_gauss` are the most important.

## Notes

- Frame numbers in the output files start at 1 (ImageJ convention); in the code, frames start at 0.
- A full stack of 144 frames of 2048 × 2048 pixels takes about 1.1 GB of RAM - it might take some time to load.
- `N_WORKERS` in `run_pipeline.py` runs the per-frame detection in parallel (`None` uses all cores but one, `1` is sequential).
- The detections pickles contain `Detection` objects, so load them from the project folder (or with it on your `PYTHONPATH`).
