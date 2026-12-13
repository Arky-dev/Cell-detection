import json
from dataclasses import dataclass, field, asdict

DEFAULT_EXPONENTS = {
    "hull_area": 0.50315885094502,
    "bbox_area": 0.09005503778215973,
    "contact": 0.6662171653053798,
    "circ": 0.8656870353545201,
    "peaks": 0.1414312880258628,
    "edge": 0.0,
    "snr": 0.0,
}


@dataclass
class SegmentationConfig:
    min_contour_area: float = 150.0 


@dataclass
class ScoringConfig:
    hull_gauss: tuple = (3093.0, 1204.0) # A1_1
    # hull_gauss: tuple = (1800.0, 700.0) # A2_1
    # hull_gauss: tuple = (2100.0, 1100.0) # A3_1
    # hull_gauss: tuple = (2600.0, 1000.0) # A4_1
    bbox_gauss: tuple = (3841.0, 1069.0, 621.0) # A1_1
    # bbox_gauss: tuple = (2200, 1000) # A2_1
    # bbox_gauss: tuple = (2750, 1100) # A3_1
    # bbox_gauss: tuple = (2900, 800) # A4_1
    contact_range: tuple = (0.5140275728830904, 0.7931280860290733)
    circ_range: tuple = (0.5603371661520448, 0.9029088891712335)
    edge_range: tuple = (0.15, 0.55)
    snr_range: tuple = (2.0, 8.0)
    touch_tol: float = 2.0
    log_sigma: float = 4.0
    peak_decay: float = 0.5404798600376985
    peak_circ_thresh: float = 0.8261089588500332
    exponents: dict = field(default_factory=lambda: DEFAULT_EXPONENTS)
    score_floor: float = 0.0
    low_conf_thresh: float = 0.0



@dataclass
class SpatialConfig:
    k_decay: float = 0.14
    min_neighbor_bbox_area: float = 300.0
    max_neighbor_bbox_area: float = 50000.0
    keep_threshold: float = 0.12


@dataclass
class TemporalConfig:
    window: int = 2
    high_conf_thresh: float = 0.48
    min_rescue_raw: float = 0.12
    max_step_dist: float = 45.0
    spatial_sigma: float = 35.0
    area_rel_sigma: float = 0.60
    time_decay: float = 0.94
    one_sided_factor: float = 0.92
    fill_gaps: bool = True
    gap_area_rel_max: float = 0.55
    bridge_dedup_dist: float = 15.0   # NEW: skip a bridged detection if a kept one is this close
    two_sided_below: float = 0.0      # NEW: raw conf below this needs support on BOTH sides (try 0.25)
    max_boost: float | None = None    # NEW: cap temporal rescue at raw + max_boost (try 0.25)


@dataclass
class PipelineConfig:
    seg: SegmentationConfig = field(default_factory=SegmentationConfig)
    scoring: ScoringConfig = field(default_factory=ScoringConfig)
    spatial: SpatialConfig = field(default_factory=SpatialConfig)
    temporal: TemporalConfig = field(default_factory=TemporalConfig)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "PipelineConfig":
        return cls(
            seg=SegmentationConfig(**d.get("seg", {})),
            scoring=ScoringConfig(**d.get("scoring", {})),
            spatial=SpatialConfig(**d.get("spatial", {})),
            temporal=TemporalConfig(**d.get("temporal", {})),
        )

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path: str) -> "PipelineConfig":
        with open(path, "r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))