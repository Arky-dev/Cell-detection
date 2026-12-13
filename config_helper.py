import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from scipy.signal import find_peaks
from scipy.stats import norm

from config.config import PipelineConfig
from src.detection import compute_backgrounds, detect_cells
from src.io import load_stack


def trunc_exp_pdf(x, lam, a, b):
    denom = -np.expm1(-lam * (b - a))
    return (lam * np.exp(-lam * (x - a))) / np.maximum(denom, 1e-12)


def trunc_norm_pdf(x, mu, sigma, a, b):
    z = norm.cdf((b - mu) / sigma) - norm.cdf((a - mu) / sigma)
    return norm.pdf(x, loc=mu, scale=sigma) / np.maximum(z, 1e-12)


def fit_exp_gaussian_mixture(
    areas,
    fit_max_area=6500.0,
    plot_max_area=10000.0,
    max_exp_scale=750.0,
    min_gaussian_weight=0.40,
    max_gaussian_weight=0.90,
    min_delta_bic=25.0,
    min_peak_valley_ratio=1.12,
):
    """
    Fits (1 - w)*TruncExp(lam) + w*TruncNorm(mu, sigma) with constraints to keep
    the negative exponential steep (1/lam <= max_exp_scale) and ensure a substantial
    proportion of mass is assigned to the Gaussian (w >= min_gaussian_weight).
    """
    all_x = np.asarray(areas, dtype=float)
    all_x = all_x[np.isfinite(all_x) & (all_x <= plot_max_area)]
    if len(all_x) < 10:
        return None

    a = float(np.min(all_x))
    b_fit = float(min(fit_max_area, plot_max_area))
    x = all_x[all_x <= b_fit]
    n = len(x)
    span = b_fit - a
    if n < 10 or span <= 0:
        return None

    lam_min = 1.0 / max_exp_scale

    # 1. Null model H0: Single truncated exponential
    def nll_h0(params):
        p = trunc_exp_pdf(x, params[0], a, b_fit)
        return -np.sum(np.log(np.maximum(p, 1e-300)))

    # Initialize lambda from the lower 35% of areas so the Gaussian doesn't bias it
    lower_tail = x[x <= np.quantile(x, 0.35)]
    lam0 = max(lam_min * 1.2, 1.0 / max(np.mean(lower_tail) - a, 1e-6))

    res0 = minimize(nll_h0, [lam0], bounds=[(lam_min, 10.0)], method="L-BFGS-B")
    bic_h0 = np.log(n) + 2.0 * res0.fun

    # 2. Alternative model H1: Steep truncated exponential + truncated Gaussian
    def nll_h1(params):
        w, lam, mu, sigma = params
        p = (1.0 - w) * trunc_exp_pdf(x, lam, a, b_fit) + w * trunc_norm_pdf(x, mu, sigma, a, b_fit)
        return -np.sum(np.log(np.maximum(p, 1e-300)))

    bounds_h1 = [
        (min_gaussian_weight, max_gaussian_weight),  # Force >= min_gaussian_weight in Gaussian
        (lam_min, 10.0),                             # Force steep exponential (1/lam <= max_exp_scale)
        (a + 0.15 * span, b_fit),                    # Gaussian mean mu
        (0.03 * span, 0.35 * span),                  # Gaussian std sigma
    ]

    upper_body = x[x > np.quantile(x, 0.40)]
    sigma0 = float(np.std(upper_body)) if len(upper_body) > 5 else 0.15 * span
    sigma0 = np.clip(sigma0, 0.04 * span, 0.30 * span)

    best_res1 = None
    for q in (0.50, 0.65, 0.75, 0.85):
        w_init = max(min_gaussian_weight + 0.05, 0.50)
        init = [w_init, lam0 * 1.3, np.quantile(x, q), sigma0]
        res = minimize(nll_h1, init, bounds=bounds_h1, method="L-BFGS-B")
        if best_res1 is None or res.fun < best_res1.fun:
            best_res1 = res

    bic_h1 = 4.0 * np.log(n) + 2.0 * best_res1.fun
    delta_bic = bic_h0 - bic_h1
    w, lam, mu, sigma = best_res1.x

    # Evaluate components across the full plotting domain [a, plot_max_area]
    grid = np.linspace(a, plot_max_area, 1000)
    exp_part = (1.0 - w) * trunc_exp_pdf(grid, lam, a, b_fit)
    norm_part = w * trunc_norm_pdf(grid, mu, sigma, a, b_fit)
    pdf_grid = exp_part + norm_part

    # 3. Evaluate confidence gates
    is_confident = (
        delta_bic >= min_delta_bic
        and (mu >= a + 1.5 / lam)
    )

    if is_confident:
        peaks, _ = find_peaks(pdf_grid)
        valleys, _ = find_peaks(-pdf_grid)
        if len(peaks) >= 2 and len(valleys) >= 1:
            second_peak_idx = peaks[1]
            prior_valleys = valleys[valleys < second_peak_idx]
            if len(prior_valleys) > 0:
                ratio = pdf_grid[second_peak_idx] / pdf_grid[prior_valleys[-1]]
                is_confident = bool(ratio >= min_peak_valley_ratio)
            else:
                is_confident = False
        else:
            is_confident = False

    return {
        "gaussian_mu": float(mu),
        "gaussian_sigma": float(sigma),
        "gaussian_weight": float(w),
        "exp_scale": float(1.0 / lam),
        "n_fit": n,
        "is_confident": is_confident,
        "params": (float(w), float(lam), float(mu), float(sigma), a, b_fit),
        "grid": grid,
        "pdf": pdf_grid,
        "exp_part": exp_part,
        "norm_part": norm_part,
    }


def show_size_histogram(
    stack,
    backgrounds,
    cfg,
    max_area=10000.0,
    fit_max_area=6500.0,
    max_exp_scale=750.0,
    min_gaussian_weight=0.40,
):
    detections = []
    for t in range(20):
        dets = detect_cells(stack[t], backgrounds[t], cfg, return_stages=False)
        detections.extend(dets)

    areas = np.array([d["hull_area"] for d in detections if d["hull_area"] <= max_area])
    fit = fit_exp_gaussian_mixture(
        areas,
        fit_max_area=fit_max_area,
        plot_max_area=max_area,
        max_exp_scale=max_exp_scale,
        min_gaussian_weight=min_gaussian_weight,
    )

    if fit is None:
        return None, None

    mu = fit["gaussian_mu"]
    sigma = fit["gaussian_sigma"]
    w = fit["gaussian_weight"]
    tau = fit["exp_scale"]
    is_confident = fit["is_confident"]
    _, _, _, _, a, _ = fit["params"]

    fig, ax = plt.subplots(figsize=(10, 6))
    _, bin_edges, _ = ax.hist(
        areas, bins=40, alpha=0.45, color="steelblue", label="Raw detections"
    )

    # Scale probability density (normalized on [a, fit_max_area]) to bin counts
    bin_width = bin_edges[1] - bin_edges[0]
    scale = fit["n_fit"] * bin_width
    grid = fit["grid"]

    ax.plot(grid, scale * fit["pdf"], "k-", lw=2, label="Fitted sum (Exp + Gaussian)")
    ax.plot(
        grid,
        scale * fit["exp_part"],
        "b--",
        lw=1.6,
        label=f"Decreasing exponential (weight={1-w:.2f}, τ={tau:.0f})",
    )
    ax.plot(
        grid,
        scale * fit["norm_part"],
        color="darkorange",
        ls="--",
        lw=1.8,
        label=f"Gaussian component (weight={w:.2f})",
    )

    ax.axvline(
        mu,
        color="crimson" if is_confident else "gray",
        ls="-" if is_confident else "-.",
        lw=2,
        label=f"Gaussian peak μ = {mu:.1f} (σ = {sigma:.1f})",
    )
    ax.axvspan(
        max(a, mu - sigma),
        min(max_area, mu + sigma),
        color="darkorange",
        alpha=0.12,
        label="Gaussian ±1σ",
    )

    status = "Confident second peak" if is_confident else "Low-confidence / shoulder fit"
    ax.set_title(f"BBox Area Fit ({status}) — μ = {mu:.1f}, σ = {sigma:.1f}")
    ax.set_xlabel("bbox_area")
    ax.set_ylabel("Count")
    ax.legend()
    plt.tight_layout()
    plt.show()

    return mu, sigma


if __name__ == "__main__":
    tif_path = r"C:\Users\paula\Documents\[1] School\[0] X\[3] 3A\Computer Vision\data\_1_MMStack_A4_1.ome.tif"

    cfg = PipelineConfig()
    cfg.spatial.keep_threshold = 0.4319865828347951

    stack = load_stack(tif_path, channel=0, n_channels=1)
    backgrounds = compute_backgrounds(stack)

    gaussian_peak, gaussian_std = show_size_histogram(
        stack,
        backgrounds,
        cfg,
        max_exp_scale=750.0,       # Decrease (e.g. 550.0) to make the exponential steeper
        min_gaussian_weight=0.40,  # Increase (e.g. 0.50) to put more mass in the Gaussian
    )
    print(f"Gaussian peak (mu): {gaussian_peak}, std (sigma): {gaussian_std}")