"""Robust PSF width measurement from a single image."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


FloatArray = NDArray[np.floating]


@dataclass(frozen=True)
class SourceMeasurement:
    y: float
    x: float
    width: float
    flux: float


@dataclass(frozen=True)
class ImageMeasurement:
    width: float
    n_sources: int
    per_source_widths: NDArray[np.float64]


def robust_background(image: FloatArray) -> tuple[float, float]:
    """Estimate background level and noise sigma robustly."""
    finite = np.asarray(image[np.isfinite(image)], dtype=np.float64)
    if finite.size == 0:
        return 0.0, 1.0
    median = float(np.median(finite))
    mad = float(np.median(np.abs(finite - median)))
    sigma = 1.4826 * mad
    if not np.isfinite(sigma) or sigma <= 0:
        sigma = max(float(np.std(finite)), 1.0)
    return median, sigma


def _local_maxima_mask(image: FloatArray) -> NDArray[np.bool_]:
    """Return mask of strict 8-neighborhood local maxima."""
    core = image[1:-1, 1:-1]
    return (
        (core > image[:-2, 1:-1])
        & (core > image[2:, 1:-1])
        & (core > image[1:-1, :-2])
        & (core > image[1:-1, 2:])
        & (core > image[:-2, :-2])
        & (core > image[:-2, 2:])
        & (core > image[2:, :-2])
        & (core > image[2:, 2:])
    )


def detect_sources(
    image: FloatArray,
    *,
    max_sources: int = 200,
    nsigma: float = 8.0,
    min_sep: int = 10,
) -> NDArray[np.int64]:
    """Detect bright isolated local maxima."""
    bg, sigma = robust_background(image)
    core = image[1:-1, 1:-1]
    local_max = _local_maxima_mask(image)
    percentile_cut = float(np.percentile(core, 99.9))
    threshold = max(bg + nsigma * sigma, percentile_cut)
    ys, xs = np.where(local_max & (core > threshold))
    if ys.size == 0:
        return np.empty((0, 2), dtype=np.int64)
    ys = ys + 1
    xs = xs + 1

    peak_values = image[ys, xs]
    order = np.argsort(peak_values)[::-1]
    selected: list[tuple[int, int]] = []
    min_sep_sq = float(min_sep * min_sep)
    for idx in order:
        y = int(ys[idx])
        x = int(xs[idx])
        keep = True
        for sy, sx in selected:
            dy = y - sy
            dx = x - sx
            if dy * dy + dx * dx < min_sep_sq:
                keep = False
                break
        if keep:
            selected.append((y, x))
            if len(selected) >= max_sources:
                break
    return np.asarray(selected, dtype=np.int64)


def _stamp_background(stamp: FloatArray) -> float:
    """Background from stamp perimeter."""
    h, w = stamp.shape
    border = np.concatenate(
        [
            stamp[0, :],
            stamp[h - 1, :],
            stamp[1 : h - 1, 0],
            stamp[1 : h - 1, w - 1],
        ]
    )
    return float(np.median(border))


def _radius_at_fraction(radii: FloatArray, flux: FloatArray, fraction: float) -> float:
    total = float(np.sum(flux))
    if total <= 0:
        return float("nan")
    order = np.argsort(radii)
    r = radii[order]
    f = flux[order]
    cdf = np.cumsum(f)
    target = fraction * total
    idx = int(np.searchsorted(cdf, target))
    if idx <= 0:
        return float(r[0])
    if idx >= r.size:
        return float(r[-1])
    r0, r1 = float(r[idx - 1]), float(r[idx])
    c0, c1 = float(cdf[idx - 1]), float(cdf[idx])
    if c1 <= c0:
        return r1
    t = (target - c0) / (c1 - c0)
    return r0 + t * (r1 - r0)


def measure_source_width(
    image: FloatArray,
    y: int,
    x: int,
    *,
    stamp_radius: int = 48,
    aperture_radius: int = 10,
) -> SourceMeasurement | None:
    """Measure source width as 2*r50 in pixels."""
    y0 = max(0, y - stamp_radius)
    y1 = min(image.shape[0], y + stamp_radius + 1)
    x0 = max(0, x - stamp_radius)
    x1 = min(image.shape[1], x + stamp_radius + 1)
    stamp = np.asarray(image[y0:y1, x0:x1], dtype=np.float64)
    if stamp.size == 0:
        return None

    yy, xx = np.indices(stamp.shape, dtype=np.float64)

    def run_pass(center_y: float, center_x: float, aper: float) -> tuple[float, float, float, float] | None:
        center_r = np.sqrt((yy - center_y) ** 2 + (xx - center_x) ** 2)
        aperture = center_r <= aper
        annulus = (center_r >= 0.75 * aper) & (center_r <= aper)
        local_bg = float(np.median(stamp[annulus])) if np.any(annulus) else _stamp_background(stamp)

        signal = stamp - local_bg
        signal = np.where(aperture & (signal > 0), signal, 0.0)
        total_flux = float(np.sum(signal))
        if not np.isfinite(total_flux) or total_flux <= 0:
            return None

        cy = float(np.sum(yy * signal) / total_flux)
        cx = float(np.sum(xx * signal) / total_flux)
        radii = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
        fit_mask = radii <= aper
        r50 = _radius_at_fraction(radii[fit_mask].ravel(), signal[fit_mask].ravel(), 0.5)
        if not np.isfinite(r50):
            return None
        return cy, cx, r50, total_flux

    seed_y = float(y - y0)
    seed_x = float(x - x0)
    first = run_pass(seed_y, seed_x, float(aperture_radius))
    if first is None:
        return None
    cy, cx, r50, total_flux = first

    if r50 > 0.35 * aperture_radius and aperture_radius < stamp_radius - 4:
        bigger_ap = float(min(stamp_radius - 4, max(aperture_radius * 2, int(2.8 * r50 + 4))))
        second = run_pass(cy, cx, bigger_ap)
        if second is not None:
            cy, cx, r50, total_flux = second

    width = 2.0 * r50
    return SourceMeasurement(y=y0 + cy, x=x0 + cx, width=width, flux=total_flux)


def measure_image_width(
    image: FloatArray,
    *,
    max_sources: int = 120,
    nsigma: float = 8.0,
    stamp_radius: int = 48,
) -> ImageMeasurement:
    """
    Measure robust image-level PSF width scalar.

    Width is defined as 2*r50 (pixels), where r50 is the radius containing
    50% of source flux after local background subtraction.
    """
    sources = detect_sources(image, max_sources=max_sources, nsigma=nsigma)
    widths: list[float] = []
    for y, x in sources:
        result = measure_source_width(image, int(y), int(x), stamp_radius=stamp_radius)
        if result is not None and np.isfinite(result.width):
            widths.append(result.width)

    if not widths:
        return ImageMeasurement(width=float("nan"), n_sources=0, per_source_widths=np.array([]))

    widths_array = np.asarray(widths, dtype=np.float64)
    median = float(np.median(widths_array))
    mad = float(np.median(np.abs(widths_array - median)))
    if mad > 0:
        inlier = np.abs(widths_array - median) <= 3.5 * 1.4826 * mad
        robust = widths_array[inlier]
        if robust.size > 5:
            widths_array = robust

    return ImageMeasurement(
        width=float(np.median(widths_array)),
        n_sources=int(widths_array.size),
        per_source_widths=widths_array,
    )
