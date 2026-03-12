"""Empirical PSF model extraction alternatives."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .measure import detect_sources, measure_source_width


@dataclass(frozen=True)
class EmpiricalPSFModel:
    model: NDArray[np.float64]
    width_px: float
    n_stamps: int
    ring_ratio: float


@dataclass(frozen=True)
class PSFModelSet:
    median_peak: EmpiricalPSFModel
    trimmed_flux: EmpiricalPSFModel
    phasecorr_peak: EmpiricalPSFModel


def _shift_no_wrap(image: NDArray[np.float64], dy: int, dx: int) -> NDArray[np.float64]:
    out = np.roll(np.roll(image, dy, axis=0), dx, axis=1)
    if dy > 0:
        out[:dy, :] = 0
    elif dy < 0:
        out[dy:, :] = 0
    if dx > 0:
        out[:, :dx] = 0
    elif dx < 0:
        out[:, dx:] = 0
    return out


def _radius_at_fraction(radii: NDArray[np.float64], flux: NDArray[np.float64], fraction: float) -> float:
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


def _measure_width(model: NDArray[np.float64]) -> float:
    h, w = model.shape
    cy = (h - 1) / 2.0
    cx = (w - 1) / 2.0
    yy, xx = np.indices(model.shape, dtype=np.float64)
    r = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    r50 = _radius_at_fraction(r.ravel(), model.ravel(), 0.5)
    return 2.0 * r50 if np.isfinite(r50) else float("nan")


def _ring_ratio(model: NDArray[np.float64]) -> float:
    h, w = model.shape
    cy = h // 2
    cx = w // 2
    center = float(model[cy, cx])
    yy, xx = np.indices(model.shape, dtype=np.float64)
    r = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    ring = float(np.max(model[(r >= 5.0) & (r <= 16.0)]))
    return ring / (center + 1e-9)


def _finalize_model(stack: NDArray[np.float64], n_stamps: int) -> EmpiricalPSFModel:
    stack = np.where(stack > 0, stack, 0.0)
    peak = float(np.max(stack))
    if peak > 0:
        stack = stack / peak
    return EmpiricalPSFModel(
        model=stack,
        width_px=_measure_width(stack),
        n_stamps=n_stamps,
        ring_ratio=_ring_ratio(stack),
    )


def _collect_aligned_stamps(
    image: NDArray[np.floating],
    *,
    stamp_radius: int,
    max_stamps: int,
) -> tuple[list[NDArray[np.float64]], list[NDArray[np.float64]]]:
    arr = np.asarray(image, dtype=np.float64)
    size = 2 * stamp_radius + 1

    sources = detect_sources(arr, max_sources=max_stamps * 3, nsigma=8.0)
    measured: list[tuple[float, float, float]] = []
    for y, x in sources:
        result = measure_source_width(arr, int(y), int(x), stamp_radius=64, aperture_radius=10)
        if result is not None and np.isfinite(result.width):
            measured.append((result.y, result.x, result.width))

    if not measured:
        return [], []

    widths = np.asarray([w for _, _, w in measured], dtype=np.float64)
    target = float(np.median(widths))
    measured.sort(key=lambda t: abs(t[2] - target))

    stamps_peak: list[NDArray[np.float64]] = []
    stamps_flux: list[NDArray[np.float64]] = []
    for cy_abs, cx_abs, _ in measured:
        cy0 = int(round(cy_abs))
        cx0 = int(round(cx_abs))
        y0 = max(0, cy0 - stamp_radius)
        y1 = min(arr.shape[0], cy0 + stamp_radius + 1)
        x0 = max(0, cx0 - stamp_radius)
        x1 = min(arr.shape[1], cx0 + stamp_radius + 1)
        patch = arr[y0:y1, x0:x1]
        if patch.shape != (size, size):
            continue

        border = np.concatenate([patch[0, :], patch[-1, :], patch[1:-1, 0], patch[1:-1, -1]])
        bg = float(np.median(border))
        signal = np.where(patch - bg > 0, patch - bg, 0.0)
        flux = float(np.sum(signal))
        peak = float(np.max(signal))
        if flux <= 0 or peak <= 0:
            continue

        local_cy = float(cy_abs - y0)
        local_cx = float(cx_abs - x0)
        dy = int(round(stamp_radius - local_cy))
        dx = int(round(stamp_radius - local_cx))
        aligned = _shift_no_wrap(signal, dy, dx)

        a_peak = float(np.max(aligned))
        a_flux = float(np.sum(aligned))
        if a_peak <= 0 or a_flux <= 0:
            continue

        stamps_peak.append(aligned / a_peak)
        stamps_flux.append(aligned / a_flux)
        if len(stamps_peak) >= max_stamps:
            break

    return stamps_peak, stamps_flux


def _stack_with_residual_rejection(
    stamps: list[NDArray[np.float64]],
    *,
    combine: str,
    keep_fraction: float = 0.7,
) -> tuple[NDArray[np.float64], int]:
    if not stamps:
        return np.zeros((1, 1), dtype=np.float64), 0

    cube = np.stack(stamps, axis=0)
    ref = np.median(cube, axis=0)
    residual = np.mean((cube - ref[None, :, :]) ** 2, axis=(1, 2))
    keep_n = max(5, int(np.ceil(keep_fraction * cube.shape[0])))
    keep_idx = np.argsort(residual)[:keep_n]
    kept = cube[keep_idx]

    if combine == "mean":
        stack = np.mean(kept, axis=0)
    else:
        stack = np.median(kept, axis=0)
    return stack, int(kept.shape[0])


def _phase_corr_shift(stamp: NDArray[np.float64], template: NDArray[np.float64]) -> tuple[int, int]:
    f1 = np.fft.fft2(stamp)
    f2 = np.fft.fft2(template)
    cross = np.fft.ifft2(f1 * np.conj(f2)).real
    iy, ix = np.unravel_index(np.argmax(cross), cross.shape)
    if iy > cross.shape[0] // 2:
        iy -= cross.shape[0]
    if ix > cross.shape[1] // 2:
        ix -= cross.shape[1]
    return int(iy), int(ix)


def _build_phasecorr_model(stamps_peak: list[NDArray[np.float64]], iterations: int = 3) -> tuple[NDArray[np.float64], int]:
    if not stamps_peak:
        return np.zeros((1, 1), dtype=np.float64), 0

    template, n_kept = _stack_with_residual_rejection(stamps_peak, combine="median", keep_fraction=0.7)
    aligned = stamps_peak
    for _ in range(iterations):
        next_aligned: list[NDArray[np.float64]] = []
        for stamp in aligned:
            dy, dx = _phase_corr_shift(stamp, template)
            shifted = _shift_no_wrap(stamp, -dy, -dx)
            peak = float(np.max(shifted))
            if peak > 0:
                next_aligned.append(shifted / peak)
        if not next_aligned:
            break
        template, n_kept = _stack_with_residual_rejection(next_aligned, combine="median", keep_fraction=0.7)
        aligned = next_aligned
    return template, n_kept


def build_psf_model_set(
    image: NDArray[np.floating],
    *,
    stamp_radius: int = 30,
    max_stamps: int = 80,
) -> PSFModelSet:
    """Build multiple PSF feature extraction alternatives for comparison."""
    size = 2 * stamp_radius + 1
    stamps_peak, stamps_flux = _collect_aligned_stamps(image, stamp_radius=stamp_radius, max_stamps=max_stamps)

    if not stamps_peak:
        empty = np.zeros((size, size), dtype=np.float64)
        blank = EmpiricalPSFModel(model=empty, width_px=float("nan"), n_stamps=0, ring_ratio=float("nan"))
        return PSFModelSet(median_peak=blank, trimmed_flux=blank, phasecorr_peak=blank)

    median_stack, median_n = _stack_with_residual_rejection(stamps_peak, combine="median", keep_fraction=0.7)
    flux_stack, flux_n = _stack_with_residual_rejection(stamps_flux, combine="mean", keep_fraction=0.7)
    phase_stack, phase_n = _build_phasecorr_model(stamps_peak, iterations=3)

    return PSFModelSet(
        median_peak=_finalize_model(median_stack, median_n),
        trimmed_flux=_finalize_model(flux_stack, flux_n),
        phasecorr_peak=_finalize_model(phase_stack, phase_n),
    )


def build_empirical_psf_model(
    image: NDArray[np.floating],
    *,
    stamp_radius: int = 30,
    max_stamps: int = 80,
) -> EmpiricalPSFModel:
    """Backward-compatible default model (median-peak method)."""
    return build_psf_model_set(image, stamp_radius=stamp_radius, max_stamps=max_stamps).median_peak
