"""PSF width estimation from image autocorrelation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


FloatArray = NDArray[np.floating]


@dataclass(frozen=True)
class AutoCorrelationMeasurement:
    width_px: float
    feature_width_px: float
    feature: NDArray[np.float64]
    psf_model: NDArray[np.float64]
    center_y: float
    center_x: float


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


def measure_image_width_autocorr(image: FloatArray, *, max_lag: int = 64) -> AutoCorrelationMeasurement:
    """
    Estimate PSF width from autocorrelation and reconstruct a PSF-like model.

    Returns:
    - `width_px`: PSF-width-like scalar (autocorrelation width scaled by 1/sqrt(2)).
    - `feature_width_px`: raw width measured directly on autocorrelation feature.
    - `feature`: extracted central autocorrelation patch.
    - `psf_model`: reconstructed PSF-like model from autocorrelation.
    """
    arr = np.asarray(image, dtype=np.float64)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        empty = np.zeros((2 * max_lag + 1, 2 * max_lag + 1), dtype=np.float64)
        return AutoCorrelationMeasurement(
            width_px=float("nan"),
            feature_width_px=float("nan"),
            feature=empty,
            psf_model=empty,
            center_y=max_lag,
            center_x=max_lag,
        )

    bg = float(np.median(finite))
    signal = np.where(np.isfinite(arr), arr - bg, 0.0)
    signal = np.where(signal > 0, signal, 0.0)
    if not np.any(signal > 0):
        empty = np.zeros((2 * max_lag + 1, 2 * max_lag + 1), dtype=np.float64)
        return AutoCorrelationMeasurement(
            width_px=float("nan"),
            feature_width_px=float("nan"),
            feature=empty,
            psf_model=empty,
            center_y=max_lag,
            center_x=max_lag,
        )

    # Reduce outlier dominance from saturated stars or cosmic rays.
    hi = float(np.percentile(signal[signal > 0], 99.9))
    signal = np.clip(signal, 0.0, hi)

    freq = np.fft.rfftn(signal)
    power = np.abs(freq) ** 2
    ac = np.fft.irfftn(power, s=signal.shape).real
    ac = np.fft.fftshift(ac)

    cy = ac.shape[0] // 2
    cx = ac.shape[1] // 2
    y0 = max(0, cy - max_lag)
    y1 = min(ac.shape[0], cy + max_lag + 1)
    x0 = max(0, cx - max_lag)
    x1 = min(ac.shape[1], cx + max_lag + 1)
    patch = np.asarray(ac[y0:y1, x0:x1], dtype=np.float64)

    py, px = np.indices(patch.shape, dtype=np.float64)
    local_cy = float(cy - y0)
    local_cx = float(cx - x0)
    r = np.sqrt((py - local_cy) ** 2 + (px - local_cx) ** 2)
    edge = (r >= 0.80 * max_lag) & (r <= max_lag)
    baseline = float(np.median(patch[edge])) if np.any(edge) else float(np.median(patch))
    feature = np.where(patch - baseline > 0, patch - baseline, 0.0)
    max_feature = float(np.max(feature))
    if max_feature > 0:
        feature = feature / max_feature

    # Reconstruct a PSF-like model from autocorrelation:
    # FFT(autocorr) ~ |OTF|^2, so sqrt in Fourier domain gives |OTF|.
    wy = np.hanning(feature.shape[0])
    wx = np.hanning(feature.shape[1])
    window = np.outer(wy, wx)
    centered = np.fft.ifftshift(feature * window)
    power = np.real(np.fft.fft2(centered))
    power = np.where(power > 0, power, 0.0)
    otf_mag = np.sqrt(power)
    psf_model = np.fft.fftshift(np.fft.ifft2(otf_mag).real)
    psf_model = np.where(psf_model > 0, psf_model, 0.0)
    max_model = float(np.max(psf_model))
    if max_model > 0:
        psf_model = psf_model / max_model

    r50 = _radius_at_fraction(r.ravel(), psf_model.ravel(), 0.5)
    feature_width = 2.0 * r50 if np.isfinite(r50) else float("nan")
    width_px = feature_width / np.sqrt(2.0) if np.isfinite(feature_width) else float("nan")

    return AutoCorrelationMeasurement(
        width_px=width_px,
        feature_width_px=feature_width,
        feature=feature,
        psf_model=psf_model,
        center_y=local_cy,
        center_x=local_cx,
    )
