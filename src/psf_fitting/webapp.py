"""Local web app for browsing PSF measurements."""

from __future__ import annotations

import io
import os
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from flask import Flask, Response, abort, render_template_string

from .autocorr import AutoCorrelationMeasurement, measure_image_width_autocorr
from .measure import detect_sources, measure_image_width, measure_source_width
from .psf_model import PSFModelSet, build_psf_model_set

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MPLCONFIG_DIR = PROJECT_ROOT / ".mplconfig"
MPLCONFIG_DIR.mkdir(exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPLCONFIG_DIR))
CACHE_DIR = PROJECT_ROOT / ".cache"
CACHE_DIR.mkdir(exist_ok=True)
os.environ.setdefault("XDG_CACHE_HOME", str(CACHE_DIR))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


DATA_DIR = PROJECT_ROOT / "data" / "psfProject"


@dataclass(frozen=True)
class Record:
    idx: int
    filename: str
    path: Path
    width_px: float
    n_sources: int
    state: str
    source_y: float
    source_x: float
    source_width_px: float
    analysis_ms: float
    autocorr_width_px: float
    autocorr_analysis_ms: float
    autocorr_state: str
    model_analysis_ms: float
    model_median: np.ndarray
    model_median_width: float
    model_median_ring: float
    model_median_n: int
    model_trimmed: np.ndarray
    model_trimmed_width: float
    model_trimmed_ring: float
    model_trimmed_n: int
    model_phase: np.ndarray
    model_phase_width: float
    model_phase_ring: float
    model_phase_n: int


def classify_psf(width_px: float) -> str:
    if not np.isfinite(width_px):
        return "unmeasurable"
    if width_px < 5.5:
        return "tight core (good focus)"
    if width_px < 8.0:
        return "moderate broadening"
    if width_px < 14.0:
        return "small donut / strong defocus"
    return "large donut / severe defocus"


def classify_psf_autocorr(width_px: float) -> str:
    if not np.isfinite(width_px):
        return "unmeasurable"
    if width_px < 16.0:
        return "tight core (good focus)"
    if width_px < 24.0:
        return "moderate broadening"
    if width_px < 32.0:
        return "small donut / strong defocus"
    return "large donut / severe defocus"


def _representative_source(image: np.ndarray, width_px: float) -> tuple[float, float, float]:
    sources = detect_sources(image, max_sources=150, nsigma=8.0)
    if sources.size == 0:
        cy = image.shape[0] / 2.0
        cx = image.shape[1] / 2.0
        return cy, cx, width_px

    candidates: list[tuple[float, float, float]] = []
    for y, x in sources:
        result = measure_source_width(image, int(y), int(x), stamp_radius=64, aperture_radius=10)
        if result is not None and np.isfinite(result.width):
            candidates.append((result.y, result.x, result.width))

    if not candidates:
        y0, x0 = sources[0]
        return float(y0), float(x0), width_px

    if not np.isfinite(width_px):
        return candidates[0]

    return min(candidates, key=lambda c: abs(c[2] - width_px))


@lru_cache(maxsize=1)
def build_records() -> list[Record]:
    files = sorted(DATA_DIR.glob("*.npy"))
    records: list[Record] = []
    for idx, path in enumerate(files):
        image = np.load(path, mmap_mode="r")

        t0 = time.perf_counter()
        measurement = measure_image_width(image, max_sources=150, nsigma=8.0, stamp_radius=64)
        source_y, source_x, source_width = _representative_source(image, measurement.width)
        analysis_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        auto: AutoCorrelationMeasurement = measure_image_width_autocorr(image, max_lag=64)
        autocorr_analysis_ms = (time.perf_counter() - t1) * 1000.0

        t2 = time.perf_counter()
        model_set: PSFModelSet = build_psf_model_set(image, stamp_radius=32, max_stamps=80)
        model_analysis_ms = (time.perf_counter() - t2) * 1000.0

        records.append(
            Record(
                idx=idx,
                filename=path.name,
                path=path,
                width_px=measurement.width,
                n_sources=measurement.n_sources,
                state=classify_psf(measurement.width),
                source_y=source_y,
                source_x=source_x,
                source_width_px=source_width,
                analysis_ms=analysis_ms,
                autocorr_width_px=auto.width_px,
                autocorr_analysis_ms=autocorr_analysis_ms,
                autocorr_state=classify_psf_autocorr(auto.width_px),
                model_analysis_ms=model_analysis_ms,
                model_median=model_set.median_peak.model,
                model_median_width=model_set.median_peak.width_px,
                model_median_ring=model_set.median_peak.ring_ratio,
                model_median_n=model_set.median_peak.n_stamps,
                model_trimmed=model_set.trimmed_flux.model,
                model_trimmed_width=model_set.trimmed_flux.width_px,
                model_trimmed_ring=model_set.trimmed_flux.ring_ratio,
                model_trimmed_n=model_set.trimmed_flux.n_stamps,
                model_phase=model_set.phasecorr_peak.model,
                model_phase_width=model_set.phasecorr_peak.width_px,
                model_phase_ring=model_set.phasecorr_peak.ring_ratio,
                model_phase_n=model_set.phasecorr_peak.n_stamps,
            )
        )
    return records


def render_cutout(record: Record, half_size: int = 60) -> bytes:
    image = np.load(record.path, mmap_mode="r")
    cy = int(round(record.source_y))
    cx = int(round(record.source_x))

    y0 = max(0, cy - half_size)
    y1 = min(image.shape[0], cy + half_size)
    x0 = max(0, cx - half_size)
    x1 = min(image.shape[1], cx + half_size)
    cutout = np.asarray(image[y0:y1, x0:x1], dtype=np.float64)

    p5, p99 = np.percentile(cutout, [5, 99])
    if not np.isfinite(p99) or p99 <= p5:
        p99 = p5 + 1.0

    fig, ax = plt.subplots(figsize=(3.0, 3.0), dpi=120)
    ax.imshow(cutout, cmap="gray", origin="lower", vmin=p5, vmax=p99)
    ax.set_xticks([])
    ax.set_yticks([])

    local_x = record.source_x - x0
    local_y = record.source_y - y0
    radius = max(record.source_width_px / 2.0, 1.0)
    circle = plt.Circle((local_x, local_y), radius, fill=False, color="#00d2ff", linewidth=1.8)
    ax.add_patch(circle)
    ax.set_title(f"source w={record.width_px:.2f}px", fontsize=9)

    fig.tight_layout(pad=0.2)
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png")
    plt.close(fig)
    return buffer.getvalue()


def _pick_model(record: Record, method: str) -> tuple[np.ndarray, float]:
    if method == "median":
        return np.asarray(record.model_median, dtype=np.float64), record.model_median_width
    if method == "trimmed":
        return np.asarray(record.model_trimmed, dtype=np.float64), record.model_trimmed_width
    if method == "phase":
        return np.asarray(record.model_phase, dtype=np.float64), record.model_phase_width
    raise ValueError(f"unknown method: {method}")


def render_feature(record: Record, method: str) -> bytes:
    feature, width_px = _pick_model(record, method)

    p5, p99 = np.percentile(feature, [5, 99.7])
    if not np.isfinite(p99) or p99 <= p5:
        p99 = p5 + 1.0

    fig, ax = plt.subplots(figsize=(3.0, 3.0), dpi=120)
    ax.imshow(feature, cmap="magma", origin="lower", vmin=p5, vmax=p99)
    ax.set_xticks([])
    ax.set_yticks([])

    center_y = feature.shape[0] / 2.0
    center_x = feature.shape[1] / 2.0
    radius = max(width_px / 2.0, 1.0)
    circle = plt.Circle((center_x, center_y), radius, fill=False, color="#7CFF8D", linewidth=1.8)
    ax.add_patch(circle)
    ax.set_title(f"{method} w={width_px:.2f}px", fontsize=9)

    fig.tight_layout(pad=0.2)
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png")
    plt.close(fig)
    return buffer.getvalue()


app = Flask(__name__)


INDEX_HTML = """
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>PSF Browser</title>
  <style>
    :root {
      --bg: #f3f4ef;
      --panel: #ffffff;
      --ink: #1a202c;
      --muted: #5a667a;
      --line: #d7dde8;
      --accent: #0f766e;
    }
    body {
      margin: 0;
      font-family: "Iowan Old Style", "Palatino Linotype", Palatino, serif;
      color: var(--ink);
      background: radial-gradient(circle at 10% 0%, #f7f4db, var(--bg) 50%);
    }
    .wrap {
      max-width: 1980px;
      margin: 24px auto;
      padding: 0 16px;
    }
    h1 { margin: 0 0 8px; font-size: 2rem; }
    p { margin: 0 0 18px; color: var(--muted); }
    table {
      width: 100%;
      border-collapse: collapse;
      background: var(--panel);
      border: 1px solid var(--line);
    }
    th, td {
      text-align: left;
      border-bottom: 1px solid var(--line);
      padding: 8px 6px;
      vertical-align: top;
    }
    th { font-size: 0.85rem; color: var(--muted); }
    td img {
      width: 150px;
      border: 1px solid var(--line);
      border-radius: 4px;
      background: #000;
      display: block;
      margin-bottom: 4px;
    }
    .state {
      color: var(--accent);
      font-weight: 700;
    }
    .mono {
      font-family: "SF Mono", Menlo, Consolas, monospace;
      font-size: 0.80rem;
    }
    .mini {
      color: var(--muted);
      font-size: 0.78rem;
      line-height: 1.3;
    }
  </style>
</head>
<body>
  <div class="wrap">
    <h1>PSF Extraction Debugger</h1>
    <p>Source cutout is shown next to three alternative PSF extraction methods. <span class="mono">ring ratio = max(ring)/center</span>; values >1 are donut-like.</p>
    <table>
      <thead>
        <tr>
          <th>Source Cutout</th>
          <th>Median-Peak Model</th>
          <th>Trimmed-Flux Model</th>
          <th>PhaseCorr Model</th>
          <th>Source Metric</th>
          <th>Autocorr Metric</th>
          <th>Runtime (ms)</th>
          <th>Image File</th>
        </tr>
      </thead>
      <tbody>
      {% for rec in records %}
        <tr>
          <td>
            <img src="/cutout/{{ rec.idx }}.png" alt="cutout {{ rec.filename }}" />
          </td>
          <td>
            <img src="/feature/median/{{ rec.idx }}.png" alt="median {{ rec.filename }}" />
            <div class="mini">w={{ "%.2f"|format(rec.model_median_width) }} px<br/>ring={{ "%.2f"|format(rec.model_median_ring) }}<br/>n={{ rec.model_median_n }}</div>
          </td>
          <td>
            <img src="/feature/trimmed/{{ rec.idx }}.png" alt="trimmed {{ rec.filename }}" />
            <div class="mini">w={{ "%.2f"|format(rec.model_trimmed_width) }} px<br/>ring={{ "%.2f"|format(rec.model_trimmed_ring) }}<br/>n={{ rec.model_trimmed_n }}</div>
          </td>
          <td>
            <img src="/feature/phase/{{ rec.idx }}.png" alt="phase {{ rec.filename }}" />
            <div class="mini">w={{ "%.2f"|format(rec.model_phase_width) }} px<br/>ring={{ "%.2f"|format(rec.model_phase_ring) }}<br/>n={{ rec.model_phase_n }}</div>
          </td>
          <td>
            <div class="state">{{ rec.state }}</div>
            <div class="mini">w={{ "%.3f"|format(rec.width_px) }} px<br/>sources={{ rec.n_sources }}</div>
          </td>
          <td>
            <div class="state">{{ rec.autocorr_state }}</div>
            <div class="mini">w={{ "%.3f"|format(rec.autocorr_width_px) }} px</div>
          </td>
          <td class="mini">
            src={{ "%.1f"|format(rec.analysis_ms) }}<br/>
            auto={{ "%.1f"|format(rec.autocorr_analysis_ms) }}<br/>
            model={{ "%.1f"|format(rec.model_analysis_ms) }}
          </td>
          <td class="mono">{{ rec.filename }}</td>
        </tr>
      {% endfor %}
      </tbody>
    </table>
  </div>
</body>
</html>
"""


@app.get("/")
def index() -> str:
    records = build_records()
    return render_template_string(INDEX_HTML, records=records)


@app.get("/cutout/<int:idx>.png")
def cutout(idx: int) -> Response:
    records = build_records()
    if idx < 0 or idx >= len(records):
        abort(404)
    png = render_cutout(records[idx])
    return Response(png, mimetype="image/png")


@app.get("/feature/<method>/<int:idx>.png")
def feature(method: str, idx: int) -> Response:
    records = build_records()
    if idx < 0 or idx >= len(records):
        abort(404)
    if method not in {"median", "trimmed", "phase"}:
        abort(404)
    png = render_feature(records[idx], method)
    return Response(png, mimetype="image/png")


def main() -> None:
    app.run(host="127.0.0.1", port=5000, debug=False)


if __name__ == "__main__":
    main()
