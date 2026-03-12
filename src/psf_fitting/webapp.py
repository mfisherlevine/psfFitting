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

from .measure import detect_sources, measure_image_width, measure_source_width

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


def classify_psf(width_px: float) -> str:
    """Heuristic PSF state classification from scalar width."""
    if not np.isfinite(width_px):
        return "unmeasurable"
    if width_px < 5.5:
        return "tight core (good focus)"
    if width_px < 8.0:
        return "moderate broadening"
    if width_px < 14.0:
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
    ax.set_title(f"w={record.width_px:.2f}px", fontsize=9)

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
      max-width: 1200px;
      margin: 28px auto;
      padding: 0 18px;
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
      padding: 10px 8px;
      vertical-align: middle;
    }
    th { font-size: 0.9rem; color: var(--muted); }
    td img {
      width: 170px;
      border: 1px solid var(--line);
      border-radius: 4px;
      background: #000;
    }
    .state {
      color: var(--accent);
      font-weight: 700;
    }
    .mono {
      font-family: "SF Mono", Menlo, Consolas, monospace;
      font-size: 0.82rem;
    }
  </style>
</head>
<body>
  <div class="wrap">
    <h1>PSF Width Browser</h1>
    <p>Scalar width is median <span class="mono">2*r50</span> across detected stars. Circle overlay radius is <span class="mono">width/2</span>.</p>
    <table>
      <thead>
        <tr>
          <th>Cutout</th>
          <th>PSF State</th>
          <th>Width (px)</th>
          <th>Sources Used</th>
          <th>Analysis Time (ms)</th>
          <th>Image File</th>
        </tr>
      </thead>
      <tbody>
      {% for rec in records %}
        <tr>
          <td><img src="/cutout/{{ rec.idx }}.png" alt="cutout {{ rec.filename }}" /></td>
          <td class="state">{{ rec.state }}</td>
          <td>{{ "%.3f"|format(rec.width_px) }}</td>
          <td>{{ rec.n_sources }}</td>
          <td>{{ "%.1f"|format(rec.analysis_ms) }}</td>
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


def main() -> None:
    app.run(host="127.0.0.1", port=5000, debug=False)


if __name__ == "__main__":
    main()
