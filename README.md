# psf-fitting

Robust PSF width metric development.

Core API:

```python
import numpy as np
from psf_fitting import measure_image_width

image = np.load("data/psfProject/example.npy")
result = measure_image_width(image)
print(result.width, result.n_sources)
```

Metric definition:
- Detect bright isolated local maxima.
- For each source, compute `r50` (radius containing 50% of locally background-subtracted flux).
- Return robust image scalar `width = median(2 * r50)` across sources.

For near-Gaussian stars, `2*r50` approaches FWHM; in strong defocus it tracks donut diameter scale.

Local web viewer:

```bash
source .venv/bin/activate
python -m psf_fitting.webapp
```

Then open [http://127.0.0.1:5000](http://127.0.0.1:5000).
