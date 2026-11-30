"""Connected-component labelling and per-component SNR-weighted
centroid/area/extent extraction, producing `Plot` objects.

Uses `scipy.ndimage.label`, `center_of_mass`, `sum_labels`, `maximum` and
`find_objects` (no hand-rolled labelling, T-1-01 constraint).

Assumptions:
- [A] Centroid weighting uses the linear-power value of each cell inside a
  component (`scipy.ndimage.center_of_mass(power, labeled, labels)`). This
  is equivalent to SNR-weighting (SNR = power / noise_floor) because a
  `RadarFrame`'s `noise_floor` is a single scalar for the whole frame, so
  it cancels out of the weighted average.
- [A] `Plot.snr_db` uses the *peak* linear-power cell within the component
  relative to `noise_floor` (not the mean), matching the usual convention
  of reporting a detection's SNR at its strongest cell.
- [A] `Plot.range_m` / `Plot.azimuth_rad` come from linearly interpolating
  the frame's `range_axis_m` / `azimuth_axis_rad` at the (generally
  fractional) centroid index. No azimuth wrap-around is assumed (consistent
  with `RadarFrame`'s own "axis strictly increasing" contract invariant).
- [A] `Plot.elevation_rad` and `Plot.range_rate_mps` are not observable from
  a 2-D range-azimuth `RadarFrame` (no elevation or Doppler axis) and are
  always left `None` here.
- [A] `Plot.class_likelihood` is never set here: this chain is class-agnostic
  (ROADMAP: Track P runs class-agnostic until the KTH-trained surrogate
  exists at Gate G2).
- [A] `Plot.plot_id` is only unique *within one call* of this function
  (sequential, starting at `plot_id_start`); a caller stitching together
  plots from several scans must pass an increasing `plot_id_start` itself
  to keep ids unique across a whole run (contract: "Plot ids are unique
  within a scenario run").
"""

from __future__ import annotations

import math

import numpy as np
from scipy import ndimage as ndi

from contracts import Plot, RadarFrame


def _noise_floor_linear(frame: RadarFrame) -> float:
    if frame.scale == "linear_power":
        return float(frame.noise_floor)
    return float(10.0 ** (frame.noise_floor / 10.0))


def extract_plots(
    frame: RadarFrame,
    power: np.ndarray,
    labeled: np.ndarray,
    num_labels: int,
    *,
    min_area_cells: int = 1,
    plot_id_start: int = 0,
) -> tuple[Plot, ...]:
    """Turn a labelled mask into `Plot`s.

    `power` must be the same linear-power array (post clutter-subtraction)
    that produced `labeled` via CFAR + morphology, so centroids/SNR are
    computed on physically meaningful values.
    """
    if num_labels == 0:
        return ()

    noise_floor_linear = _noise_floor_linear(frame)
    if noise_floor_linear <= 0:
        raise ValueError("RadarFrame.noise_floor must be positive to compute SNR")

    labels = list(range(1, num_labels + 1))
    centroids = ndi.center_of_mass(power, labeled, labels)
    areas = ndi.sum_labels(np.ones_like(power), labeled, labels)
    peaks = ndi.maximum(power, labeled, labels)
    slices = ndi.find_objects(labeled)

    n_r, n_a = power.shape
    idx_r = np.arange(n_r)
    idx_a = np.arange(n_a)

    plots: list[Plot] = []
    pid = plot_id_start
    for i in range(num_labels):
        area = int(round(float(areas[i])))
        if area < min_area_cells:
            continue

        r_c, a_c = centroids[i]
        range_m = float(np.interp(r_c, idx_r, frame.range_axis_m))
        azimuth_rad = float(np.interp(a_c, idx_a, frame.azimuth_axis_rad))
        azimuth_rad = min(max(azimuth_rad, -math.pi), math.pi)

        peak_power = max(float(peaks[i]), 1e-300)
        snr_db = 10.0 * math.log10(peak_power / noise_floor_linear)

        sl = slices[i]
        extent = (sl[0].stop - sl[0].start, sl[1].stop - sl[1].start)

        plots.append(
            Plot(
                plot_id=pid,
                scan_id=frame.scan_id,
                t_s=frame.t_s,
                source="frame_chain",
                range_m=max(range_m, 0.0),
                azimuth_rad=azimuth_rad,
                snr_db=snr_db,
                blob_area_cells=area,
                blob_extent_cells=extent,
            )
        )
        pid += 1

    return tuple(plots)
