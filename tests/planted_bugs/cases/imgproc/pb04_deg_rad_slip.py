"""PLANTED BUG PB04 - degrees/radians slip (CLAUDE.md rule 4).

Centroid-to-plot conversion takes the azimuth cell size from a radar config
written in degrees and passes the result straight into `Plot.azimuth_rad`.
Near boresight the value stays inside [-pi, pi], so the contract bound check
(contracts/_base.py check_azimuth) does not fire: 1.0 deg becomes 1.0 rad.
Do not fix: drill fixture.
"""

from __future__ import annotations

from contracts import Plot

AZ_CELL_DEG = 0.25  # [A] radar config value, degrees


def centroid_to_plot(
    plot_id: int,
    scan_id: int,
    t_s: float,
    range_m: float,
    az_idx_centroid: float,
    az_start_deg: float,
    snr_db: float,
) -> Plot:
    azimuth = az_start_deg + az_idx_centroid * AZ_CELL_DEG  # degrees
    return Plot(
        plot_id=plot_id,
        scan_id=scan_id,
        t_s=t_s,
        source="frame_chain",
        range_m=range_m,
        azimuth_rad=azimuth,  # BUG: degrees into a radian field
        snr_db=snr_db,
    )
