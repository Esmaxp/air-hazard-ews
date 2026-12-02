"""Correct counterparts of the behavioural planted bugs (false-positive controls).

Each oracle in drill_detectors.py must PASS these and FAIL the planted fixture,
which shows the oracle discriminates rather than flagging everything. These
are minimal reference implementations for the drill only; they are not the
project's split or metric code (eval-bench owns that).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import numpy as np

from contracts import Plot, RadarFrame


def split_by_scenario(scenario_ids: Sequence[str], rng: np.random.Generator,
                      fractions: tuple[float, float, float] = (0.7, 0.15, 0.15)):
    uniq = np.array(sorted(set(scenario_ids)))
    perm = uniq[rng.permutation(len(uniq))]
    n_tr = int(round(fractions[0] * len(uniq)))
    n_va = int(round(fractions[1] * len(uniq)))
    assign = dict()
    for k, part in (("train", perm[:n_tr]), ("val", perm[n_tr : n_tr + n_va]),
                    ("test", perm[n_tr + n_va :])):
        for s in part:
            assign[str(s)] = k
    out = dict(train=[], val=[], test=[])
    for i, s in enumerate(scenario_ids):
        out[assign[s]].append(i)
    return dict((k, np.array(v, dtype=int)) for k, v in out.items())


def split_kth_by_recording(segments, rng: np.random.Generator,
                           val_fraction: float = 0.1, test_fraction: float = 0.2):
    recs = np.array(sorted(set(s.recording_id for s in segments)))
    perm = recs[rng.permutation(len(recs))]
    n_te = max(1, int(round(test_fraction * len(recs))))
    n_va = max(1, int(round(val_fraction * len(recs))))
    test, val = set(perm[:n_te].tolist()), set(perm[n_te : n_te + n_va].tolist())
    out = dict(train=[], val=[], test=[])
    for s in segments:
        if s.edge_flag:
            continue
        key = "test" if s.recording_id in test else "val" if s.recording_id in val else "train"
        out[key].append(s)
    return out


def centroid_to_plot(plot_id, scan_id, t_s, range_m, az_idx_centroid, az_start_deg, snr_db):
    az = math.radians(az_start_deg + az_idx_centroid * 0.25)
    return Plot(plot_id=plot_id, scan_id=scan_id, t_s=t_s, source="frame_chain",
                range_m=range_m, azimuth_rad=az, snr_db=snr_db)


def lead_time_s(t_s: np.ndarray, alert_on: np.ndarray, t_event_s: float):
    """ROADMAP 2.4/9.5: start of the alert run that is still active at the event."""
    mask = t_s <= t_event_s
    if not mask.any():
        return None
    on = alert_on[mask]
    if not on[-1]:
        return None
    k = len(on) - 1
    while k > 0 and on[k - 1]:
        k -= 1
    return float(t_event_s - t_s[mask][k])


def mean_ade_m(pred_enu: np.ndarray, truth_enu: np.ndarray) -> float:
    err = np.linalg.norm(pred_enu[..., :3] - truth_enu[..., :3], axis=-1)
    if not np.all(np.isfinite(err)):
        raise ValueError(f"{int(np.sum(~np.isfinite(err)))} non-finite errors (diverged)")
    return float(np.mean(err))


def pick_demo_spectrogram(samples, split: Mapping[str, frozenset[int]],
                          rng: np.random.Generator):
    pool = [s for s in samples if s.recording_id in split["test"]]
    return pool[int(rng.integers(len(pool)))]


def render_frame(scenario, scan_id: int, t_s: float) -> RadarFrame:
    return RadarFrame(scan_id=scan_id, t_s=t_s, image=np.zeros((8, 6)), scale="linear_power",
                      range_axis_m=np.arange(8.0), azimuth_axis_rad=np.linspace(-0.05, 0.05, 6),
                      range_cell_m=1.0, azimuth_cell_rad=0.02, noise_floor=1.0,
                      radar_config_ref=scenario.spec.radar_config_ref)
