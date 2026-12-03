"""Radar-frame chain: a strong target must survive CFAR + morphology at every range.

Root cause measured 2026-12-03 on the demo grid (10 m cells, 2 deg az cells):
a target at <= ~50 m is detected by CFAR (its cell exceeds its own threshold) but
the thin mask (4 cells) is erased by the 4-connected opening, so the chain returns
no plot. Two contributors, both measured: (1) `edge_mode="reflect"` folds the
target's own power into its training window near range 0, lifting its threshold
(52.4 dB vs 42.7 dB with "nearest"); (2) the "+" opening needs a 5-cell cross.
The targets are injected through the real renderer; nothing is truth-read.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from airews.frames import make_noise_only_frame, render_radar_frame
from airews.imgproc import ImageProcChainConfig, radar_frame_to_plots_with_stages
from airews.stream.chain2_radar import DEMO_RADAR_CONFIG as RC
from contracts.scenario import ScenarioSpec
from contracts.truth import EntityTruth, Scenario


def _scenario(north_m: float) -> Scenario:
    t = np.array([0.0, 10.0])
    states = np.array([[0.0, north_m, 0.0, 0.0, 0.0, 0.0]] * 2)
    spec = ScenarioSpec(
        scenario_id="near", seed=0, family="S1", duration_s=10.0,
        radar_config_ref=RC.radar_config_ref,
    )
    ent = EntityTruth(entity_id="e", entity_class="drone", motion_model="cv",
                      t_s=t, states_enu=states)
    return Scenario(spec=spec, entities=(ent,))


def _plots(range_m: float, seed: int = 1):
    frame = render_radar_frame(_scenario(range_m), 1.0, np.random.default_rng(seed), RC, 0)
    plots, stages = radar_frame_to_plots_with_stages(frame, ImageProcChainConfig())
    return plots, stages


def test_known_target_at_400_m_is_detected_once():
    plots, _ = _plots(400.0)
    assert len(plots) == 1
    assert abs(plots[0].range_m - 400.0) <= RC.range_cell_m
    assert abs(math.degrees(plots[0].azimuth_rad)) <= math.degrees(RC.azimuth_cell_rad)


def test_known_target_at_40_m_is_detected_once():
    plots, stages = _plots(40.0)
    assert len(plots) == 1, (
        f"cfar cells near target survive opening: opened={int(stages.opened_mask.sum())}"
    )


@pytest.mark.parametrize(
    "range_m",
    [
        pytest.param(
            10.0,
            marks=pytest.mark.xfail(
                strict=True,
                reason="First range cell (r0): CFAR flags the target but morphology erodes at the "
                "image border (open defect F-12-07, imgproc/morphology.py). Not the edge mode.",
            ),
        ),
        20.0, 30.0, 40.0, 60.0, 100.0, 200.0, 400.0,
    ],
)
def test_known_target_is_detected_once_at_every_range(range_m):
    plots, _ = _plots(range_m)
    assert len(plots) == 1


def test_reflect_edge_mode_reproduces_the_defect():
    """Control: the old setting still loses the 40 m target, so the fix is the cause."""
    import dataclasses

    from airews.imgproc.config import CFARConfig

    frame = render_radar_frame(_scenario(40.0), 1.0, np.random.default_rng(1), RC, 0)
    cfg = ImageProcChainConfig(cfar=dataclasses.replace(CFARConfig(), edge_mode="reflect"))
    plots, _ = radar_frame_to_plots_with_stages(frame, cfg)
    assert len(plots) == 0


def test_noise_only_frames_raise_no_false_plots():
    """False plots per noise-only frame, 200 frames (default chain)."""
    n_plots = 0
    for i in range(200):
        frame = make_noise_only_frame(np.random.default_rng(1000 + i), RC, i, float(i))
        plots, _ = radar_frame_to_plots_with_stages(frame, ImageProcChainConfig())
        n_plots += len(plots)
    assert n_plots == 0
