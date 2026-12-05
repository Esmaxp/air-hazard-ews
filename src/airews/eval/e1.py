"""E1: does the radar-frame chain meet its nominal Pfa (SC7), what does morphology change,
and what lead time does the H1 chain buy at a given false-alert rate (SC2's measurable half)?

Pre-registered in `experiments/E1/PREREGISTRATION.md`. One command produces every number:

    python -m airews.eval.e1 --out experiments/E1/final.json

Three arms, in this order:

1. **SC7** - `n_noise_frames` target-free frames go through CA-CFAR. The empirical per-cell Pfa
   is compared with the configured nominal Pfa through a Clopper-Pearson interval
   (`eval.metrics.cfar_empirical_pfa`). The same frames are then pushed through morphology and
   connected components, so the cost of morphology is reported as a number (cells surviving,
   false plots per frame) rather than asserted.
2. **Detection** - over the scenario set, Pd per entity class and range bin, with the
   association done in (range, azimuth) because a 2-D frame carries no elevation. False plots
   per frame on the same frames. This is where the measured ~450 m drone limit shows up.
3. **H1 lead time vs false alerts per hour** - the expensive part (frames -> plots -> tracks ->
   forecasts) runs ONCE and is cached; the risk engine is then re-run over the cached forecasts
   for each operating point in `p_raise_grid`. Lead time comes from `eval.metrics.lead_time_s`
   against the scenario's own H1 label; the false-alert rate is counted on the scenarios that
   carry no H1 event at all. Bootstrap CIs are over SCENARIOS, never over scans.

Assumptions:
- [A] Scan rate `scan_hz` (default 2 Hz) and the E1 radar grid (`range_max_m` 1000 m) are
  chosen for cost, not fidelity; both are recorded in the output and in the config hash.
- [A] Plot/truth association gate: 25 m in range AND 3 deg in azimuth. A truth entity counts as
  detectable only while its slant range is inside the grid.
- [A] The operating curve sweeps ONE scalar: every tier's `p_raise`, with `p_clear = 0.6 *
  p_raise`. Tier horizons stay at the ROADMAP defaults. This is a validation sweep; nothing here
  is a frozen threshold, and no test set exists for Track P yet.
- [A] IMM is not implemented (ADR-006 Section 4c): the only forecaster arm is CV, so the
  "vs IMM baseline" half of SC2 stays unmet and is reported as such.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from airews.eval.metrics import bootstrap_ci, cfar_empirical_pfa
from airews.eval.scan_rate import rescale_scans, tracker_config
from airews.forecast.cv import CVProcessNoiseConfig, forecast_cv
from airews.frames.config import RadarRenderConfig
from airews.frames.render import make_noise_only_frame, render_radar_frame
from airews.imgproc.cfar import ca_cfar, to_linear_power
from airews.imgproc.chain import radar_frame_to_plots
from airews.imgproc.config import ImageProcChainConfig
from airews.risk.config import RiskConfig, TierConfig
from airews.risk.engine import RiskEngine
from airews.scenario.generate import ScenarioSetConfig, generate_scenario
from airews.track.tracker import MultiTargetTracker
from contracts.truth import Scenario
from experiments.runner import config_hash, git_commit

REPO_ROOT = Path(__file__).resolve().parents[3]
SEVERITY = {"none": 0, "advisory": 1, "caution": 2, "warning": 3}
RANGE_BINS_M: tuple[float, ...] = (0.0, 150.0, 300.0, 450.0, 600.0, 1000.0)


@dataclass(frozen=True)
class E1Config:
    exp_id: str = "E1"
    seed: int = 20261205
    scan_hz: float = 2.0
    range_max_m: float = 1000.0
    n_noise_frames: int = 300
    gate_range_m: float = 25.0
    gate_azimuth_deg: float = 3.0
    horizons_s: tuple[float, ...] = (10.0, 30.0, 60.0)
    # [A] Unmodelled acceleration of a small quadcopter, 1 m/s^2. The demo chain uses 5.0
    # (chain2_radar.py:89), which at a 10 s horizon puts the 1-sigma position cloud at 250 m
    # against a 60 m protected volume and drives every Monte-Carlo p_event to 0.
    sigma_a_mps2: float = 1.0
    # [A] Monte-Carlo p_event. RiskConfig documents 512 samples / 0.5 s as its default; 256 is
    # used here for cost (the sweep re-runs the estimator once per operating point) and gives a
    # p_event resolution of 1/256, far finer than the 0.1 spacing of p_raise_grid.
    mc_samples: int = 256
    mc_time_step_s: float = 0.5
    # Log-spaced down to 0.01: a white-noise-acceleration forecast spreads as 0.5*sigma_a*T^2,
    # so at a 60 s horizon the cloud is hundreds of metres wide against a 60 m cylinder and
    # p_event is small by construction. A 0.1-0.9 grid returned zero alerts at every point
    # (measured 2026-12-05); that is the estimator's geometry, not a threshold preference.
    p_raise_grid: tuple[float, ...] = (0.01, 0.015, 0.02, 0.03, 0.05, 0.08, 0.15, 0.3, 0.6)
    scenarios: ScenarioSetConfig = field(default_factory=ScenarioSetConfig)

    def radar(self) -> RadarRenderConfig:
        return RadarRenderConfig(
            radar_config_ref=self.scenarios.radar_config_ref, range_max_m=self.range_max_m
        )

    def as_dict(self) -> dict:
        d = asdict(self)
        d["scenarios"] = asdict(self.scenarios)
        return d


# --------------------------------------------------------------------------- arm 1: SC7


def run_sc7(cfg: E1Config, rng: np.random.Generator) -> dict:
    """CA-CFAR Pfa on target-free frames, and what morphology then removes.

    Reported whole-frame AND by region. The CFAR folds its training window at the grid edge
    (`CFARConfig.edge_mode="nearest"`), so border cells see a partly duplicated, biased noise
    estimate; lumping them in with the interior hides a localised, explainable effect inside a
    single global number.
    """
    radar, chain_cfg = cfg.radar(), ImageProcChainConfig()
    c = chain_cfg.cfar
    br = c.guard_range_cells + c.train_range_cells
    ba = c.guard_azimuth_cells + c.train_azimuth_cells
    cells = flagged = plots_after = 0
    cells_after_morph = 0
    region = {k: [0, 0] for k in ("interior", "range_edge", "azimuth_seam")}
    for _ in range(cfg.n_noise_frames):
        frame = make_noise_only_frame(rng, radar)
        power = to_linear_power(frame.image, frame.scale)
        _threshold, mask = ca_cfar(power, chain_cfg.cfar)
        cells += mask.size
        flagged += int(mask.sum())
        inner = mask[br:-br, ba:-ba]
        region["interior"][0] += int(inner.sum())
        region["interior"][1] += inner.size
        r_edge = np.concatenate([mask[:br, :].ravel(), mask[-br:, :].ravel()])
        region["range_edge"][0] += int(r_edge.sum())
        region["range_edge"][1] += r_edge.size
        a_edge = np.concatenate([mask[br:-br, :ba].ravel(), mask[br:-br, -ba:].ravel()])
        region["azimuth_seam"][0] += int(a_edge.sum())
        region["azimuth_seam"][1] += a_edge.size
        plots = radar_frame_to_plots(frame, chain_cfg)
        plots_after += len(plots)
        cells_after_morph += sum(p.blob_area_cells or 0 for p in plots)
    pfa = cfar_empirical_pfa(flagged, cells, chain_cfg.cfar.pfa)
    by_region = {}
    for name, (k_, n_) in region.items():
        r = cfar_empirical_pfa(k_, n_, c.pfa)
        by_region[name] = {
            "cells": n_,
            "flagged": k_,
            "empirical_pfa": r.empirical_pfa,
            "ci95": [r.ci_low, r.ci_high],
            "within_ci": bool(r.within_ci),
        }
    return {
        "by_region": by_region,
        "n_frames": cfg.n_noise_frames,
        "cells_per_frame": cells // cfg.n_noise_frames,
        "nominal_pfa": chain_cfg.cfar.pfa,
        "empirical_pfa": pfa.empirical_pfa,
        "ci95": [pfa.ci_low, pfa.ci_high],
        "within_ci": bool(pfa.within_ci),
        "sc7_pass": bool(pfa.within_ci),
        "cfar_flagged_cells": flagged,
        "cells_surviving_morphology": cells_after_morph,
        "false_plots_total": plots_after,
        "false_plots_per_frame": plots_after / cfg.n_noise_frames,
    }


# ------------------------------------------------------------- arm 2+3: run the chain once


def _truth_at(scenario: Scenario, t_s: float) -> list[tuple[str, str, np.ndarray]]:
    """(entity_id, class, ENU position) of every entity at `t_s`, linearly interpolated."""
    out = []
    for e in scenario.entities:
        if t_s < e.t_s[0] or t_s > e.t_s[-1]:
            continue
        pos = np.array([np.interp(t_s, e.t_s, e.states_enu[:, k]) for k in range(3)])
        out.append((e.entity_id, e.entity_class, pos))
    return out


def _range_bearing(pos: np.ndarray) -> tuple[float, float]:
    return float(np.linalg.norm(pos)), float(math.atan2(pos[0], pos[1]))


def _bin_of(range_m: float) -> str:
    for lo, hi in zip(RANGE_BINS_M, RANGE_BINS_M[1:], strict=False):
        if lo <= range_m < hi:
            return f"{int(lo)}-{int(hi)}m"
    return f">{int(RANGE_BINS_M[-1])}m"


@dataclass
class ScenarioRun:
    scenario_id: str
    family: str
    t_event_s: float | None
    scan_times: list[float] = field(default_factory=list)
    forecasts: list[list] = field(default_factory=list)  # per scan: list[ForecastResult]
    hits: dict = field(default_factory=dict)  # (class, bin) -> [n_detected, n_present]
    false_plots: int = 0
    n_scans: int = 0


def run_scenario(scenario: Scenario, cfg: E1Config, rng: np.random.Generator) -> ScenarioRun:
    radar, chain_cfg = cfg.radar(), ImageProcChainConfig()
    tracker = MultiTargetTracker(rng=rng, config=tracker_config(cfg.scan_hz))
    noise_cv = CVProcessNoiseConfig(sigma_a_mps2=cfg.sigma_a_mps2)
    dt = 1.0 / cfg.scan_hz
    n_scans = int(round(scenario.spec.duration_s * cfg.scan_hz))
    events = [e for e in scenario.hazard_events if e.hazard_type == "H1"]
    run = ScenarioRun(
        scenario_id=scenario.spec.scenario_id,
        family=scenario.spec.family,
        t_event_s=min((e.t_event_s for e in events), default=None),
        n_scans=n_scans,
    )
    gate_az = math.radians(cfg.gate_azimuth_deg)
    for scan in range(n_scans):
        t_s = scan * dt
        frame = render_radar_frame(scenario, t_s, rng, radar, scan)
        plots = radar_frame_to_plots(frame, chain_cfg)

        matched_plots: set[int] = set()
        for _eid, cls, pos in _truth_at(scenario, t_s):
            r_m, az = _range_bearing(pos)
            if r_m > cfg.range_max_m:
                continue  # off the grid: not a miss, just not observable
            key = (cls, _bin_of(r_m))
            cell = run.hits.setdefault(key, [0, 0])
            cell[1] += 1
            for i, p in enumerate(plots):
                d_az = abs((p.azimuth_rad - az + math.pi) % (2 * math.pi) - math.pi)
                if abs(p.range_m - r_m) <= cfg.gate_range_m and d_az <= gate_az:
                    cell[0] += 1
                    matched_plots.add(i)
                    break
        run.false_plots += len(plots) - len(matched_plots)

        tracks = tracker.update(plots, t_s)
        run.scan_times.append(t_s)
        run.forecasts.append(
            [forecast_cv(tr, cfg.horizons_s, noise_cv) for tr in tracks if tr.status != "tentative"]
        )
    return run


# ------------------------------------------------------------------- arm 3: operating curve


def _risk_config(p_raise: float, cfg: E1Config) -> RiskConfig:
    """One scalar moves: every tier's p_raise, with p_clear kept at 0.6 of it.

    `mean_path` is NOT used: it makes p_event binary, so every threshold in (0, 1) gives the
    same answer and the operating curve is a flat line (measured 2026-12-05 before this change).
    """
    p_clear = 0.6 * p_raise
    # k_raise, m_clean and min_hold_scans are counted in SCANS. They were measured at 2 Hz, so
    # at any other rate they are rescaled to the same wall-clock window (airews.eval.scan_rate):
    # identity at 2 Hz, so this run reproduces E1-radar-centre bit for bit.
    tiers = tuple(
        TierConfig(
            level,
            horizon_s=h,
            p_raise=p_raise,
            p_clear=p_clear,
            k_raise=rescale_scans(k, cfg.scan_hz),
        )
        for level, h, k in zip(
            ("advisory", "caution", "warning"), (60.0, 30.0, 10.0), (2, 2, 1), strict=True
        )
    )
    return RiskConfig(
        tiers=tiers,
        m_clean=rescale_scans(3, cfg.scan_hz),
        min_hold_scans=rescale_scans(3, cfg.scan_hz),
        method="monte_carlo",
        n_samples=cfg.mc_samples,
        time_step_s=cfg.mc_time_step_s,
    )


def replay_risk(
    run: ScenarioRun, volume, p_raise: float, cfg: E1Config, mc_seed: int
) -> tuple[list[bool], int]:
    """Re-run the risk engine over cached forecasts. Returns (alert-active trace, n alerts).

    `mc_seed` depends on the scenario only, never on `p_raise`, so every operating point sees
    the same Monte-Carlo draws and the curve is a paired comparison rather than nine noisy ones.
    """
    engine = RiskEngine(
        config=_risk_config(p_raise, cfg), rng=np.random.default_rng([cfg.seed, mc_seed])
    )
    active: list[bool] = []
    n_alerts = 0
    for t_s, forecasts in zip(run.scan_times, run.forecasts, strict=True):
        raised = False
        for fc in forecasts:
            assessment, alert = engine.assess(fc, volume, t_s)
            if SEVERITY[assessment.alert_level] > 0:
                raised = True
            if alert is not None:
                n_alerts += 1
        active.append(raised)
    return active, n_alerts


def hash_seed(scenario_id: str) -> int:
    """Stable small integer per scenario id (so Monte-Carlo draws repeat across runs)."""
    return int(hashlib.sha256(scenario_id.encode()).hexdigest()[:8], 16)


def h1_curve(
    runs: list[ScenarioRun], volume, cfg: E1Config, rng: np.random.Generator
) -> list[dict]:
    from airews.eval.metrics import lead_time_s

    event_runs = [r for r in runs if r.t_event_s is not None]
    benign_runs = [r for r in runs if r.t_event_s is None]
    benign_hours = sum(len(r.scan_times) / cfg.scan_hz for r in benign_runs) / 3600.0
    # A lead of L seconds is impossible where the event happens less than L seconds into the
    # run, no matter how good the chain is. Report that ceiling next to the measured recall.
    ceiling_20s = (
        sum(1 for r in event_runs if (r.t_event_s or 0.0) >= 20.0) / len(event_runs)
        if event_runs
        else None
    )
    rows = []
    for p_raise in cfg.p_raise_grid:
        leads: list[float] = []
        detected = 0
        for r in event_runs:
            active, _ = replay_risk(r, volume, p_raise, cfg, hash_seed(r.scenario_id))
            lead = lead_time_s(r.t_event_s, r.scan_times, active)
            if lead is not None:
                detected += 1
                leads.append(lead)
        false_alerts = sum(
            replay_risk(r, volume, p_raise, cfg, hash_seed(r.scenario_id))[1] for r in benign_runs
        )
        per_scenario_recall = [1.0] * detected + [0.0] * (len(event_runs) - detected)
        ci = bootstrap_ci(per_scenario_recall, rng) if event_runs else None
        rows.append(
            {
                "p_raise": p_raise,
                "n_event_scenarios": len(event_runs),
                "h1_recall": detected / len(event_runs) if event_runs else None,
                "h1_recall_ci95_over_scenarios": [ci[1], ci[2]] if ci else None,
                "lead_time_s_median": float(np.median(leads)) if leads else None,
                "lead_time_s_p25_p75": (
                    [float(np.percentile(leads, 25)), float(np.percentile(leads, 75))]
                    if leads
                    else None
                ),
                "recall_at_lead_ge_20s": (
                    sum(1 for x in leads if x >= 20.0) / len(event_runs) if event_runs else None
                ),
                "max_possible_recall_at_lead_ge_20s": ceiling_20s,
                "benign_hours": benign_hours,
                "false_alerts": false_alerts,
                "false_alerts_per_hour": false_alerts / benign_hours if benign_hours else None,
            }
        )
    return rows


# --------------------------------------------------------------------------------- driver


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "experiments" / "E1" / "final.json")
    ap.add_argument("--n-scenarios", type=int, default=None)
    ap.add_argument(
        "--p-raise-grid",
        type=str,
        default=None,
        help=(
            "comma-separated operating points, replacing the default grid. Refining a grid is "
            "a NEW experiment with its own pre-registration, never a re-read of an old curve."
        ),
    )
    ap.add_argument("--noise-frames", type=int, default=None)
    ap.add_argument(
        "--set-id", default=None, help="scenario set id (changes the set hash and the ids)"
    )
    ap.add_argument(
        "--exp-id",
        default=None,
        help="experiment id written into the output; defaults to E1. The 2026-12-05 "
        "E1-radar-centre run predates this flag, so its output carries exp_id 'E1' and its "
        "frozen operating point records the directory name instead (see that run's "
        "freeze_operating_point.py).",
    )
    ap.add_argument(
        "--volume-center",
        type=float,
        nargs=2,
        default=None,
        metavar=("EAST_M", "NORTH_M"),
        help="protected-volume centre in ENU metres; '0 0' puts it on the radar itself",
    )
    ap.add_argument(
        "--scan-hz",
        type=float,
        default=None,
        help="radar scan rate. Every scan-counted parameter (tier k_raise, m_clean, "
        "min_hold_scans, the tracker's hit/miss counts) is rescaled to the same wall-clock "
        "window as the 2 Hz baseline, so the rate is a sampling choice and not a silent "
        "retuning of the risk engine. See airews.eval.scan_rate.",
    )
    ap.add_argument(
        "--sc7-only",
        action="store_true",
        help="run only the SC7 arm (cheap); use for a larger-sample follow-up",
    )
    a = ap.parse_args()
    # One scenario-set config built from all the overrides at once: setting them in sequence
    # silently dropped the earlier ones.
    set_kwargs: dict = {}
    if a.n_scenarios is not None:
        set_kwargs["n_scenarios"] = a.n_scenarios
    if a.set_id is not None:
        set_kwargs["set_id"] = a.set_id
    if a.volume_center is not None:
        set_kwargs["volume_center_en_m"] = (float(a.volume_center[0]), float(a.volume_center[1]))
    cfg_kwargs: dict = {"scenarios": ScenarioSetConfig(**set_kwargs)}
    if a.p_raise_grid:
        grid = tuple(float(x) for x in a.p_raise_grid.split(","))
        if sorted(grid) != list(grid) or len(set(grid)) != len(grid):
            raise SystemExit("--p-raise-grid must be strictly increasing and unique")
        cfg_kwargs["p_raise_grid"] = grid
    if a.exp_id is not None:
        cfg_kwargs["exp_id"] = a.exp_id
    if a.noise_frames is not None:
        cfg_kwargs["n_noise_frames"] = a.noise_frames
    if a.scan_hz is not None:
        cfg_kwargs["scan_hz"] = a.scan_hz
    cfg = E1Config(**cfg_kwargs)

    t0 = time.time()
    rng = np.random.default_rng(cfg.seed)
    sc7 = run_sc7(cfg, rng)
    print(
        f"SC7: empirical Pfa {sc7['empirical_pfa']:.3e} nominal {sc7['nominal_pfa']:.1e} "
        f"CI {sc7['ci95'][0]:.3e}..{sc7['ci95'][1]:.3e} pass={sc7['sc7_pass']} | "
        f"false plots/frame {sc7['false_plots_per_frame']:.3f}",
        flush=True,
    )

    if a.sc7_only:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(
            json.dumps(
                {
                    "exp_id": cfg.exp_id + "-sc7",
                    "git_commit": git_commit(),
                    "n_noise_frames": cfg.n_noise_frames,
                    "radar_config_ref": cfg.scenarios.radar_config_ref,
                    "range_max_m": cfg.range_max_m,
                    "sc7": sc7,
                },
                indent=2,
            )
        )
        for name, r in sc7["by_region"].items():
            print(
                f"  {name:14s} pfa {r['empirical_pfa']:.3e} "
                f"CI {r['ci95'][0]:.3e}..{r['ci95'][1]:.3e} within={r['within_ci']} "
                f"cells {r['cells']:,}"
            )
        print(f"wrote {a.out}")
        return

    runs: list[ScenarioRun] = []
    volume = cfg.scenarios.protected_volume()
    for i in range(cfg.scenarios.n_scenarios):
        scenario = generate_scenario(i, cfg.scenarios)
        runs.append(run_scenario(scenario, cfg, np.random.default_rng([cfg.seed, i])))
        if (i + 1) % 25 == 0:
            print(f"  {i + 1}/{cfg.scenarios.n_scenarios} scenarios", flush=True)

    merged: dict = {}
    for r in runs:
        for key, (det, present) in r.hits.items():
            cell = merged.setdefault(key, [0, 0])
            cell[0] += det
            cell[1] += present
    pd_rows = {
        f"{cls}|{bin_}": {"pd": d / n if n else None, "truth_scans": n}
        for (cls, bin_), (d, n) in sorted(merged.items())
    }
    total_scans = sum(r.n_scans for r in runs)
    out = {
        "exp_id": cfg.exp_id,
        "git_commit": git_commit(),
        "config": cfg.as_dict(),
        "config_hash": config_hash(cfg.as_dict()),
        "scenario_set_hash": cfg.scenarios.config_hash(),
        "sc7": sc7,
        "detection": {
            "pd_by_class_and_range": pd_rows,
            "false_plots_per_frame": sum(r.false_plots for r in runs) / total_scans,
            "frames": total_scans,
        },
        "h1_operating_curve": h1_curve(runs, volume, cfg, np.random.default_rng(cfg.seed + 1)),
        "not_run": [
            "IMM baseline (ADR-006 Section 4c): SC2's comparison arm does not exist",
            "plot-level shortcut arm (sensor/ is empty): frame-vs-shortcut agreement unmeasured",
            "families S5-S8",
        ],
        "runtime_s": round(time.time() - t0, 1),
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=2))
    print("\nPd by class and range (truth scans in brackets):")
    for k, v in pd_rows.items():
        if v["truth_scans"] >= 20:
            print(f"  {k:28s} {v['pd']:.3f}  [{v['truth_scans']}]")
    print(f"false plots/frame in scenarios: {out['detection']['false_plots_per_frame']:.3f}")
    print("\np_raise  H1 recall  lead>=20s  median lead  false alerts/h")
    for row in out["h1_operating_curve"]:
        ml = f"{row['lead_time_s_median']:.1f}" if row["lead_time_s_median"] else "-"
        print(
            f"  {row['p_raise']:<7.3f} {row['h1_recall']:.3f}      "
            f"{row['recall_at_lead_ge_20s']:.3f}       {ml:>6s}        "
            f"{row['false_alerts_per_hour']:.2f}"
        )
    print(f"\nwrote {a.out} in {out['runtime_s']} s")


if __name__ == "__main__":
    main()
