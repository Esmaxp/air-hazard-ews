"""Labelled tracks for the radar class experiment. The only place truth meets tracker output.

`airews.classify.radar_kinematic` computes features and cannot see a label; this module runs
the chain, associates each published track with a truth entity, and attaches the class. It
lives in `eval/` because that is the only package allowed to read truth (CLAUDE.md rule 3), and
the association is the step that needs it.

**Three things that make the labels trustworthy, or say when they are not.**

1. **Association is gated and checked for purity.** A track is matched to the nearest truth
   entity within `ASSOCIATION_GATE_M`. If a track's nearest entity *changes* over its life it
   has crossed between two objects, so it is kept with `purity < 1.0` recorded and excluded
   from training below `MIN_PURITY`. Silently majority-voting a contaminated track would put a
   bird's kinematics under a drone's label.
2. **Unmatched tracks are kept as a count, not dropped quietly.** A confirmed track with no
   truth entity in the gate is a false track; `n_unmatched` reports them, because "the
   classifier never sees false tracks" is a limitation of the training set, not a fact about
   the world.
3. **Split by `scenario_id`** (rule 6), never by track and never by scan. Two tracks of the
   same scenario share a seed, a geometry and a noise realisation.

**Circularity, up front (rule 12).** Generator and model share every assumption here. Anything
measured on this dataset is a method demonstration, not a statement about real drones or birds.
The generator's own ranges already say how far it can go: the slow pair (drone, bird) and the
powered pair (helicopter, fixed-wing) do not overlap in speed, while **within** each pair the
overlap is almost complete and 5 dB of RCS is the whole separator (ADR-011 added the helicopter
class on 2026-12-05 and deliberately kept its speed range overlapping fixed-wing's).

Assumptions:
- [A] The association gate is `60 m + 1.5 s * speed`, in the HORIZONTAL plane. Horizontal
  because no elevation is measured anywhere in this chain, so a track's z is always 0 while a
  manned aircraft flies at 200-420 m; speed-dependent because the gate is really about tracker
  lag, and 90 m/s covers 45 m in one 2 Hz scan. Narrow enough that two entities rarely both
  fall inside it; where they do, the purity check catches it.
- [A] Only `confirmed` and `coasting` tracks are collected. A tentative track is by definition
  not yet believed, and the live source never forecasts or alarms on one either.
- [A] SNR comes from the plots of the current scan joined by `plot_id`. A coasting scan has no
  plot, so it contributes no SNR - which is correct, not missing data.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from airews.classify.radar_kinematic import (
    FEATURE_NAMES,
    TrackObservation,
    extract_features,
)
from airews.eval.e1 import E1Config, _truth_at
from airews.eval.scan_rate import tracker_config
from airews.frames.render import render_radar_frame
from airews.imgproc.chain import ImageProcChainConfig, radar_frame_to_plots
from airews.scenario.generate import ScenarioSetConfig, generate_scenario
from airews.track.tracker import MultiTargetTracker

# HORIZONTAL only, and this is not a style choice. The radar frame is range x azimuth with no
# elevation measurement, so a track's z never leaves 0 while a manned aircraft flies at 200-420 m.
# A 3-D gate was tried first and silently rejected every manned aircraft: a track at (340, 157, 0)
# against truth at (244, 118, 260) is 281 m away in 3-D and 104 m in the plane.
ASSOCIATION_GATE_M = 60.0
# ...and the gate has to grow with speed, because the gate is really about tracker lag. A manned
# aircraft at 90 m/s moves 45 m in one 2 Hz scan, so a fixed 60 m would reject it on lag alone.
ASSOCIATION_GATE_PER_MPS_S = 1.5
MIN_PURITY = 1.0  # [A] only perfectly pure tracks train; impure ones are reported, not deleted
# [A] A scan where two or more truth entities sat inside the track's gate is an ambiguous
# association. Any of them makes the label a guess, so the default admits none.
MAX_AMBIGUOUS_FRACTION = 0.0
MIN_OBSERVATIONS = 4


@dataclass
class _Collected:
    observations: list[TrackObservation] = field(default_factory=list)
    entity_ids: list[str] = field(default_factory=list)
    classes: list[str] = field(default_factory=list)
    distances: list[float] = field(default_factory=list)
    ambiguous: list[bool] = field(default_factory=list)
    hits: int = 0
    age_scans: int = 0


def associate(
    scenario: Any, t_s: float, tracks: list[Any]
) -> dict[int, tuple[str, str, float, int]]:
    """One-to-one track->entity assignment for a scan: `track_id -> (entity_id, class, d)`.

    **Exclusive, not per-track nearest**, and that mattered. Independent nearest-neighbour let
    a 90 m/s track - whose own gate is wide precisely because it is fast - claim a nearby slow
    drone and be labelled `drone` at RCS +8.6 dBsm. Purity could not catch it, because the
    track matched the *wrong* entity consistently rather than switching. Greedy global
    assignment on sorted distance fixes it: the manned entity is the closest thing to the fast
    track, so it wins the pair and the drone is left for its own track.

    Exclusivity has its own failure, and it is reported rather than hidden: when the tracker
    FRAGMENTS one entity into two tracks, the second fragment cannot have the entity and is
    pushed onto whatever else is in its gate. So each match also carries `n_in_gate`, the
    number of entities that were candidates, and a track whose matches were ever ambiguous is
    excluded from training by `MAX_AMBIGUOUS_FRACTION` - the same shape as the purity check,
    for the same reason: a wrong label is worse than a missing one.
    """
    truth = list(_truth_at(scenario, t_s))
    pairs: list[tuple[float, int, str, str]] = []
    for tr in tracks:
        xy = np.asarray(tr.state_mean[:2], dtype=float)
        speed = float(np.linalg.norm(np.asarray(tr.state_mean[3:5], dtype=float)))
        gate = ASSOCIATION_GATE_M + ASSOCIATION_GATE_PER_MPS_S * max(speed, 0.0)
        for eid, cls, pos in truth:
            d = float(np.linalg.norm(np.asarray(pos, dtype=float)[:2] - xy))
            if d <= gate:
                pairs.append((d, int(tr.track_id), eid, cls))
    n_in_gate: dict[int, int] = {}
    for _d, tid, _eid, _cls in pairs:
        n_in_gate[tid] = n_in_gate.get(tid, 0) + 1
    out: dict[int, tuple[str, str, float, int]] = {}
    used_entities: set[str] = set()
    for d, tid, eid, cls in sorted(pairs, key=lambda x: (x[0], x[1], x[2])):
        if tid in out or eid in used_entities:
            continue
        out[tid] = (eid, cls, d, n_in_gate[tid])
        used_entities.add(eid)
    return out


def collect_scenario(
    scenario_index: int, set_cfg: ScenarioSetConfig, cfg: E1Config
) -> dict[str, Any]:
    """Run one scenario and return its labelled tracks plus the counts that qualify them."""
    scenario = generate_scenario(scenario_index, set_cfg)
    rng = np.random.default_rng([cfg.seed, scenario_index])
    radar, chain_cfg = cfg.radar(), ImageProcChainConfig()
    tracker = MultiTargetTracker(rng=rng, config=tracker_config(cfg.scan_hz))
    dt = 1.0 / cfg.scan_hz
    n_scans = int(round(scenario.spec.duration_s * cfg.scan_hz))

    collected: dict[int, _Collected] = {}
    n_unmatched_scans = 0
    for scan in range(n_scans):
        t_s = scan * dt
        frame = render_radar_frame(scenario, t_s, rng, radar, scan)
        plots = radar_frame_to_plots(frame, chain_cfg)
        snr_of = {p.plot_id: float(p.snr_db) for p in plots}

        # [A] tentative tracks are not collected: not yet believed, and the live source does
        # not forecast or alarm on one either.
        believed = [tr for tr in tracker.update(plots, t_s) if tr.status != "tentative"]
        matches = associate(scenario, t_s, believed)
        for tr in believed:
            match = matches.get(int(tr.track_id))
            if match is None:
                n_unmatched_scans += 1
                continue
            eid, cls, d_m, n_in_gate = match
            c = collected.setdefault(tr.track_id, _Collected())
            # Only a plot seen on THIS scan carries SNR; a coasting scan has none.
            snr = next(
                (snr_of[pid] for pid in reversed(tr.source_plot_ids) if pid in snr_of), None
            )
            c.observations.append(
                TrackObservation(
                    t_s=float(tr.t_s),
                    state_mean=tuple(float(v) for v in tr.state_mean),  # type: ignore[arg-type]
                    snr_db=snr,
                )
            )
            c.entity_ids.append(eid)
            c.classes.append(cls)
            c.distances.append(d_m)
            c.ambiguous.append(n_in_gate > 1)
            c.hits, c.age_scans = int(tr.hits), int(tr.age_scans)

    rows: list[dict[str, Any]] = []
    for track_id, c in sorted(collected.items()):
        if len(c.observations) < MIN_OBSERVATIONS:
            continue
        counts: dict[str, int] = {}
        for eid in c.entity_ids:
            counts[eid] = counts.get(eid, 0) + 1
        dominant_eid = max(sorted(counts), key=lambda k: counts[k])
        purity = counts[dominant_eid] / len(c.entity_ids)
        label = c.classes[c.entity_ids.index(dominant_eid)]
        rows.append(
            {
                "scenario_id": scenario.spec.scenario_id,
                "family": scenario.spec.family,
                "track_id": track_id,
                "label": label,
                "purity": purity,
                "ambiguous_fraction": sum(c.ambiguous) / len(c.ambiguous),
                "assoc_distance_mean_m": float(np.mean(c.distances)),
                "trainable": (
                    purity >= MIN_PURITY
                    and sum(c.ambiguous) / len(c.ambiguous) <= MAX_AMBIGUOUS_FRACTION
                ),
                "n_obs": len(c.observations),
                "n_obs_with_snr": sum(1 for o in c.observations if o.snr_db is not None),
                "features": extract_features(
                    c.observations, hits=c.hits, age_scans=c.age_scans
                ),
            }
        )
    return {
        "scenario_id": scenario.spec.scenario_id,
        "family": scenario.spec.family,
        "n_scans": n_scans,
        "n_unmatched_track_scans": n_unmatched_scans,
        "tracks": rows,
    }


def build_dataset(
    set_cfg: ScenarioSetConfig | None = None,
    cfg: E1Config | None = None,
    *,
    progress_every: int = 25,
) -> dict[str, Any]:
    set_cfg = set_cfg or ScenarioSetConfig()
    cfg = cfg or E1Config(scenarios=set_cfg)
    scenarios, rows = [], []
    for i in range(set_cfg.n_scenarios):
        out = collect_scenario(i, set_cfg, cfg)
        scenarios.append(
            {k: v for k, v in out.items() if k != "tracks"} | {"n_tracks": len(out["tracks"])}
        )
        rows.extend(out["tracks"])
        if progress_every and (i + 1) % progress_every == 0:
            print(f"  {i + 1}/{set_cfg.n_scenarios} scenarios", flush=True)

    labels: dict[str, int] = {}
    trainable_labels: dict[str, int] = {}
    impure = ambiguous = 0
    for r in rows:
        labels[r["label"]] = labels.get(r["label"], 0) + 1
        if r["trainable"]:
            trainable_labels[r["label"]] = trainable_labels.get(r["label"], 0) + 1
        impure += int(r["purity"] < MIN_PURITY)
        ambiguous += int(r["ambiguous_fraction"] > MAX_AMBIGUOUS_FRACTION)
    return {
        "scenario_set_id": set_cfg.set_id,
        "scenario_set_hash": set_cfg.config_hash(),
        "scan_hz": cfg.scan_hz,
        "feature_names": list(FEATURE_NAMES),
        "association_gate_m": ASSOCIATION_GATE_M,
        "min_purity": MIN_PURITY,
        "max_ambiguous_fraction": MAX_AMBIGUOUS_FRACTION,
        "min_observations": MIN_OBSERVATIONS,
        "counts": {
            "n_tracks": len(rows),
            "n_impure_tracks": impure,
            "n_ambiguous_tracks": ambiguous,
            "n_trainable_tracks": sum(trainable_labels.values()),
            "trainable_labels": trainable_labels,
            "n_unmatched_track_scans": sum(
                s["n_unmatched_track_scans"] for s in scenarios
            ),
            "labels": labels,
        },
        "scenarios": scenarios,
        "tracks": rows,
    }


def split_by_scenario(
    rows: list[dict[str, Any]],
    seed: int,
    fractions: dict[str, float] | None = None,
    *,
    ood_families: tuple[str, ...] = (),
) -> dict[str, list[dict[str, Any]]]:
    """Split the SCENARIOS (rule 6), never the tracks, via the project's own splitter.

    `eval.splits.split_scenario_ids` is reused rather than reimplemented: it stratifies by
    motion family and can hold whole families out for the OOD arm (rule 12's cross-family
    requirement). Note its recorded property - the manifest depends on the key order of
    `fractions`, because largest-remainder ties break by position - so the order here is
    fixed and must not be reordered casually.
    """
    from airews.eval.splits import split_scenario_ids

    fractions = fractions or {"train": 0.7, "val": 0.15, "test": 0.15}
    by_id = {r["scenario_id"]: r["family"] for r in rows}
    result = split_scenario_ids(
        sorted(by_id),
        np.random.default_rng(seed),
        fractions,
        family_of_id=by_id,
        ood_families=ood_families,
    )
    where = {sid: name for name, ids in result.splits.items() for sid in ids}
    out: dict[str, list[dict[str, Any]]] = {name: [] for name in result.splits}
    for r in rows:
        out[where[r["scenario_id"]]].append(r)
    seen: dict[str, str] = {}
    for name, part in out.items():
        for r in part:
            prior = seen.setdefault(r["scenario_id"], name)
            if prior != name:  # pragma: no cover - the splitter must make this impossible
                raise AssertionError(f"scenario {r['scenario_id']} spans {prior} and {name}")
    return out


def main() -> None:  # pragma: no cover - thin CLI
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--set-id", default="P1-v1")
    ap.add_argument("--n-scenarios", type=int, default=200)
    ap.add_argument("--scan-hz", type=float, default=2.0)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    set_cfg = ScenarioSetConfig(set_id=a.set_id, n_scenarios=a.n_scenarios)
    data = build_dataset(set_cfg, E1Config(scenarios=set_cfg, scan_hz=a.scan_hz))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(data), encoding="utf-8")
    c = data["counts"]
    print(f"{c['n_tracks']} tracks, labels {c['labels']}")
    print(f"impure {c['n_impure_tracks']}, unmatched track-scans {c['n_unmatched_track_scans']}")
    print(f"wrote {a.out}")


if __name__ == "__main__":  # pragma: no cover
    main()


__all__ = [
    "ASSOCIATION_GATE_M",
    "MIN_OBSERVATIONS",
    "MIN_PURITY",
    "build_dataset",
    "collect_scenario",

    "split_by_scenario",
]
