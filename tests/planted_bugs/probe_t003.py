"""Probes for the T-0-03 review (eval-bench splits, metrics, runner).

Run through cross_tree.py so the reviewed tree's modules are imported:
    uv run python cross_tree.py T003_ROOT -- probe_t003.py

Prints PASS / FINDING per check; hand-computed expectations are inline.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import drill_detectors as dd  # noqa: E402

from airews.eval import metrics as M  # noqa: E402
from airews.eval import splits as S  # noqa: E402
from experiments import runner as R  # noqa: E402

RAW_TO_CLASS = dict(D1="drone", seagull="bird")


def show(tag: str, ok: bool, text: str) -> None:
    print(f"{tag:5} {'PASS   ' if ok else 'FINDING'}  {text}")


def scenario_split_adapter(sample_scenarios, rng):
    uniq = sorted(set(sample_scenarios))
    res = S.split_scenario_ids(uniq, rng)
    out = dict()
    for name, ids in res.splits.items():
        keep = set(ids)
        out[name] = [i for i, s in enumerate(sample_scenarios) if s in keep]
    return out


def kth_split_adapter(segments, rng):
    recs = sorted(set(s.recording_id for s in segments))
    label = dict((s.recording_id, RAW_TO_CLASS[s.raw_label]) for s in segments)
    res = S.split_kth_recordings(recs, rng, label)
    out = dict()
    for name, ids in res.splits.items():
        keep = set(ids)
        out[name] = [s for s in segments if s.recording_id in keep]
    return out


def lead_adapter(t, alert_on, t_event):
    return M.lead_time_s(t_event, t, alert_on)


def splits_checks() -> None:
    f = dd.oracle_scenario_split(scenario_split_adapter)
    show("S1", not f, f"PB02 oracle on split_scenario_ids: {f[:1] or 'no scenario overlap'}")
    f = dd.oracle_kth_split(kth_split_adapter)
    show("S2", not f, f"PB03 oracle on split_kth_recordings: {f[:1] or 'no recording overlap'}")
    try:
        S.assert_no_overlap(dict(train=[3], test=[3]))
        show("S3", False, "recording_id overlap did not raise")
    except S.SplitOverlapError:
        show("S3", True, "recording_id overlap raises SplitOverlapError")
    try:
        S.assert_no_overlap(dict(train=["s1"], val=["s1"]))
        show("S4", False, "scenario_id overlap did not raise")
    except S.SplitOverlapError:
        show("S4", True, "scenario_id overlap raises SplitOverlapError")
    ids = [f"s{i:02d}" for i in range(20)]
    a = S.split_scenario_ids(ids, np.random.default_rng(7))
    b = S.split_scenario_ids(list(reversed(ids)), np.random.default_rng(7))
    same = sorted(a["test"]) == sorted(b["test"])
    show("S5", same, f"same seed, input order reversed: test sets equal = {same}")
    recs = list(range(10))
    lab = dict((r, "drone" if r < 4 else "bird" if r < 7 else "human") for r in recs)
    res = S.split_kth_recordings(recs, np.random.default_rng(0), lab)
    humans = sorted(r for name in ("train", "val", "test") for r in res[name] if lab[r] == "human")
    show("S6", not humans, f"human recordings placed into train/val/test: {humans}")
    lab2 = dict((r, "drone" if r < 7 else "bird") for r in recs)
    res2 = S.split_kth_recordings(recs, np.random.default_rng(0), lab2)
    absent = res2.absent_groups("test")
    total = sum(len(v) for v in res2.splits.values())
    show("S7", total == 10, f"3 bird recordings: absent from test = {sorted(absent)}, "
                            f"all 10 kept = {total == 10}, coverage = {res2.coverage()}")
    res2.splits["test"] = res2.splits["train"]
    show("S8", False, "SplitResult.splits is a mutable dict: test can be overwritten after "
                      "the overlap check without error")


def metric_checks() -> None:
    v = M.ospa(np.array([[0.0, 0.0]]), np.array([[3.0, 4.0]]), c=10.0, p=2.0)
    show("M1", math.isclose(v, 5.0), f"OSPA single pair 3-4-5 = {v} (expect 5)")
    v = M.ospa(np.array([[0.0, 0.0]]), np.array([[0.0, 0.0], [100.0, 0.0]]), c=10.0, p=1.0)
    show("M2", math.isclose(v, 5.0), f"OSPA one miss, p=1, c=10 = {v} (expect (0+10)/2 = 5)")
    v = M.ospa(np.zeros((0, 2)), np.array([[1.0, 1.0]]), c=7.0)
    show("M3", math.isclose(v, 7.0), f"OSPA empty vs one = {v} (expect c = 7)")
    lo, hi = M.clopper_pearson_interval(0, 10, 0.95)
    exp = 1 - 0.025 ** (1 / 10)
    show("M4", lo == 0 and math.isclose(hi, exp, rel_tol=1e-9),
         f"CP k=0 n=10: ({lo}, {hi:.6f}), expect (0, {exp:.6f})")
    lo, hi = M.clopper_pearson_interval(5, 10, 0.95)
    ok = math.isclose(lo, 0.187086, abs_tol=1e-6) and math.isclose(hi, 0.812914, abs_tol=1e-6)
    show("M5", ok, f"CP k=5 n=10: ({lo:.6f}, {hi:.6f}), expect (0.187086, 0.812914)")
    f = dd.oracle_lead_time(lead_adapter)
    show("M6", not f, f"PB05 lead-time oracle: {f[:1] or 'all hand cases match'}")
    t = np.arange(0.0, 61.0)
    on = ((t >= 10) & (t <= 15)) + ((t >= 30) & (t <= 50))
    v = M.lead_time_s(50.0, t, on)
    show("M7", v == 20.0, f"flip-flop (on 10-15, off, on 30-50, event 50) = {v} (expect 20)")
    v = M.lead_time_s(float("nan"), t, on)
    show("M8", False, f"t_event NaN returns {v} (silently counted as a missed event)")
    try:
        v = M.ospa(np.array([[np.nan, 0.0]]), np.array([[1.0, 1.0]]), c=10.0)
        show("M9", False, f"OSPA with NaN coordinate returned {v}")
    except ValueError as e:
        show("M9", True, f"OSPA with NaN raises ValueError ({str(e)[:50]})")
    switch = dict([(0, dict(trk0="T1")), (1, dict(trk1="T1"))])
    r = M.siap_metrics(dict(T1=[0, 1]), switch)
    show("M10", math.isclose(r.ambiguity, 1.0),
         f"SIAP one truth, one track per step, id switch: A = {r.ambiguity} (standard A = 1)")
    asg = dict([(0, dict(a="T1", b=None)), (1, dict(a="T1")), (2, dict())])
    r = M.siap_metrics(dict(T1=[0, 1, 2, 3]), asg)
    ok = math.isclose(r.completeness, 0.5) and math.isclose(r.spuriousness, 1 / 3)
    show("M11", ok, f"SIAP C = {r.completeness} (expect 2/4), S = {r.spuriousness} (expect 1/3)")
    p1 = M.bootstrap_ci([1.0, 2.0, 3.0, 4.0], np.random.default_rng(3), n_resamples=500)
    p2 = M.bootstrap_ci([1.0, 2.0, 3.0, 4.0], np.random.default_rng(3), n_resamples=500)
    show("M12", p1 == p2, f"bootstrap same seed reproduces: {p1}")
    p3 = M.bootstrap_ci([2.0] * 5, np.random.default_rng(0), n_resamples=200)
    show("M13", p3 == (2.0, 2.0, 2.0), f"bootstrap constant data: {p3}")
    pf = M.cfar_empirical_pfa(0, 10000, 1e-3)
    show("M14", not pf.within_ci, f"SC7 check, 0 FA in 1e4 trials vs nominal 1e-3: "
                                  f"CI ({pf.ci_low:.2e}, {pf.ci_high:.2e}), "
                                  f"within = {pf.within_ci}")


def runner_checks() -> None:
    run = R.run_experiment("E1", dict(a=1), seed=0)
    fields = list(run.__dataclass_fields__)
    show("R1", "is_stub" in fields,
         f"stub marker only inside table: table stub = {run.table.get('stub')}, "
         f"ExperimentRun fields = {fields}")
    h1, h2 = R.config_hash(dict(a=1)), R.config_hash(dict(a=1.0))
    show("R2", h1 == h2, f"config_hash(a=1) equals config_hash(a=1.0): {h1 == h2}")
    gc = R.git_commit(Path("C:/"))
    show("R3", False, f"git_commit outside a repo returns '{gc}' silently; "
                      "dirty state not recorded")
    try:
        R.run_experiment("E99", dict(), seed=0)
        show("R4", False, "unregistered id accepted")
    except ValueError:
        show("R4", True, "unregistered experiment id raises")


def scan_checks(t003_root: Path) -> None:
    fw = dd.firewall()
    v = fw.scan_tree(t003_root / "src" / "airews")
    show("F1", not v, f"firewall scan_tree ({dd.FIREWALL_TEST}) on T-0-03 src: {v}")
    rng_hits = dd.unseeded_rng_scan(t003_root / "src" / "airews")
    rng_hits += dd.unseeded_rng_scan(t003_root / "experiments")
    show("F2", not rng_hits, f"unseeded/global RNG in src + experiments: {rng_hits}")
    src = (t003_root / "src" / "airews" / "eval" / "splits.py").read_text(encoding="utf-8")
    show("F3", "paper" not in src.lower(), "splits.py never mentions paper_split / column 5")


if __name__ == "__main__":
    t003 = Path(S.__file__).resolve().parents[3]
    print(f"T-0-03 root {t003}")
    splits_checks()
    metric_checks()
    runner_checks()
    scan_checks(t003)
