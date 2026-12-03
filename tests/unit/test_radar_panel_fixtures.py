"""The known-target fixtures must pass: every 'detect' target is found once within one
grid cell, and every 'miss' target is a documented detection-range limit (so a change
to the limit is noticed instead of silently drifting)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "eval_radar_panel.py"


def _load():
    spec = importlib.util.spec_from_file_location("eval_radar_panel", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_known_target_fixtures_pass(monkeypatch, capsys):
    mod = _load()
    monkeypatch.setattr("sys.argv", ["eval_radar_panel.py"])
    assert mod.main() == 0
    out = capsys.readouterr().out
    assert "documented limit" in out and "FAIL" not in out


def test_a_moved_limit_or_wrong_position_fails_control_arm(monkeypatch, capsys, tmp_path):
    """Control: if the chain's behaviour differed from a fixture, main() must return 1."""
    import json

    mod = _load()
    bad = {
        "name": "control",
        "cases": [
            # masking claims 0 plots for 40 m apart; claim 2 instead -> must fail
            {
                "id": "wrong_limit",
                "kind": "limit",
                "expect_plots": 2,
                "must_match": [],
                "entities": [
                    {"range_m": 300, "azimuth_deg": 0},
                    {"range_m": 340, "azimuth_deg": 0},
                ],
            },
        ],
    }
    fx = tmp_path / "bad.json"
    fx.write_text(json.dumps(bad), encoding="utf-8")
    monkeypatch.setattr("sys.argv", ["eval_radar_panel.py", "--fixtures", str(fx)])
    assert mod.main() == 1
    assert "FAIL (limit moved)" in capsys.readouterr().out
