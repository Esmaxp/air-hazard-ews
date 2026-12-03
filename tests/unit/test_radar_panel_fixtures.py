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
