# configs/

Committed files here are **examples and frozen experiment configs**. Machine-local
overrides use the suffix `.local.json` and are git-ignored (same convention as
sense-main's `config/room.local.json`). Never put credentials in a committed file.

- `radar/panel_fixtures.json`: known-target fixtures for `scripts/eval_radar_panel.py`.
