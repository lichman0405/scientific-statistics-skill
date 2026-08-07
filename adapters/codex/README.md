# Codex Adapter

This package follows the Agent Skills open format and contains no Claude-specific instructions.

Install/import the complete directory using the current Codex Skills workflow. Codex skill locations have changed during the 2026 rollout, so prefer the current Skills UI/installer/current documentation rather than embedding a historical local path in automation.

After installation, verify that Codex can read:

- `SKILL.md`;
- `references/`;
- `scripts/scistat.py`.

Smoke test by asking Codex to inspect `examples/mof_two_group.csv` with the skill.
