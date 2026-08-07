# External Implementation Sources Checked for v0.1 Packaging

These sources concern the Skill packaging/runtime and Python compatibility, not the scientific validity of every statistical method.

- OpenAI Academy — Using skills (2026): Agent Skills use `SKILL.md` plus optional supporting resources and are intended to be reusable/portable.
- OpenAI Help — Skills in ChatGPT/Codex (2026): OpenAI Skills follow the Agent Skills open standard and are supported in Codex.
- Claude Code documentation — Skills (2026): `SKILL.md`, bundled support files and scripts; project path `.claude/skills/<skill>/`; detailed resources should stay outside a focused SKILL body.
- Tencent CodeBuddy documentation — Skills (2026): `SKILL.md` plus scripts/references/assets; project path `.codebuddy/skills/<skill>/`.
- SciPy 1.17.0 documentation/release notes checked for current API compatibility.
- statsmodels 0.14.6 documentation/release notes checked for current API compatibility.

Before future major dependency upgrades, re-run the numerical test suite and update dependency compatibility ranges only after successful validation.
