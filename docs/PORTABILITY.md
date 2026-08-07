# Cross-Agent Portability

The package follows the common Agent Skills pattern: a directory with `SKILL.md` plus optional scripts/references/assets. Keep model-specific behavior in adapter docs, not core statistical policy.

## Claude Code

Project-level location:

```text
.claude/skills/scientific-statistics/
```

Personal location:

```text
~/.claude/skills/scientific-statistics/
```

Copy the whole directory so relative links to references/scripts remain valid.

## Codex / OpenAI Agent Skills

OpenAI Skills follow the Agent Skills open standard. Current Codex installations may expose user skills through the current documented skills location/UI. Because local location conventions have changed during 2026, prefer the product's current installer/Skills UI or current Codex documentation rather than hardcoding one historical directory in automation.

The package itself is portable because `SKILL.md` contains no Claude-specific dynamic shell injection or subagent-only fields.

## Tencent CodeBuddy / related WorkBuddy environments

CodeBuddy project skills use:

```text
.codebuddy/skills/scientific-statistics/
```

For WorkBuddy variants that load local Agent Skills from their own skills directory, copy the full skill directory there. Verify the runtime's current documented path because WorkBuddy distributions may differ.

## Generic Agent Skills implementation

Requirements:

1. discover `SKILL.md` frontmatter name/description;
2. load skill body on invocation;
3. permit reading bundled relative reference files;
4. permit Python/script execution for deterministic calculations;
5. preserve input files in a readable workspace.

If script execution is unavailable, the skill can still produce an analysis plan and method rationale, but it must not fabricate numeric results.
