# CodeBuddy / WorkBuddy Adapter

## Tencent CodeBuddy

Project-level skills convention:

```text
.codebuddy/skills/scientific-statistics/
```

Copy the complete directory.

## WorkBuddy variants

Some WorkBuddy distributions use their own local skills directory. Use the runtime's current documented skills folder and copy the entire package unchanged. The core skill intentionally avoids model-specific frontmatter extensions.

The key runtime requirement is permission to execute local Python scripts against user-provided data files.
