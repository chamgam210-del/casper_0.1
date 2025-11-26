# Contributing to Casper

This document outlines the development workflow and best practices for contributing to the Casper project.

## Branch Structure

```
master (production-ready)
 └── dev (active development)
      ├── feature/* (new features)
      ├── fix/* (bug fixes)
      ├── refactor/* (code restructuring)
      ├── docs/* (documentation)
      └── test/* (test additions)
```

- **`master`**: Production-ready code. Only merge from `dev` when stable.
- **`dev`**: Active development branch. Merge feature branches here first.
- **`feature/*`**: Individual features or enhancements.
- **`fix/*`**: Bug fixes.
- **`refactor/*`**: Code improvements without behavior changes.

---

## Development Workflow

### For Small Changes (< 30 minutes)

Work directly on `dev` branch:

```bash
# Switch to dev
git checkout dev

# Make changes
vim casper_main.py

# Stage and commit
git add casper_main.py
git commit -m "fix: improve shutdown timeout handling"

# Test thoroughly

# When stable, merge to master
git checkout master
git merge dev --no-ff
```

### For Larger Features (> 1 hour)

Use feature branches:

```bash
# Start from dev
git checkout dev

# Create feature branch
git checkout -b feature/api-endpoints

# Make changes over multiple commits
git add api_server.py
git commit -m "feat: add FastAPI framework"

git add routes.py
git commit -m "feat: add memory query endpoints"

git add auth.py
git commit -m "feat: add authentication middleware"

# When complete, merge back to dev
git checkout dev
git merge feature/api-endpoints --no-ff

# Delete feature branch
git branch -d feature/api-endpoints

# Test on dev, then merge to master when stable
git checkout master
git merge dev --no-ff -m "Release: Add API endpoints"
```

### For Experiments (uncertain outcomes)

```bash
# Create experiment branch
git checkout -b experiment/alternative-stt

# Try experimental changes
# ...

# If successful: merge to dev
git checkout dev
git merge experiment/alternative-stt

# If unsuccessful: force delete
git checkout dev
git branch -D experiment/alternative-stt
```

---

## Branch Naming Conventions

Use descriptive prefixes:

- **`feature/`** - New functionality
  - `feature/graph-visualization-3d`
  - `feature/web-api`
  - `feature/conversation-export`

- **`fix/`** - Bug fixes
  - `fix/memory-leak-shutdown`
  - `fix/diarization-false-positives`
  - `fix/graph-orphaned-nodes`

- **`refactor/`** - Code restructuring (no behavior change)
  - `refactor/extract-memory-service`
  - `refactor/organize-file-structure`

- **`docs/`** - Documentation only
  - `docs/add-api-reference`
  - `docs/deployment-guide`

- **`test/`** - Test additions
  - `test/add-integration-tests`
  - `test/memory-service-coverage`

- **`experiment/`** - Experimental work (may be discarded)
  - `experiment/alternative-memory-backend`
  - `experiment/realtime-graph-updates`

---

## Commit Message Format

Follow this structure for clear commit history:

```
<type>: <short description>

<optional detailed body>

<optional footer>
```

### Commit Types

- **`feat:`** - New feature
- **`fix:`** - Bug fix
- **`docs:`** - Documentation changes
- **`refactor:`** - Code restructuring (no behavior change)
- **`test:`** - Adding or updating tests
- **`chore:`** - Maintenance (dependencies, config, tooling)
- **`perf:`** - Performance improvements
- **`style:`** - Code style/formatting (no logic change)

### Examples

**Simple commit:**
```bash
git commit -m "feat: add 3D graph visualization with Three.js"
```

**Detailed commit:**
```bash
git commit -m "fix: prevent shutdown hang on HTTP cleanup

- Add 15s auto-timeout to force_exit_handler
- Implement dual Ctrl+C for immediate exit
- Close HTTP sessions before agent shutdown

Fixes issue where LiveKit HTTP client cleanup would block indefinitely,
requiring multiple Ctrl+C presses to exit."
```

**Breaking change:**
```bash
git commit -m "feat!: change memory service API to async

BREAKING CHANGE: All memory service methods now return coroutines.
Update all callers to use await."
```

---

## Release Workflow

### Creating a Release

When `dev` is stable and ready for release:

```bash
# Ensure dev is clean
git checkout dev
git status

# Merge to master
git checkout master
git merge dev --no-ff -m "Release: v0.2.0 - Name detection improvements"

# Tag the release
git tag -a v0.2.0 -m "Version 0.2.0

Features:
- Improved name detection patterns
- Added graph visualization tools
- Enhanced shutdown handling

Bug Fixes:
- Fixed memory service race conditions
- Resolved diarization false positives"

# Push (if using remote)
git push origin master --tags
```

### Versioning

Follow [Semantic Versioning](https://semver.org/):

- **`v0.1.0 → v0.2.0`**: New features (minor version)
- **`v0.2.0 → v0.2.1`**: Bug fixes (patch version)
- **`v0.2.1 → v1.0.0`**: Major release or breaking changes

---

## Useful Git Commands

### Status & Information

```bash
# See current branch and changes
git status

# View commit history
git log --oneline --graph -10

# See all branches
git branch -a

# Compare branches
git diff master..dev --stat
```

### Undoing Changes

```bash
# Undo last commit (keep changes)
git reset --soft HEAD~1

# Undo last commit (discard changes) - DANGEROUS
git reset --hard HEAD~1

# Discard changes in working directory
git checkout -- file.py

# Unstage file
git reset HEAD file.py
```

### Stashing

```bash
# Save work-in-progress temporarily
git stash

# List stashes
git stash list

# Restore most recent stash
git stash pop

# Apply specific stash
git stash apply stash@{1}
```

### Branch Management

```bash
# Create and switch to new branch
git checkout -b feature/new-thing

# Switch branches
git checkout dev

# Delete merged branch
git branch -d feature/completed

# Force delete unmerged branch
git branch -D experiment/failed

# Rename current branch
git branch -m new-name
```

---

## Code Review Checklist

Before merging to `master`:

- [ ] Code follows project style guidelines
- [ ] All tests pass (`uv run python test_*.py`)
- [ ] No sensitive data in commits (API keys, passwords)
- [ ] Documentation updated (README.md, docstrings)
- [ ] Commit messages are descriptive
- [ ] No database files or generated files committed
- [ ] .env changes reflected in .env.example
- [ ] Memory databases cleared if schema changed

---

## Common Scenarios

### Hotfix on Master

If a critical bug is found in production:

```bash
# Create hotfix branch from master
git checkout master
git checkout -b hotfix/critical-bug

# Fix the issue
git commit -m "fix: resolve critical memory leak"

# Merge to both master and dev
git checkout master
git merge hotfix/critical-bug --no-ff

git checkout dev
git merge hotfix/critical-bug --no-ff

# Delete hotfix branch
git branch -d hotfix/critical-bug

# Tag if needed
git tag -a v0.2.1 -m "Hotfix: Memory leak"
```

### Sync Dev with Master

If `master` got a hotfix, update `dev`:

```bash
git checkout dev
git merge master
```

### Clean Up Local Branches

```bash
# See merged branches
git branch --merged

# Delete all merged branches except master/dev
git branch --merged | grep -v "master\|dev" | xargs git branch -d
```

---

## Testing Before Merge

Always test thoroughly before merging to `master`:

```bash
# Run the agent
uv run python casper_main.py dev

# Test memory operations
uv run python test_memory_service.py
uv run python test_multi_user.py

# View memories to verify
uv run python view_all_memories.py

# Check for errors
uv run python -m py_compile *.py
```

---

## Getting Help

- Check existing code in `agent_router.py`, `memory_service.py`
- Review `README.md` for architecture overview
- See `MEMORY_DECOUPLING.md` for memory system details
- Use `git log` to see how similar changes were made

---

## Questions?

For questions about:
- **Memory system**: See `memory_service.py` and `MEMORY_DECOUPLING.md`
- **Agent architecture**: See `agent_router.py` and `autogen_bridge.py`
- **Voice handling**: See `casper_main.py`
- **Git workflow**: This document

Happy coding! 🚀
