## Summary

<!-- Describe what this PR changes and why. Link any related issue (`Closes #...`). -->

## Verification Checklist

- [ ] `uv run ruff format --check .` passes
- [ ] `uv run ruff check .` passes
- [ ] `uv run pyright` passes with `0` errors
- [ ] `uv run pytest -v` passes (zero-dep and `[spectral,studio]` extras)
- [ ] `(cd ui && npx tsc --noEmit && npm run build && npx playwright test)` passes if Studio UI changed
- [ ] Updated docs / `CHANGELOG.md` if user-facing behavior changed

