# Patches in this fork

`main` of [martsen/obsidian-notes-rag](https://github.com/martsen/obsidian-notes-rag) is
`main` of the upstream [proofsh/obsidian-notes-rag](https://github.com/proofsh/obsidian-notes-rag)
at `744eae7` plus the commits below, one per change; each commit message says why.
Checked against upstream on 2026-12-21: the latest release is v1.4.3 (2026-10-14), and upstream
`main` is four commits past it (dependency bumps and #27). None of the changes below is upstream yet.

The branches `watcher-fixes` (the first five commits) and `giga-embeddings` are merged into
`main` and kept as they are. The package version in `pyproject.toml` is still 1.4.3.

| Commit | Change | Upstream status |
|--------|--------|-----------------|
| `c2eb0db` | watcher applies the indexer's merged exclude patterns (`extra_exclude_patterns`) to file events | not upstream; no issue (#13, configurable excludes, is closed and covers the indexer only) |
| `711e67f` | file events go to one worker thread with a cached link resolver, instead of one thread and one full vault walk per event | not upstream; no issue |
| `26a5bc9` | when FSEvents drops events (`MustScanSubDirs`) and at startup, the watcher rescans the vault against the index (`file_stamps` table) | not upstream; no issue |
| `7db51e2` | Ollama embeddings via `/api/embed` instead of the deprecated `/api/embeddings` | not upstream: issue #35 is open; PR #26 did the same and was closed by its author, while the maintainer asked for the endpoint change with tests as a separate PR |
| `a0c889f` | the optional FSEvents import is visible to pyright | not upstream (follows `26a5bc9`) |
| `cc0e3d1` | query prefix for Giga-Embeddings-instruct; the index records its embedding model and refuses another one | not upstream; local need (Giga-Embeddings) |
| `ab2f3db` | optional page card chunk (`[indexer] page_card = true`): title + frontmatter description | not upstream; experimental |

## Already upstream, dropped from the fork

| Was | Upstream |
|-----|----------|
| The watcher ignored the model from the config and fell back to the default (404 from Ollama); worked around by passing `--provider` and `--model` explicitly in the launchd wrapper | fixed in `9891f4e` (#27), on `main` but not released yet (issue #25 still open). The wrapper stays as insurance; it lives outside the package |

## Upstream candidates

1. PR: `/api/embed` (`7db51e2`) with tests, referencing #35 and the maintainer's request on #26.
2. PR: exclude patterns in the watcher (`c2eb0db`), small and independent.
3. PR or issue: one worker and a cached resolver (`711e67f`) plus the drop-aware rescan (`26a5bc9`, `a0c889f`).

## Install

From the vault: `scripts/obsidian-notes-rag/install-from-fork.sh` installs `main` of this fork with
`uv tool` and pinned constraints. `uv tool install obsidian-notes-rag` from PyPI has none of the above.

## Updating

Merge `upstream/main` into `main` (no history rewrite), run `uv run pytest`, push `main`.
