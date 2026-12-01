# Abstract-stage archive

This directory preserves the code, trained models, documentation and abstract from commit **`3e8d3090e519d4938c9dc79cd919cabb3de20172`** (November 9, 2026). It documents the earlier study rather than the current lightweight-adapter experiments.

Use the repository-root README and `notebooks/` for the current results. Nothing in the current workflow depends on this archive. If inspecting the historical notebooks, treat `abstract/` as their project root; the original README describes the historical environment and workflow and has not been rewritten to describe the current study.

## Publication exclusions

This is a code-and-model archive, not a redistribution of the historical datasets:

- All 14 historical CSV exports are omitted, including event-level predictions and player-minute tables.
- The two minute-level metadata JSON files are omitted.
- All five historical notebooks retain their original cell sources, but their saved outputs, execution counts and widget state are cleared to avoid publishing embedded data previews.
- Trained model files remain available through Git LFS. The original abstract PDF is retained.

`SNAPSHOT.json` identifies the source commit, records original Git blob identifiers and archived-file hashes, and lists every omitted file. Apart from the disclosed notebook-output cleanup, retained historical files preserve the source snapshot's bytes. This note and the snapshot manifest are new archive documentation.

The Git history is preserved rather than rewritten. These exclusions prevent data exports from being added under the new `abstract/` path; they do not remove files that were already present in earlier commits.
