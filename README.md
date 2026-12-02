# Transferring Player Valuation from Men's to Data-Limited Women's Football with Lightweight Adapters

Notebook-based reproduction of the v6 women's Atomic-VAEP experiments with lightweight adapters.

The repository root contains the current study. The earlier abstract-stage code and models from commit `3e8d309` are preserved separately in [`abstract/`](abstract/ARCHIVE.md); that archive is not used by the current workflow.

This is a self-contained code and model repository. It does **not** distribute StatsBomb event records, prepared data, features, player-minute tables or prediction arrays. Notebook 01 downloads the required data directly from the official source and prepares it locally. Notebook 03 evaluates the supplied models; the remaining notebooks regenerate the reported analyses, figures and tables.

## Reproduction scope

- **Supplied models:** 1,388 checkpoint files, representing 694 scoring/conceding pairs: the three men's base models, all 31 women-only fits, and the adapter and continued-training runs. Every reported W-50 through W-540 result is evaluated from supplied checkpoints.
- **Women's training protocol:** W-50 through W-500 each use seeds 17, 29 and 43; W-540 is fitted once. All W models use the same 10% whole-match early-stopping split as continued training, with no test matches used for fitting or stopping. The available-match budget includes the validation matches: W-50 uses 45 fitting matches and five validation matches. No refit on the validation matches follows early stopping. `experiments/women_training_manifest.json` records every allocation, stopping round and checkpoint hash.
- **Adapter validation:** Action-context selects its regularization strength on a 20% whole-match validation subset, then refits on all selected matches. Intercept, Logistic and Beta fit all selected matches without an internal validation split.
- **Reference results:** `data/archive/` contains two small aggregate-loss tables used only as regression checks. It contains no event-level observations, features or predictions.
- **V6 player and action comparisons:** Notebook 06 reproduces Table 9's two top-15 center-back lists (18 distinct players), Table 10's same-position player comparison, and Table 11's foul and penalty-action values. Event locators are derived locally from the standard downloaded test inputs. These analyses use the supplied checkpoints and do not require new training or private manuscript files.
- **No parent project is required.** All paths are relative to this repository. Optional refitting writes to separate directories and never overwrites the supplied checkpoints.

## Setup

Use Python **3.13** (recorded experiment version: 3.13.3), Git and Git LFS. The supplied estimators require **scikit-learn 1.9.0**; the inference code rejects other versions. Only load serialized models from sources you trust.

```sh
git lfs install
git clone https://github.com/VictorYu379/womens-football-metrics-analysis.git
cd womens-football-metrics-analysis
git lfs pull
python -m venv .venv
```

Activate the environment:

```powershell
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
```

```sh
# macOS / Linux
source .venv/bin/activate
```

Install the recorded environment and start JupyterLab:

```sh
python -m pip install --no-deps -r environment-lock.txt
python -m ipykernel install --user --name atomic-vaep --display-name "Atomic-VAEP"
python -m jupyter lab
```

Select the **Atomic-VAEP** kernel. The `--no-deps` option is intentional: the recorded environment uses the older socceraction 1.4.2 implementation with compatibility handling in `src/atomic_vaep_data.py`; unconstrained dependency resolution can replace the packages used by the experiment. The Windows-only dependency is marked in the lock file. Validation is on Windows; the macOS/Linux activation commands are provided, but those platforms have not been tested here.

## Run the notebooks

Open notebooks from the repository root or `notebooks/`, and run them in order:

| Notebook | Purpose |
|---|---|
| 00 | Study map, supplied checkpoints and reproduction limits |
| 01 | Download official data; build atomic sequences, features, labels and minutes |
| 02 | Inspect model settings and adapters; optional training is disabled by default |
| 03 | Evaluate all supplied checkpoints; reconstruct loss comparisons and learning curves |
| 04 | Analyze probability adjustments |
| 05 | Calculate player values, rank agreement and action-type replacements |
| 06 | Reproduce the top-15 shortlists, same-position player comparison and individual-action comparison (Tables 9-11) |
| 07 | Check uncertainty and exploratory equivalent training budgets |
| 08 | Regenerate figures/tables and verify numerical results and model hashes |

The notebooks include saved results and figures, including the small derived comparison tables, but no raw-event, feature-row or exposure-row previews. Event IDs and timestamps are generated locally for tracing the examples, not saved as raw event previews in the notebooks. Running the notebooks regenerates results rather than relying on saved cell outputs. Fitting is never triggered unless `RUN_TRAINING` is deliberately enabled in notebook 02.

### Data download and local storage

Review the [official StatsBomb data terms](https://github.com/statsbomb/open-data) before executing notebook 01. Its `DOWNLOAD_DATA = True` setting authorizes downloading the pinned official revision `4b73468fc5b0f1950f9f66fada70ad3a4f9327cb`. The downloaded README and license are saved under `data/raw/open-data/`.

Checkpoint-based reproduction needs the 771 women's matches only: 540 development matches and 231 test matches. It constructs 256 features and 669,582 test actions. The complete women's sequences are required for the development-set baseline and descriptive player positions. Men's data are downloaded only for optional refitting.

Allow **at least 20 GB of free disk space** for data preparation and generated predictions, beyond the Python environment. The 694 prediction pairs alone occupy about 6.9 GiB locally. First-time download, preparation and inference can take tens of minutes or longer, depending on the network and CPU. Later runs reuse completed inputs and prediction caches; checkpoint and input hashes control prediction-cache reuse. Full optional training requires substantially more time, storage and memory.

All downloaded and generated files are excluded by the repository's publication allowlist. Do not force-add them to Git.

Inference reuses each freshly evaluated source model for its adapters and continued-training models. For continuation, it verifies the source-tree prefix and evaluates the appended trees; this is equivalent to evaluating the complete estimator up to floating-point rounding. Model, input and inference-code hashes control cache reuse.

## Command-line equivalent

After reviewing the data terms, the following runs the same preparation, checkpoint inference and analyses, including the exploratory appendix calculation:

```sh
python scripts/reproduce_all.py --download --equivalent-budget
python scripts/verify.py --full-hashes
python -m unittest discover -s tests -p "test_*.py" -v
```

Tests of reported results require the preceding analyses. To execute and save all nine notebooks noninteractively, use `python scripts/execute_notebooks.py` from the activated environment. It uses that environment's Python and allows up to four hours per cell.

If notebooks 01-07 have already generated the inputs, predictions and uncertainty analyses, refresh only the v6 comparisons and final checks with:

```sh
python scripts/execute_notebooks.py 06_shortlists_and_cases.ipynb 08_paper_and_checks.ipynb
```

The v6 table rows are generated under `paper/tables/` as `shortlist_comparison.tex`, `player_pair_comparison.tex` and `event_comparison.tex`. Full-precision results are written to `evidence/`; `event_locations.csv` also records the match, atomic-action and original-event identifiers, period and time. Notebook 08 checks these results against the reported values. The superseded seven-player shortlist, rank-interval display and match-by-match case figure are no longer generated by the current workflow.

Individual stages are also available:

```sh
python scripts/fetch_data.py --download
python scripts/prepare_data.py
python scripts/predict.py --all-runs
```

Optional refitting is separate from the supplied-model reproduction route:

```sh
python scripts/train.py women --budget 50 --seed 17 --allow-training
python scripts/train_women.py --allow-training
```

The first command trains one W pair; the second trains the complete 31-pair W curve and retains every checkpoint under `experiments/retrained/women_match/b050_s17/`, etc. Both need only the women's inputs prepared by notebook 01. All optional training routes verify saved protocols and artifact hashes before resuming; incomplete or incompatible caches are rejected. To fit men's sources as well, first run `python scripts/prepare_data.py --download --include-men`; `scripts/train_all.py --allow-training` then schedules the complete design. Optional new fits never overwrite the supplied checkpoints or silently replace the paper's results.

## Minimal published layout

| Path | Published content |
|---|---|
| `notebooks/` | Nine executable analyses with saved aggregate outputs |
| `src/`, `scripts/`, `tests/` | Preparation, inference, analysis, optional training and checks |
| `data/design/` | Feature order, fixed development/test match split and nested training samples |
| `data/archive/` | Two small reference-loss tables; no event-level data |
| `experiments/` | Trained checkpoints (Git LFS) and SHA-256 model manifest |
| `abstract/` | Historical code, models and abstract from `3e8d309`, with data exports and notebook outputs excluded |

`paper/` (including PDFs, generated figures and table rows), `evidence/`, raw/prepared/test data, all prediction arrays, training caches, logs, temporary files, manuscript-build machinery and development reports are **not published**. Here, `evidence/` simply means locally generated analysis outputs, such as metric summaries and bootstrap results. It is not an additional input dataset. The notebooks reproduce the numerical results and figure/table assets; compiling the manuscript PDF is outside the published workflow.
