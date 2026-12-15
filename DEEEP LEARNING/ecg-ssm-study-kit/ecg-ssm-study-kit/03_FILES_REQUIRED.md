# FILES REQUIRED

Four lists: (A) what you must provide, (B) every file in the repo, (C) every figure and table the report needs, (D) the submission package. The agent must create everything in B and C. You must handle A and D.

---

## A. Inputs you must provide

| Item | Where from | Notes |
|---|---|---|
| Course report template (.doc) | Already uploaded | Final report goes into this template, printed on A4 and bound |
| Lecture PDFs 1 to 9 | Already uploaded | Used for the theory links in the report, not as code |
| CUDA GPU access | Kaggle, Colab, or a lab machine | See `02_PROJECT_PLAN.md` section 2 |
| Git remote (GitHub or similar) | Your account | Backup and history |
| MIT-BIH and PTB-XL data | Downloaded by `scripts/download_data.py` from PhysioNet | Both are open access, no login needed. MIT-BIH is under about 100 MB. PTB-XL is about 1.8 GB. Verify sizes on the PhysioNet pages |
| Teacher name, course code, email, date | You | Needed for the cover page |
| Team members and contribution percentages | You | Must add to 100 percent. Never invented |
| The course's rule on AI tool use | Teacher or syllabus | Follow and disclose as required |

Cover page fields you can fill now (check them before printing):

- Name: [TO BE FILLED BY STUDENT]
- Student ID: [STUDENT ID]
- Major: Software Engineering
- Phone: [PHONE NUMBER]
- Semester: 2026 (confirm the term wording on the template)
- Course: Deep Learning Principles and Practice
- Teacher, email, title, date: to fill

---

## B. Repository files

Legend for "Phase": the gate in which the file should exist (see master prompt section 16).

### B1. Root

| File | Purpose | Phase |
|---|---|---|
| `CLAUDE.md` | Copy of `01_MASTER_PROMPT.md`, the agent's standing instructions | G0 |
| `README.md` | What the project is, install steps, one command per stage, demo mode, how to reproduce each table and figure, hardware used, known limits | G11 |
| `requirements.txt` | Minimum versions (from `templates/requirements.txt`) | G0 |
| `requirements.lock.txt` | Exact versions after the first successful install | G0 |
| `.gitignore` | Ignore `data/`, `checkpoints/`, caches, large outputs | G0 |
| `LICENSE` | Optional, choose one if the repo becomes public | G11 |

### B2. Configs

| File | Purpose |
|---|---|
| `configs/base.yaml` | All defaults: seeds, windows, patch size, model sizes, optimizer, epochs, cap on N beats (from `templates/configs_base.yaml`) |
| `configs/val_records.txt` | Fixed validation record list from DS1 |
| `configs/probe.yaml` | Probe distances, template records, marker definition, pooling type |
| `configs/exp_*.yaml` | One small override file per experiment (lengths, model, ablation) |

### B3. Source code (`src/ecgstudy/`)

| File | Purpose | Key content | Test |
|---|---|---|---|
| `utils.py` | Seeds, logging, git hash, hardware info, CSV append with skip-if-done | `set_seed`, `log_run`, `get_hw_info` | `test_reproducibility.py` |
| `data/download.py` | Download MIT-BIH and PTB-XL | wfdb calls, checksum or file count check | manual |
| `data/labels.py` | AAMI symbol map, PTB-XL superclass map | Dict constants, functions | `test_labels.py` |
| `data/splits.py` | DS1, DS2, validation records, PTB-XL folds | Hard-coded lists, assertions | `test_split.py` |
| `data/windows.py` | Bandpass, window extraction, per-record z-score, cache | R-peak-centered windows at 4 lengths | `test_windows.py` |
| `data/datasets.py` | PyTorch datasets, epoch-capped sampler, probe dataset wrapper | `EpochCappedSampler` | included |
| `data/probe.py` | Recall probe builder | KEY, filler, QUERY, distances | `test_probe_builder.py` |
| `models/stem.py` | Conv1d patch embedding | Shared by all models | `test_readout.py` |
| `models/readout.py` | Center, global, query readouts and head | Three readout modes | `test_readout.py` |
| `models/lstm.py` | Hand-written LSTM cell plus wrapper around `nn.LSTM` | Gate equations from Lecture 8 | `test_lstm_equiv.py` |
| `models/transformer.py` | Naive attention, fused attention, encoder | Both backends selectable | `test_attn_equiv.py` |
| `models/mamba.py` | Mamba block wrapper, bidirectional option, fallback implementation | Kernel or fallback flag | `test_mamba_causal.py` |
| `models/local_attention.py` | Blocked local attention and summary attention | No N by N mask | `test_local_attn_equiv.py`, `test_summary_attn_equiv.py` |
| `models/hybrid.py` | Gated hybrid block with all ablation switches | Gate, variants | `test_gate_range.py` |
| `models/factory.py` | Build any model from a config and match parameters | `build_model`, `count_params` | `test_param_match.py` |
| `train.py` | Training loop, early stopping, checkpointing, mixed precision | Cosine schedule, warmup, clipping | `test_overfit_batch.py` |
| `evaluate.py` | Metrics, confusion matrices, per-record predictions | Macro F1 over N, S, V, F, AUROC | covered |
| `stats.py` | Patient-clustered bootstrap, slope fitting | 2000 resamples, percentile CI | unit test on toy data |
| `profile_efficiency.py` | Latency, memory, synthetic scaling sweep, naive vs fused rows | Warmup, sync, OOM catch | manual check |

### B4. Scripts

| File | Purpose |
|---|---|
| `scripts/download_data.py` | One command to fetch both datasets |
| `scripts/preprocess.py` | Build cached windows and the index files |
| `scripts/run_experiment.py` | Run one condition from a config, append to `results/runs.csv`, skip if already done |
| `scripts/run_all.sh` | Run the whole chosen tier in order, restartable |
| `scripts/evaluate_checkpoint.py` | Load checkpoints, regenerate the main table fast |
| `scripts/make_figures.py` | Build every figure from the CSVs |
| `scripts/make_tables.py` | Build every table (Markdown and LaTeX or CSV) from the CSVs |

### B5. Tests (`tests/`)

`test_split.py`, `test_labels.py`, `test_windows.py`, `test_readout.py`, `test_lstm_equiv.py`, `test_attn_equiv.py`, `test_mamba_causal.py`, `test_local_attn_equiv.py`, `test_summary_attn_equiv.py`, `test_gate_range.py`, `test_param_match.py`, `test_overfit_batch.py`, `test_probe_builder.py`, `test_reproducibility.py`, `test_demo_mode.py`. All must pass before the final submission.

### B6. Docs (`docs/`)

| File | Purpose |
|---|---|
| `hypotheses.md` | Pre-registered H1 to H5, committed before training (template provided) |
| `decisions.md` | Every choice and reason, with dates (template provided) |
| `status/G0.md` to `G11.md` | Gate evidence |
| `PROJECT_PLAN.md` | Copy of `02_PROJECT_PLAN.md` |
| `FILES_REQUIRED.md` | Copy of this file |
| `report_outline.md` | Report outline with word budgets (template provided) |
| `literature_notes.md` | One entry per verified paper: citation, what it shows, how you use it |
| `references.bib` | Verified references only |

### B7. Notebooks

| File | Purpose |
|---|---|
| `notebooks/run_on_colab.ipynb` | Install, download, demo mode, optional one full condition |
| `notebooks/eda.ipynb` | Class counts, example windows, record statistics |

### B8. Results and checkpoints

| Path | Content |
|---|---|
| `results/runs.csv` | One row per training run (schema in master prompt section 14) |
| `results/efficiency.csv` | Latency and memory rows |
| `results/probe.csv` | Probe accuracy rows |
| `results/preds/` | Per-record test predictions per run |
| `results/figures/` | PDF and PNG figures |
| `results/tables/` | CSV and Markdown tables |
| `checkpoints/` | Best weights per (dataset, model, length, seed) |

---

## C. Figures and tables the report needs

Every figure: vector PDF plus 300 dpi PNG, readable in grayscale (distinct line styles and markers), axis labels with units, legend, caption that says what the reader should notice.

| ID | Figure | Source data |
|---|---|---|
| F1 | Study pipeline: data, split, four models, evaluation | Diagram |
| F2 | Class distribution in DS1, validation, DS2 (log scale) | EDA |
| F3 | Example windows at 0.8, 3, 6, 12 s with the R peak marked | EDA |
| F4 | Architecture diagrams of the four models, with a detailed hybrid block (Mamba path, local attention, summary attention, gate) | Diagram |
| F5 | Training and validation curves per model | Training logs |
| F6 | Macro F1 vs window length, four models, error bars and CIs | `runs.csv` |
| F7 | F1 gain from 0.8 s to 12 s for S, V, F per model (tests H1) | `runs.csv` |
| F8 | Confusion matrices at the best window for each model | Predictions |
| F9 | Latency and peak memory at the real window lengths | `efficiency.csv` |
| F10 | Synthetic scaling sweep, log-log, with fitted slopes, Transformer-naive and Transformer-fused shown separately, OOM points marked | `efficiency.csv` |
| F11 | Recall probe accuracy vs distance, all models and hybrid variants | `probe.csv` |
| F12 | Hybrid gate values over a waveform, plus average gate by distance from center | Model internals |
| F13 | Mamba step size over the waveform | Model internals |
| F14 | Transformer attention maps for correct and wrong beats | Model internals |
| F15 | Ten confident errors for S vs N and V vs F | Predictions |
| F16 | Hybrid ablation bars (no gate, local only, summary only, window, G) | `runs.csv`, `probe.csv` |
| F17 | PTB-XL results at 100 Hz and 500 Hz | `runs.csv` |

| ID | Table | Content |
|---|---|---|
| T1 | Datasets and splits | Records, beats per class, windows |
| T2 | Hyperparameters | Optimizer, schedule, batch, epochs, LR per model |
| T3 | Parameter counts | All models and hybrid variants |
| T4 | Main MIT-BIH results | Macro F1 (4 class, 5 class) mean, std, CI, per length |
| T5 | Per-class precision, recall, F1 | Per model, per length |
| T6 | Paired differences | Mamba vs Transformer, Hybrid vs Mamba, Hybrid vs Transformer, with clustered CIs |
| T7 | Efficiency | Latency, memory, throughput, slopes |
| T8 | PTB-XL | Macro AUROC and F1 |
| T9 | Recall probe | Accuracy by distance with CIs |
| T10 | Ablations | Each variant versus the full hybrid |
| T11 | Hypothesis verdicts | H1 to H5, evidence, confirmed, partly, rejected |
| T12 | Hardware and software | GPU, CUDA, torch, mamba impl, precision, seeds |

---

## D. Submission package

| Item | Format | Check |
|---|---|---|
| Final report | Course Word template, printed A4, bound, plus PDF copy | Order: cover, individual grade form, requirements page, title and abstract and keywords, table of contents, body (background and significance, literature review, task analysis, methods, results analysis, summary, references, appendix) |
| Code | Zip or repo link | `pytest -q` passes; README commands work from a clean environment |
| Demo | `--demo` mode and Colab notebook | Runs in under 10 minutes and produces example figures |
| Results | `results/` folder | All CSVs present, every report number traceable |
| Checkpoints | Folder or download link in the README | `evaluate_checkpoint.py` reproduces T4 |
| Slides | PowerPoint or PDF (if a defense is required) | Centered on F6, F10, F11, T11 |
| AI use note | One paragraph if your course requires it | Follow the course rule |

Final pre-submission checklist:

- [ ] No placeholder text left in the report (team table, dates, teacher)
- [ ] Every reference verified
- [ ] Every number in the report matches a CSV row
- [ ] Figures readable in grayscale at print size
- [ ] `pytest -q` passes
- [ ] Demo mode finished under 10 minutes on a clean environment
- [ ] Hypotheses file committed before the first training run (check git history)
- [ ] Contribution percentages add to 100
