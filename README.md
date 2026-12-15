# Four-Way Sequence Model Study on Inter-Patient ECG Classification

A reproducible research study comparing **BiLSTM, Transformer, Mamba, and a gated Mamba-attention hybrid** for ECG arrhythmia classification. The project evaluates context length, computational scaling, long-range recall, and the proposed hybrid under matched data and evaluation protocols.

> **Research integrity status (15 December 2026):** this repository is at implementation setup. No MIT-BIH or PTB-XL training run has been executed here. There are no model scores, confidence intervals, or performance claims yet. All results must be generated from the supplied scripts and stored as machine-readable records before they appear in the report.

## Research questions

1. How does the surrounding ECG context affect macro F1 for each model?
2. How do latency and peak memory scale with sequence length?
3. How does exact recall change with key-query distance on a synthetic, non-clinical probe?
4. Can a gated combination of bidirectional Mamba, local attention, and global summary attention combine their useful properties?

The proposed hybrid is a specific ECG experiment, not a claim that SSM-attention hybrids are a new model family.

## Important protocol correction: subject leakage in the conventional split

The conventional De Chazal DS1/DS2 record partition places record 201 in DS1 and record 202 in DS2. PhysioNet documents that those two records originate from the same subject. Therefore, the conventional partition is **record-disjoint but not strictly subject-disjoint**.

This repository supports two explicit protocols:

- `strict_subject` (primary): retain both 201 and 202 on the development side. Record 202 is moved from the conventional DS2 test pool into the DS1 development pool. The test pool therefore has 21 records. Validation is selected only from the development pool. This avoids the known shared-subject crossing.
- `canonical_record` (sensitivity benchmark): use the published 22-record DS1 and 22-record DS2 lists unchanged. Results from this protocol must be labelled record-disjoint, not strictly subject-disjoint.

Never mix rows from these protocols in the same result table. The strict protocol is the primary basis for subject-generalization claims. The canonical protocol supports comparison with prior work.

## Research safeguards

- A fixed validation list is committed before any training run.
- Patient identity and record identity are checked separately.
- Windows are extracted from the filtered continuous recording, then centered on the annotated beat.
- The MLII lead is selected by signal name, not channel index.
- Per-record normalization is explicit and documented as a limitation.
- Test data never selects hyperparameters, thresholds, checkpoints, or early stopping.
- The primary MIT-BIH metric is macro F1 over N, S, V, F. Q is reported separately and included only when its support is adequate under the pre-specified rule.
- Patient-clustered bootstrap resamples test subjects, not individual beats.
- Every result row records protocol, seed, configuration, software, device, and git revision.
- Unrun experiments are reported as **not run**. No placeholder score is presented as a result.

## Repository map

```
configs/                 Experiment settings and fixed record lists
docs/                    Research protocol, decisions, references, gate reports
notebooks/               EDA and Colab entry points
report/                  Methods-first report draft, results added from CSV only
scripts/                 Download, preprocessing, training, profiling, reporting
src/ecgstudy/data/       MIT-BIH and PTB-XL data handling
src/ecgstudy/models/     Shared stem, LSTM, Transformer, Mamba, hybrid
src/ecgstudy/            Training, metrics, statistics, profiling utilities
tests/                   Synthetic unit and integration tests
results/                 CSVs, figures, tables, predictions (generated)
checkpoints/              Best model checkpoints (generated, not committed)
```

The original planning kit is retained under `DEEEP LEARNING/` as the source specification. A clean copy is placed under `docs/` and the working instructions are at `CLAUDE.md`.

## Setup

Python 3.10 or newer is required.

```bash
python -m venv .venv
# Windows PowerShell:
.venv\\Scripts\\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

python -m pip install --upgrade pip
pip install -e ".[dev]"
```

For the optional official Mamba CUDA kernel, install a `mamba-ssm` build that matches the local PyTorch, CUDA, compiler, and GPU. The pure-PyTorch reference implementation is available for correctness and small demos, but it is not a fair substitute for the fused kernel in speed claims.

## Workflow

```bash
# 1. Download open datasets (MIT-BIH and, optionally, PTB-XL)
python scripts/download_data.py --dataset mitbih

# 2. Preprocess continuous ECG records and build the index
python scripts/preprocess.py --dataset mitbih --protocol strict_subject

# 3. Run the synthetic CPU smoke test
python scripts/run_experiment.py --demo --model all

# 4. Run one configured MIT-BIH condition
python scripts/run_experiment.py --config configs/base.yaml --model bilstm --window 3 --seed 0

# 5. Run the planned tier (restartable)
bash scripts/run_all.sh

# 6. Rebuild tables and figures from result CSVs
python scripts/make_tables.py
python scripts/make_figures.py

# 7. Verify the checkout
pytest -q
```

Commands will be refined as each pipeline stage is implemented. Do not start the full experiment matrix until the split, label, window, model-equivalence, causal, overfit, and parameter-matching gates pass.

## Expected data

- MIT-BIH Arrhythmia Database: 48 half-hour recordings from 47 subjects, 360 Hz, two ECG signals. Four paced records are excluded by the specified protocol.
- PTB-XL: 21,837 ten-second, 12-lead ECGs from 18,885 patients, with multi-label diagnostic statements. The 100 Hz and 500 Hz files are a sampling-resolution stress test, not different context durations.

Data are downloaded from PhysioNet at run time. Raw signals, caches, predictions, and checkpoints are not committed to this repository.

## Result provenance

The following CSV files are the authoritative experiment records:

- `results/runs.csv`
- `results/efficiency.csv`
- `results/probe.csv`

A report value is allowed only when it can be traced to one of these files and to the exact configuration and checkpoint used. The report currently contains no fabricated experimental numbers.

## Scope and limitations

This study is an offline research benchmark, not a medical device and not intended for clinical decision-making. The synthetic recall task is diagnostic only and does not establish clinical benefit. Per-record normalization uses full-record statistics and must be acknowledged. The standard benchmark split has the known 201/202 subject crossing, so the strict-subject result is reported separately. Full training requires a suitable CUDA GPU and enough compute time.

## References and data sources

See [docs/references.bib](docs/references.bib) and [docs/literature_notes.md](docs/literature_notes.md). Dataset access and all model citations are documented there.

## Current implementation status

| Component | Status |
|---|---|
| Research specification and hypotheses | Supplied, retained |
| Split protocol audit | Completed, strict subject protocol defined |
| Data download and preprocessing | In progress |
| Four model implementations | Not yet complete |
| Training and evaluation | Not yet complete |
| Unit and integration tests | Not yet complete |
| Full experiments and report results | Not run |

