# ECG Sequence Modeling Benchmark

An open source benchmark for reproducibly comparing **BiLSTM, Transformer, Mamba, and hybrid sequence encoders** on inter-patient ECG beat classification. The benchmark studies how model family, waveform context, compute cost, and long-range recall interact under shared data splits, preprocessing, training controls, and patient-aware evaluation.

This repository is a benchmark and evaluation framework, not a claim of a novel sequence architecture. The gated Mamba and attention configuration is one candidate model in the comparison. Its building blocks have substantial prior overlap with published state space, local attention, global attention, and gated fusion methods.

> **Research integrity status (25 December 2026):** The research audit is in the draft branch `research/validity-audit`, not merged to `main`. The primary four-class task, exact beat identity checks, crossed patient and seed inference, active-only hybrid ablations, supplemental CNN and RR controls, primary artifact hash validation, and Tier A preflight are implemented. GitHub Actions passed on source revision `1ca8a1850a4a1d8621a60f6f164c9b427f35ca702392fa248b1e6ebd3e44b6c4` with 310 tests, a 7.119 percent primary parameter spread, the four-class synthetic demo, and report generation smoke tests. These are software checks only. CI had no MIT-BIH data or empirical model runs, so it supports no performance claim. Old approvals and five-logit artifacts are invalid for this protocol. No final training has been launched. Keep this branch in draft until human data review and measured compute approval are completed.

## Research questions

1. How does surrounding ECG context affect macro F1 for each model?
2. How do inference latency and peak memory scale with sequence length?
3. How does exact recall change with key to query distance on a synthetic, non-clinical probe?
4. Does the gated combination of bidirectional Mamba, local attention, and global summary attention offer a useful ECG trade-off?

The benchmark does not claim novelty for combining state space models and attention. The hybrid is an evaluated configuration whose value must be demonstrated against the other architectures and controlled ablations.

## Important protocol correction: subject leakage in the conventional split

The conventional De Chazal DS1/DS2 record partition places record 201 in DS1 and record 202 in DS2. PhysioNet identifies these two recordings as coming from the same subject. Therefore, the conventional partition is **record-disjoint but not strictly subject-disjoint**.

Two protocols are explicit:

- strict_subject (primary): retain both 201 and 202 on the development side. Record 202 moves from the conventional DS2 test pool into development. The primary test pool therefore has 21 records.
- canonical_record (sensitivity benchmark): preserve the published 22-record DS1 and 22-record DS2 lists unchanged. Its results must be labelled record-disjoint, not strictly subject-independent.

Never mix rows from these protocols in one result table. The strict protocol is the basis for subject-generalization claims. The canonical protocol supports comparison with prior work.

## Research safeguards

- A fixed validation list is committed before training.
- Patient identity and recording identity are checked separately.
- Each synthetic recall sequence uses a KEY beat from one subject and N-only filler beats from a different subject. Filler annotations are distinct within each sequence, but may be reused across sequences. Paired probe comparisons use a crossed dyadic patient and training seed bootstrap, sharing each physical patient's multiplicity across KEY and filler roles and pairing the same resampled seeds across models.
- Continuous records are filtered before beat windows are extracted.
- The MLII lead is selected by signal name, not channel index.
- Per-record normalization is explicit and documented as a limitation.
- Test data never selects hyperparameters, thresholds, checkpoints, or early stopping.
- The source index retains all five AAMI annotation groups. The primary MIT-BIH task is explicitly four-class N, S, V, F. The synthetic CI demo uses the same four labels and asserts the four-logit model head; it is a software smoke test, not an empirical result. Q is excluded from model fitting, validation selection, and primary test scoring because its independent support is inadequate after paced-record exclusions. The four-class result is never described as five-class AAMI performance.
- Paired beat comparisons verify exact target beat identity by record and sample position. H1 and H2 use patient-cluster bootstrap intervals for seed-averaged predictions, so they condition on the registered training seeds. H5(a) uses crossed dyadic-patient and training-seed intervals for the synthetic probe. H5(c) uses crossed patient and training-seed intervals for the 12 second MIT-BIH comparison.
- Each run stores its protocol, seed, config fingerprint, parameter count, device, and code revision.
- Unrun experiments are reported as **not run**. No placeholder score is presented as evidence.

## Interpreting architecture ablations

A component ablation removes the corresponding module from model construction. Parameter counts therefore describe the modules that exist and participate in the selected architecture, not dormant branches kept in memory. The analysis reports the full model parameter count, the ablation parameter count, and the relative reduction beside each performance contrast.

These are component removal experiments, so parameter capacity changes with the ablation. Their contrasts must not be described as parameter matched causal effects. A capacity matched control is a separate experiment and must be designed and reported separately.

## Repository map

~~~text
configs/                 Experiment settings and fixed record lists
docs/                    Research protocol, decisions, references, gate reports
notebooks/               EDA and Colab entry points
report/                  Methods-first report, results added from CSV only
scripts/                 Download, preprocessing, training, profiling, reporting
src/ecgstudy/data/       MIT-BIH and PTB-XL data handling
src/ecgstudy/models/     Shared stem, LSTM, Transformer, Mamba, hybrid
src/ecgstudy/            Training, metrics, statistics, profiling utilities
tests/                   Unit and synthetic integration tests
results/                 CSVs, figures, tables, predictions (generated)
checkpoints/              Best model checkpoints (generated, not committed)
~~~

The original research instructions remain under DEEEP LEARNING. Their working copy is CLAUDE.md; project-specific records are under docs/.

## Setup

Python 3.10 or newer is required.

~~~bash
python -m venv .venv
# Windows PowerShell:
.venv/Scripts/Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

python -m pip install --upgrade pip
pip install -e ".[dev]"
~~~

For the optional official Mamba CUDA kernel, install a mamba-ssm build matching the local PyTorch, CUDA, compiler, and GPU. The pure PyTorch reference scan is intended for correctness checks and small runs. Its speed must not be presented as official fused-kernel performance.

## Verified workflow

Run the steps in order. A failing gate is a stop condition, not a reason to skip ahead.

~~~bash
# 1. Run compile and unit tests
python -m compileall -q src scripts tests
pytest -q

# 1a. Safely upgrade result ledgers from earlier project revisions
python scripts/migrate_result_ledgers.py --config configs/base.yaml

# 2. Check exact parameter matching
python scripts/check_parameter_match.py

# 3. Run the synthetic software smoke test
python scripts/run_experiment.py --demo

# 4. Download and preprocess MIT-BIH
python scripts/download_data.py --dataset mitbih
python scripts/preprocess.py --dataset mitbih --protocol strict_subject

# 5. Inspect class support, the split index, and preprocessing manifest
# Review data/processed/manifest_strict_subject.json and the generated index.
# Then record your human review. This writes G1 approval evidence.
python scripts/approve_data_pipeline.py --config configs/base.yaml --reason "Reviewed strict subject split, exclusions, preprocessing manifest, and per class support."

# 6. Verify model parameter matching and run the training only overfit gate
python scripts/check_parameter_match.py --config configs/base.yaml
python scripts/single_batch_overfit.py --config configs/base.yaml

# 7. Measure all four models for G4, using training and validation only
python scripts/measure_baseline.py --config configs/base.yaml

# 8. Review the measured budget and explicitly approve a tier
python scripts/approve_compute_tier.py --tier C --reason "Record the measured runtime and memory estimate."

# 9. Run the selected, restartable experiment tier
bash scripts/run_all.sh configs/base.yaml C

# 10. Rebuild analyses and report figures from the actual result files
python scripts/statistical_analysis.py --results results
python scripts/analyze_probe.py --results results
python scripts/evaluate_hypotheses.py --results results
python scripts/make_interpretability.py --config configs/base.yaml --results results
python scripts/make_tables.py --results results --config configs/base.yaml
python scripts/make_figures.py --results results --config configs/base.yaml
~~~

Tier A uses four context lengths and five seeds, with both PTB-XL resolutions. Tier B uses three context lengths and three seeds, with the 100 Hz PTB-XL condition. Tier C is a reduced MIT-BIH study with two context lengths and three seeds. Select the tier only after measured epoch time and memory use are entered in docs/decisions.md. Tier C is not equivalent to the complete registered study.

The primary Colab entry point is [notebooks/run_on_colab.ipynb](notebooks/run_on_colab.ipynb), with an [Open in Google Colab link for the audit branch](https://colab.research.google.com/github/Shudipto-creator/Four-Way-Sequence-Model-Study-on-Inter-Patient-ECG-Classification/blob/research/validity-audit/notebooks/run_on_colab.ipynb). Run its cells manually in order. It pins the source revision, stores experiment data in Drive, verifies the real Mamba CUDA path, and keeps G1, G4 approval, and the full experiment launch disabled until you explicitly enable them. The separate [DeepSeek Harness setup guide](docs/colab_harness_setup.md) describes an optional local bridge and is not required to run the notebook.

## Expected data

- MIT-BIH Arrhythmia Database: 48 half-hour recordings from 47 subjects, 360 Hz, two ECG signals. The protocol excludes the four paced records identified in the project specification.
- PTB-XL: 21,837 ten-second, 12-lead ECGs from 18,885 patients, with multi-label diagnostic statements. The 100 Hz and 500 Hz recordings are a sampling-resolution comparison, not different context durations.

Data are downloaded from PhysioNet at run time. Raw signals, caches, predictions, and checkpoints are not committed.

## Result provenance

The authoritative experiment records are:

- results/runs.csv
- results/efficiency.csv
- results/probe.csv
- results/statistics/paired_patient_bootstrap_seed_averaged.csv
- results/statistics/probe_pairwise_accuracy.csv
- results/statistics/hypothesis_verdicts.csv

For each completed run, the associated checkpoint, metadata JSON, history CSV, and prediction file are stored under checkpoints/ and results/. A result can appear in the report only when it traces back to those files and its exact configuration.

## Scope and limitations

This is an offline research benchmark, not a medical device and not intended for clinical decision-making. The synthetic recall task is diagnostic only and cannot establish clinical benefit. Per-record normalization uses full-record statistics. The pure PyTorch Mamba fallback is substantially slower than the official CUDA kernel and must be identified in every speed comparison. The experiment tier depends on measured compute resources. The conventional MIT-BIH record split has the known 201/202 subject crossing, so it is reported separately from the strict-subject protocol.

## References and data sources

See docs/references.bib and docs/literature_notes.md. References with unverified bibliographic details are marked as pending and should not be used in a final submission until checked.

## Supplemental control workflow

Run this separate gate sequence after the strict subject split has been reviewed and G1 has been approved. RR feature preparation requires the current G1 approval. Every later gate is bound to the current source revision, both configuration files, the data split, and RR artifacts. If any of those change, regenerate the affected gates.

First prepare and test the annotation assisted RR features, then measure and approve the supplemental model conditions:

```bash
python scripts/prepare_rr_features.py --config configs/base.yaml
python scripts/check_supplemental_capacity.py --config configs/base.yaml --supplemental-config configs/supplemental.yaml
python scripts/single_batch_overfit_supplemental.py --config configs/base.yaml --supplemental-config configs/supplemental.yaml
python scripts/measure_supplemental_baseline.py --config configs/base.yaml --supplemental-config configs/supplemental.yaml
python scripts/approve_supplemental_compute.py --config configs/base.yaml --supplemental-config configs/supplemental.yaml --reason "Reviewed the measured GPU time and peak memory for all nine unique supplemental conditions."
python scripts/select_supplemental_learning_rates.py --config configs/base.yaml --supplemental-config configs/supplemental.yaml
python scripts/check_supplemental_gates.py --config configs/base.yaml --supplemental-config configs/supplemental.yaml
```

The gates are separate: G2 records actual model capacity, G3 checks balanced single batch overfit, G4 measures one training and validation epoch for every unique model and context and requires a separate budget approval, and G5 selects learning rates from the fixed validation set only. Do not run final supplemental training until every gate passes.

Run the final supplemental matrix with:

```bash
bash scripts/run_supplemental_matrix.sh configs/base.yaml configs/supplemental.yaml
```

The matrix contains 40 waveform runs, two models across four contexts and five seeds, plus five RR only runs, one per seed. RR only receives no waveform and is fitted once at the three second reference. Its same predictions are reused in comparisons at all four waveform contexts. This gives 45 unique fitted runs, not 60. Before any supplemental fit, the runner verifies all 80 primary Tier A runs, their artifact hashes, and exact held out beat identities. The top level runner launches this combined matrix only for Tier A. Tier B and Tier C skip it because they do not contain all four windows and five seeds. The matrix writes to a separate supplemental result area and ledger. The comparisons are exploratory and do not change the primary hypotheses.

RR features include future annotation timing. RR based results are offline, annotation assisted oracle controls, not causal or deployable real time models. The supplemental models are not parameter matched to the four primary models, so every comparison reports model capacity and no causal claim is made about architecture components.

## Current implementation status

| Component | Status |
|---|---|
| Primary four model implementation and registered hypotheses | Code and protocol checks implemented |
| Strict subject data split and preprocessing | Implemented, current data approval must be regenerated on the frozen revision |
| Paired beat identity and patient and seed inference | Implemented and tested |
| Hybrid ablation capacity and metadata validation | Implemented and tested |
| Supplemental multiscale CNN, waveform plus RR, and RR only controls | Separate gated code path implemented |
| RR feature derivation and train only scaling | Implemented, feature artifacts not yet generated on the frozen revision |
| RR only context handling | One context independent model per seed, predictions reused for waveform context comparisons |
| Supplemental G2, G3, G4, approval, LR selection and run scripts | Implemented, gates and training not yet executed |
| Current GitHub Actions run | 310 tests passed, parameter spread 7.119 percent, four class demo and report smoke tests passed |
| Full MIT BIH and PTB XL experiments | Not run |
| Empirical model scores | Not available |

The CI checks validate the software and synthetic smoke path only. They do not validate model performance or publication readiness. The main and supplemental data gates, RR feature preparation, measured compute review, and learning rate selection must be completed on the frozen source revision before final training. No final training has been launched by this audit.
 
## Compute-budget gate

After preprocessing, run the measured one-epoch baseline for all four models:

~~~bash
python scripts/check_parameter_match.py
python scripts/single_batch_overfit.py
python scripts/measure_baseline.py
~~~

Inspect results/gates/G4_compute_budget.json, record the tier estimate and rationale in docs/decisions.md, then approve the tier explicitly:

~~~bash
python scripts/approve_compute_tier.py --tier C --reason "Document the measured time and memory budget here."
~~~

The full orchestration command checks that the G4 approved tier matches its argument. It also reruns the parameter check and training-only overfit gate before launching the experiment matrix.


- The draft research audit requires a multi-scale CNN, waveform plus RR, and annotation assisted RR only supplemental controls before final training. RR only is context independent because it receives no waveform. It is trained once per seed and paired against each waveform context using the same predictions, not counted as four independent context runs. The RR control is offline and uses reference beat locations, not a deployable QRS detector.
