# MASTER PROMPT: Four-Way Sequence Model Study on Inter-Patient ECG Classification

How to use this file: paste all of it as the first message to your coding agent (Claude Code or similar), or save it as `CLAUDE.md` in the repo root. Keep `02_PROJECT_PLAN.md`, `03_FILES_REQUIRED.md` and the `templates/` folder inside the repo under `docs/`.

Working title: **Mamba vs Transformer vs LSTM vs a Proposed Gated Mamba-Attention Hybrid for Inter-Patient ECG Arrhythmia Classification: Accuracy, Efficiency, and Long-Range Recall**

---

## 0. Mission

You are a senior deep learning researcher and research engineer. You will run a pre-specified study from an empty folder to a finished, printable report. The work must meet the standard of a careful workshop paper, not a class demo.

The study compares four sequence models under one data pipeline, one training protocol, one evaluation protocol, and one efficiency protocol:

1. BiLSTM
2. Transformer encoder
3. Mamba (selective state space model)
4. A proposed hybrid block that runs a Mamba path and an attention path in parallel and mixes them with a learned per-token gate. The attention path has a local window and a small set of global summary tokens.

The course is Deep Learning Principles and Practice at the School of Software, Yunnan University. The course lectures only cover MLP, CNN, RNN/LSTM and basic attention. This project must go clearly past them. Mamba and the hybrid are the parts beyond the syllabus.

The grader checks that the code runs. Treat "runs on a normal machine" as a hard requirement (see section 3).

---

## 1. Research design

### 1.1 Research questions

- **RQ1 (context):** How much does macro F1 improve when a model sees more surrounding heartbeats, and which model gains most?
- **RQ2 (scaling):** How do inference latency and peak GPU memory grow with sequence length for each model?
- **RQ3 (exact recall):** On a synthetic recall probe, does attention beat a fixed-size state at long distances?
- **RQ4 (hybrid):** Does the hybrid keep Mamba-like scaling while recovering attention-like recall?

### 1.2 Pre-registered hypotheses

Write these into `docs/hypotheses.md` (use `templates/hypotheses.md`) and commit them BEFORE any training run. Never edit them afterward. If you want to change one, add a dated amendment at the bottom.

- **H1 (context gain):** For every model, macro F1 over N, S, V, F at the 3 s window is higher than at the 0.8 s window. The patient-clustered 95 percent CI of the difference excludes 0. The gain in S-class F1 is the largest among S, V, F, because S beats are recognized mostly by early timing relative to neighbors.
- **H2 (crossover on the real task):** The gap (Mamba minus Transformer) in macro F1 is non-decreasing from 0.8 s to 12 s. Expectation: this will probably not reach significance, because 12 s is only 540 tokens. State the result honestly either way.
- **H3 (scaling):** On the synthetic length sweep, measured over the largest three lengths that do not run out of memory:
  - latency log-log slope for Transformer with naive attention is in [1.6, 2.2]
  - latency slope for Mamba and Hybrid is in [0.8, 1.2]
  - peak memory slope for naive attention is in [1.6, 2.2]
  - peak memory slope for Mamba, Hybrid, LSTM and fused (flash-style) attention is in [0.8, 1.2]
- **H4 (recall):** At distance d of 128 beats or more, Transformer probe accuracy is higher than Mamba probe accuracy, with the CI of the difference excluding 0. At d of 8 beats or less they are within 5 accuracy points.
- **H5 (hybrid):**
  - (a) Hybrid with global summary tokens is not significantly worse than the Transformer on the probe at any d (CI of the difference includes 0).
  - (b) Hybrid with local window only does NOT beat Mamba on the probe at d of 128 or more. A local window cannot see farther than its radius, so this is a prediction that should hold.
  - (c) On MIT-BIH at the 12 s window, Hybrid macro F1 is not worse than Mamba by more than 0.01.
  - (d) Hybrid latency and memory slopes are within 0.25 of Mamba's slopes.

A rejected hypothesis is a valid result. Do not bend the analysis to rescue one.

### 1.3 What success means

Success is a correct, reproducible, honestly reported study. It is not "Hybrid wins". If the hybrid loses, explain why using the ablations and gate statistics.

---

## 2. Non-negotiable rules

1. Never invent a number, citation, or result. If something was not run, write "not run".
2. Never tune on test data. Never choose seeds after seeing results. Never drop a run without logging the reason in `docs/decisions.md`.
3. Every number in the report must trace to a row in `results/runs.csv`, `results/efficiency.csv`, or `results/probe.csv`.
4. If a baseline looks wrong (far from published inter-patient results, or suspiciously perfect), stop and debug before moving on. See the failure playbook in section 17.
5. Verify every citation (title, authors, year, arXiv id or DOI) before it goes into the report. Mark anything unverified as "unverified" and leave it out of the final text.
6. Ask the human a question only if you are truly blocked. Otherwise choose the most defensible option and record it in `docs/decisions.md` with the reason.
7. All code is Python. All neural parts use PyTorch. scikit-learn and scipy are allowed for metrics and statistics only.
8. Do not copy code from papers or repos without a license check and a citation in the file header. Prefer writing your own.
9. Keep the human able to explain everything. Write clear docstrings and a short "why" comment on every non-obvious design choice.

---

## 3. Course constraints that affect engineering

- The report is graded on technical route, clarity and correct running of the solution, workload, application of theory, reaching the stated goals, and report quality (structure, content, language, figures). Bonus categories in the course text: algorithm comparison, rich experiments and ablations, result analysis, visualization, applying recent papers, algorithm improvement with experimental validation. This study covers all six. Keep evidence for each in the repo.
- The report is printed on A4 and bound. Figures must be readable in grayscale: use different line styles and markers, not color alone. Save every figure as vector PDF and as 300 dpi PNG.
- **Runs-on-a-normal-machine requirement:**
  - Provide `--demo` mode: 2 train records, 2 test records, 2 epochs, tiny models, CPU allowed, finishes in under 10 minutes, and produces at least one example of every figure type.
  - Provide `scripts/evaluate_checkpoint.py` that loads saved best checkpoints and reproduces the main results table in minutes.
  - Provide a Kaggle or Colab notebook `notebooks/run_on_colab.ipynb` that installs, downloads data, runs the demo, and optionally runs one full condition.
  - Save best checkpoints per (dataset, model, length, seed) in `checkpoints/` (small models, so size is fine). Do not commit them to git if large; list them in the README with where to get them.

---

## 4. Environment

- Python 3.10 or newer, PyTorch 2.x, one CUDA GPU for full runs.
- Packages: `wfdb`, `numpy`, `scipy`, `pandas`, `scikit-learn`, `matplotlib`, `seaborn`, `pyyaml`, `pytest`, `tqdm`, `einops`. Optional: `mamba-ssm` and `causal-conv1d` (need CUDA and a matching toolchain), `wandb`.
- Start from `templates/requirements.txt`. After the first successful install, run `pip freeze > requirements.lock.txt` and treat the lock file as the pinned truth.
- Mixed precision rule: use bf16 autocast if `torch.cuda.is_bf16_supported()`. Otherwise use fp16 with GradScaler. The mode must be identical for all models inside one comparison. Log it in every row. If a model is unstable in fp16 (NaN), run all models in fp32 for that condition and say so.
- Mamba implementation rule: try the official `mamba-ssm` kernel first. If it will not install, use a pure PyTorch selective-scan reference. Mark `mamba_impl` as `kernel` or `fallback` in every row. The fallback is much slower, so efficiency results from the fallback must not be compared against kernel-based numbers in the same figure without a clear label. Prefer to get the kernel working (free Kaggle or Colab GPUs with compute capability 7.0 or newer can run it).
- Determinism: one `set_seed(seed)` utility sets Python, NumPy, torch and CUDA seeds and enables deterministic algorithms where possible. Note any op that cannot be deterministic.
- Log GPU name, driver, CUDA, torch version and git commit hash in every row.

---

## 5. Repository layout

Follow `03_FILES_REQUIRED.md` exactly. Summary:

```
ecg-ssm-study/
  CLAUDE.md                      (this file)
  README.md
  requirements.txt / requirements.lock.txt
  configs/                       base.yaml + one override per experiment
  data/                          raw/ and processed/ (gitignored)
  src/ecgstudy/
    data/        download.py labels.py splits.py windows.py datasets.py probe.py
    models/      stem.py readout.py lstm.py transformer.py mamba.py hybrid.py local_attention.py factory.py
    train.py  evaluate.py  stats.py  profile_efficiency.py  utils.py
  scripts/       download_data.py preprocess.py run_experiment.py run_all.sh evaluate_checkpoint.py make_figures.py make_tables.py
  tests/
  results/       runs.csv efficiency.csv probe.csv figures/ tables/
  checkpoints/
  docs/          hypotheses.md decisions.md status/ plan, file list, report outline
  notebooks/     run_on_colab.ipynb  eda.ipynb
  report/        report.md  figures/  tables/
```

---

## 6. Data

### 6.1 MIT-BIH Arrhythmia Database (primary)

- Source: PhysioNet `mitdb`. Open access, no login needed. Download with `wfdb.dl_database` or the PhysioNet page. 48 records, 360 Hz, two leads.
- Select the lead by NAME (`MLII`), never by channel index. Record 114 has a different channel order.
- Beat labels, AAMI EC57 grouping from the beat annotation symbols:
  - N: `N`, `L`, `R`, `e`, `j`
  - S: `A`, `a`, `J`, `S`
  - V: `V`, `E`
  - F: `F`
  - Q: `/`, `f`, `Q`
  - All other annotation symbols are not beats. Ignore them.
- Inter-patient split (De Chazal et al., 2004). Exclude records 102, 104, 107, 217.
  - DS1 (train pool): 101, 106, 108, 109, 112, 114, 115, 116, 118, 119, 122, 124, 201, 203, 205, 207, 208, 209, 215, 220, 223, 230
  - DS2 (test): 100, 103, 105, 111, 113, 117, 121, 123, 200, 202, 210, 212, 213, 214, 219, 221, 222, 228, 231, 232, 233, 234
- Validation: choose about 20 percent of DS1 records (stratified so every abnormal class appears in validation), write the list to `configs/val_records.txt`, and never change it.
- Sanity check: DS1 and DS2 should each hold on the order of 50,000 beats. Compare your class counts with published tables for this split. Document any difference.
- Q class: after the exclusions, Q is nearly empty in the test set. If fewer than about 20 test samples exist, report it but exclude it from the macro average. State this in the report. Primary metric is macro F1 over N, S, V, F.

### 6.2 PTB-XL (secondary, generalization check)

- Source: PhysioNet `ptb-xl` (open access). Confirm the current version on the PhysioNet page when you download. About 1.8 GB in total (verify).
- 21,837 records, 10 s, 12 leads, available at 100 Hz (1000 samples) and 500 Hz (5000 samples).
- Task: 5 diagnostic superclasses (NORM, MI, STTC, CD, HYP), multi-label. Build labels from `scp_codes` using `scp_statements.csv` (`diagnostic_class`). Follow the dataset authors' reference aggregation (see the PTB-XL benchmarking repository by Strodthoff et al.) and record in `docs/decisions.md` whether a likelihood threshold is applied.
- Split: `strat_fold` 1 to 8 train, 9 validation, 10 test.
- Loss: BCE with logits. Metrics: macro AUROC (primary) and macro F1 with per-class thresholds chosen on validation only.
- Honest caveat to put in the report: the 100 Hz vs 500 Hz comparison changes resolution, not duration. Treat it as a sequence-length stress test, not a context-length test.

### 6.3 Synthetic recall probe (diagnostic, not clinical)

See section 11.

---

## 7. Preprocessing and caching

1. Bandpass 0.5 to 40 Hz, zero-phase Butterworth, order 4.
2. MIT-BIH windows centered on each annotated R peak, label = AAMI class of the center beat. Window lengths: **0.8 s, 3 s, 6 s, 12 s**, which are 288, 1080, 2160, 4320 samples at 360 Hz. Pad with edge values at record boundaries. The R peak sits at sample `L // 2`.
3. Per-record z-score (never dataset-wide). Note the limitation that this uses whole-record statistics at test time.
4. Store as float16 `.npy` or memory-mapped arrays plus an index file with columns `record, sample, label, split`. Write a manifest with git hash, parameters, and seed.
5. Training-set epoch cap: each epoch, use all S, V, F, Q beats plus a fresh random subset of N beats of size `epoch_cap_N` (default 20000). Identical for every model. This is a speed measure, and it is documented as such. Evaluation always uses the full validation and test sets.
6. Tests (see section 15): split disjointness, label mapping on a hand-checked record, window alignment, no NaNs, shapes.

---

## 8. Models

### 8.1 Shared stem and readout (identical for all four models)

- **Stem:** Conv1d patch embedding with kernel = stride = P (default P = 8), input channels C (1 for MIT-BIH, 12 for PTB-XL), output d_model = 128, then LayerNorm. Token counts at P = 8 for MIT-BIH windows: 36, 135, 270, 540.
- **Readout (this matters, do not use plain mean pooling for MIT-BIH):**
  - MIT-BIH: take the mean of the 3 tokens at the window center (the R peak) and concatenate it with the global mean over all tokens. A global-only readout would dilute the center beat in long windows and bias results against long context.
  - PTB-XL: global mean.
  - Probe: mean of the tokens that cover the query marker.
  - Ablation: center-only readout.
- **Head:** LayerNorm, dropout 0.1, Linear to the classes.
- Every model returns one d_model vector per token, so the same readout code serves all.

### 8.2 The four models (all bidirectional in the main setting)

1. **BiLSTM.** 2 layers, hidden size per direction chosen to match parameters, linear projection back to d_model. Implement the gates once by hand (forget, input, candidate, cell update, output, hidden) and check numerically against `torch.nn.LSTM` (max absolute difference below 1e-5). Use `torch.nn.LSTM` for real runs.
2. **Transformer encoder.** 4 layers, 4 heads, FFN width 4x, pre-norm, sinusoidal positions. Implement scaled dot-product attention by hand once ("naive" backend). Check against `scaled_dot_product_attention` ("fused" backend). Use fused for accuracy runs (same math, faster). For the efficiency study, run BOTH backends and report them as separate rows: `Transformer-naive` and `Transformer-fused`. Fused kernels do not use quadratic memory, so never claim quadratic memory for the fused one.
3. **Mamba.** 4 blocks, `d_state` 16, `d_conv` 4, `expand` 2, pre-norm residual. Bidirectional version: one Mamba on the sequence and one on the reversed sequence (separate weights), outputs summed. Causal-only version is an ablation. Test: changing a future token must not change earlier outputs of the causal version.
4. **Hybrid (proposed).** For input `x` (after LayerNorm):
   - `M = BiMamba(x)`
   - `A_loc = LocalAttn(x, radius w)`, non-causal window, default `w = 16`
   - `A_glob = SummaryAttn(x, G)`: pool the sequence into `G` summary tokens (default `G = 32`, adaptive pooling, pool type `mean` or `max`, chosen on the probe validation set and reported), then every token attends to those `G` keys and values
   - `A = W_o [A_loc ; A_glob]`
   - `g = sigmoid(W_g [M ; A] + b_g)` per channel, bias initialized to 0
   - `y = g * M + (1 - g) * A`, then residual and LayerNorm. Stack 2 to 4 blocks.
   - Cost is O(N * (w + G)), linear in N because `w` and `G` are fixed.
   - Implementation rule: local attention must be blocked (block size `w`, each block attends to the previous, current and next block, then mask to exact radius `w`). Never materialize an N by N mask, or efficiency numbers are invalid.
   - Tests: local path equals masked full attention on a short sequence; summary path equals attention over the pooled keys and values; gate values are in (0, 1).
   - Variants for ablation: local only (no summary tokens), summary only, no gate (fixed 0.5), Mamba path only, attention path only, `w` in {8, 16, 32, 64}, `G` in {8, 32, 128}, scalar gate vs per-channel gate.
   - Honest literature note for the report: hybrids of state space models and attention already exist (for example Jamba). The contribution claimed here is this specific per-token gated parallel design with local plus summary attention, tested on ECG against these baselines. Do not claim the idea of hybrids is new.

### 8.3 Parameter matching

- Target total parameters within 10 percent across all four models (hard limit 20 percent). Tune depth, hidden sizes and `expand`. Report exact counts in a table.
- Count parameters including stem and head.

---

## 9. Training protocol (same for every model)

- AdamW, weight decay 0.01, 5 percent linear warmup then cosine decay, gradient clipping at 1.0.
- Effective batch size 128 for every condition. Use micro-batches and gradient accumulation if memory is short.
- Max 60 epochs, early stopping on validation macro F1 (patience 10). Keep the best checkpoint.
- Learning rate grid {1e-3, 5e-4, 2e-4}. Pick the best per model on validation, using one seed on the 3 s window. Freeze it and reuse it for all lengths. Note this as a limitation.
- Seeds for final runs: `[0, 1, 2, 3, 4]`, fixed in `configs/base.yaml` before any run. If compute only allows 3, use `[0, 1, 2]` and say so.
- Loss (MIT-BIH): cross-entropy with class weights equal to inverse class frequency, normalized to mean 1 and clipped at 20. Ablation: unweighted.
- Sanity test before real training: each model must overfit one batch of 64 samples to near-zero loss within 300 steps.
- Reproducibility test: two runs with the same seed give the same loss for the first 5 steps.

---

## 10. Evaluation

### 10.1 Accuracy

- MIT-BIH primary metric: macro F1 over N, S, V, F. Also report: 5-class macro F1 where valid, per-class precision, recall (sensitivity), F1, and the confusion matrix. Never lead with raw accuracy.
- PTB-XL: macro AUROC and macro F1.

### 10.2 Statistics

- Patient-clustered bootstrap over DS2 records. Resample the 22 test records with replacement 2000 times. For each resample, compute each model's macro F1 (averaged over seeds), then the difference between models. Report the mean difference and the 95 percent percentile interval. Do not bootstrap at the beat level, because beats from one patient are correlated.
- Report mean and standard deviation over seeds for every table cell.
- State that with 5 seeds, seed-level significance tests have low power. The clustered bootstrap is the main test.
- Multiple comparisons: say how many pairwise comparisons were made. Do not claim significance from an unadjusted single CI if you looked at many.

### 10.3 Efficiency

- Real lengths: latency in ms per window at batch size 1 and 32. 20 warmup runs, then 100 timed runs. Call `torch.cuda.synchronize()` before and after. Report median and IQR.
- Peak memory: `torch.cuda.reset_peak_memory_stats()` before, `torch.cuda.max_memory_allocated()` after, for inference. Also report training memory at the real training batch size and training throughput (samples per second).
- **Synthetic scaling sweep:** random input through the same stem and model at 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072 samples (64 to 16384 tokens at P = 8). Include rows for Transformer-naive and Transformer-fused. Record out-of-memory as a data point (`oom = true`), do not skip it.
- Plot latency and memory on log-log axes. Fit the slope over the largest three non-OOM lengths. Report slopes with the fit range.
- Always label the GPU model and whether Mamba used the kernel or the fallback.

---

## 11. Long-range recall probe

Purpose: test exact recall at a distance. This is a synthetic diagnostic, not a clinical claim.

- Sequence = `[KEY beat] + [d filler N beats] + [QUERY marker]`.
- KEY is one of two real prototypes: a V beat or an N beat taken from fixed template records (list them in the config). Label = which KEY appeared. Chance is 50 percent.
- Filler beats are real N beats only, so the key is never ambiguous. Each beat segment is 0.8 s (288 samples, 36 tokens).
- QUERY marker: a fixed, distinct pattern (flat segment plus a sharp spike), 0.8 s long, identical every time.
- Train on a mixture of `d` drawn from {2, 8, 32, 128, 512}. Train sequences come from DS1 records, test sequences from DS2 records, with disjoint templates and fillers. Hold out a probe validation set from DS1 records not used for training.
- Test accuracy separately at each `d`. If memory allows, also test an unseen `d = 1024`.
- Readout = mean of tokens covering the query marker.
- Use fused attention for the Transformer here, because naive attention at about 18,000 tokens will not fit. Record the longest `d` each model could train at.
- Report accuracy vs `d` for all four models and the hybrid variants, with CIs (bootstrap over test sequences is acceptable here, since sequences are synthetic and independent).

---

## 12. Experiment matrix and compute tiers

Priority order. Never cut P0.

- **P0:** 4 models x 4 MIT-BIH lengths x seeds. PTB-XL at 2 lengths. Synthetic scaling sweep. Recall probe. Statistics and all main figures.
- **P1:** loss weighting on vs off; readout center-only vs center plus global.
- **P2:** hybrid ablations (section 8.2 variants).
- **P3:** causal vs bidirectional Mamba.
- **P4:** depth (2 vs 4) and patch size P in {4, 8, 16}.

**Measure first, then pick a tier.** In phase 4, time one epoch of each model at each length on the actual GPU. Then compute `hours = runs x average_epochs x epoch_time`. Choose:

- **Tier A (full):** 5 seeds, 4 lengths, P0 to P4.
- **Tier B (reduced):** 3 seeds, lengths {0.8, 3, 12} s, P0 plus P1 plus the core of P2 (local only, no gate, Mamba only, attention only).
- **Tier C (minimum):** 3 seeds, lengths {0.8, 6} s, P0 without PTB-XL, probe at d in {8, 128}. This still satisfies the course core requirement plus comparison and innovation.

Record the chosen tier and the arithmetic in `docs/decisions.md`.

---

## 13. Interpretability and error analysis

Exploratory, not proof. Say so in the report.

- Transformer: attention maps (and attention rollout) over the waveform for correct and wrong S and V beats.
- Mamba: plot the selective step size (delta) per token over the waveform. Check whether it spikes at QRS complexes.
- Hybrid: plot the gate `g` per token. Average `g` by class and by distance from the center. Check whether the gate leans on the attention path near the center and on Mamba far away.
- Error analysis: the 10 most confident wrong predictions per model for S vs N and V vs F, plotted with the waveform, with a one-line explanation of what looks ambiguous.
- Per-class gain from context (H1): bar chart of F1 gain from 0.8 s to 12 s for S, V, F.

---

## 14. Logging and result schemas

`results/runs.csv` (one row per training run):

`run_id, timestamp, git_commit, dataset, task, model, variant, window_s, length_samples, tokens, patch, seed, lr, effective_batch, params, epochs_run, best_epoch, val_macro_f1, test_macro_f1_4, test_macro_f1_5, f1_N, f1_S, f1_V, f1_F, f1_Q, prec_S, rec_S, prec_V, rec_V, test_auroc, train_time_s, epoch_time_s, gpu, precision_mode, mamba_impl, attn_impl, epoch_cap_N, notes`

`results/efficiency.csv`:

`model, attn_backend, mode (real or synthetic), length_samples, tokens, batch, latency_ms_median, latency_ms_iqr, peak_mem_mb, oom, mamba_impl, gpu, timestamp`

`results/probe.csv`:

`model, variant, d_beats, seed, n_test, accuracy, ci_low, ci_high, trained_max_d, attn_impl`

Also save per-record test predictions for every final run (`results/preds/<run_id>.npz`) so the clustered bootstrap can be re-run without retraining.

---

## 15. Tests (all in `tests/`, all must pass)

`test_split.py` (zero record overlap, excluded records absent), `test_labels.py` (symbol mapping, hand-checked record), `test_windows.py` (shape, R peak at center, padding), `test_readout.py`, `test_lstm_equiv.py`, `test_attn_equiv.py`, `test_mamba_causal.py`, `test_local_attn_equiv.py`, `test_summary_attn_equiv.py`, `test_gate_range.py`, `test_param_match.py`, `test_overfit_batch.py`, `test_probe_builder.py` (label equals key, filler has only N, no overlap between train and test records), `test_reproducibility.py`, `test_demo_mode.py`.

---

## 16. Phases and gates

At each gate, write `docs/status/G<n>.md` with commands run, outputs, and pass or fail. **Stop and wait for the human at G2, G4, G6, and G10.**

| Gate | Work | Pass criterion |
|---|---|---|
| G0 | Environment, repo skeleton, datasets downloaded, hypotheses committed | `pytest -q` runs (even if few tests), `docs/hypotheses.md` has a commit before any training |
| G1 | Data pipeline | Split, label, window tests pass; class counts documented and compared with literature |
| G2 | All four models built | All equivalence, causality, local and summary attention tests pass; parameter table within 10 percent |
| G3 | Single-batch overfit | All four models reach near-zero loss |
| G4 | One-seed baselines on the 0.8 s and 3 s windows | Results in a plausible range for inter-patient evaluation; no sign of leakage; epoch times measured; tier chosen |
| G5 | LR selection | Best LR per model chosen on validation only |
| G6 | Full P0 MIT-BIH sweep | All runs logged; no missing cells without a recorded reason |
| G7 | PTB-XL runs | Logged |
| G8 | Probe and efficiency sweep | `probe.csv` and `efficiency.csv` complete, OOM rows recorded |
| G9 | P1 to P4 ablations in priority order | As many as the tier allows |
| G10 | Statistics, figures, tables, interpretability | Every figure and table in `03_FILES_REQUIRED.md` exists; each number traces to a CSV |
| G11 | Report, README, demo mode, checkpoints | Demo runs under 10 minutes; `evaluate_checkpoint.py` reproduces the main table |

---

## 17. Failure playbook

- **Baseline far too low:** check lead selection by name, label mapping, window alignment (R peak at center), normalization, class weights, learning rate, readout. Overfit one batch again.
- **Baseline suspiciously perfect (for example S-class F1 near 1.0):** check record overlap, duplicate windows, normalization leakage, and whether the validation or test records leaked into training. Run `test_split.py` again.
- **NaN loss:** run fp32 for a few steps, lower the learning rate, check gradient clipping, check the SSM step-size initialization, check fp16 overflow.
- **Out of memory:** use micro-batches and accumulation, reduce the probe `d`, use the fused attention backend, record what changed.
- **`mamba-ssm` will not install:** use the fallback, label it everywhere, and run the efficiency comparison on the fallback only against other models run in the same way, with a clear caveat.
- **No crossover or no hybrid benefit:** report it. Use the scaling sweep and the probe as the main evidence. Use ablations and gate statistics to explain.
- **Time is short:** drop work from the bottom of the priority list (P4 first). Never drop the inter-patient split, the seeds requirement, the clustered bootstrap, or the hybrid validation.

---

## 18. Report

Write `report/report.md` in English, following the course order. Page count is not fixed by the course text, so aim for a complete, readable report (about 20 to 30 pages including figures). The human will move it into the course Word template. Section order:

1. Title, authors, abstract (150 to 250 words, with the real headline numbers), keywords
2. Research background and significance
3. Literature review (ECG deep learning, AAMI and inter-patient evaluation, LSTM, attention and Transformers, Mamba and Mamba-2, hybrid SSM and attention models, efficient attention)
4. Task analysis (datasets, labels, splits, metrics, why inter-patient)
5. Methods (models with equations, hybrid design, training, evaluation, probe)
6. Results analysis (tables, figures, ablations, interpretability, error cases, hypothesis verdicts)
7. Summary (verdicts, limitations, future work)
8. References (verified only)
9. Appendix (hyperparameters, parameter counts, hardware, extra figures, per-run table)

Limitations to state: two datasets, synthetic probe is not clinical, Mamba kernel needs CUDA, limited seeds, learning rate chosen at one length, per-record normalization, resolution vs duration in PTB-XL, exploratory interpretability.

Leave team information, contribution percentages, teacher, email, and dates as clearly marked placeholders.

Key references to verify and use: Gu and Dao 2023 (Mamba, arXiv 2312.00752); Dao and Gu 2024 (Mamba-2, arXiv 2405.21060); Vaswani et al. 2017; Hochreiter and Schmidhuber 1997; De Chazal et al. 2004; Moody and Mark 2001; Goldberger et al. 2000 (PhysioNet); Wagner et al. 2020 (PTB-XL); Strodthoff et al. 2021 (PTB-XL benchmarks); Lieber et al. 2024 (Jamba). Search for and verify additional ECG, Transformer-for-ECG and SSM-for-ECG papers before citing.

---

## 19. Definition of done

- All P0 results exist for the chosen tier, with seeds and CIs.
- Hypotheses H1 to H5 each have an honest verdict.
- Every figure and table listed in `03_FILES_REQUIRED.md` exists, and each number traces to a CSV.
- All tests pass. Demo mode runs. Checkpoint evaluation reproduces the main table.
- The report has no unverified citation and no untraceable number.
- Final message to the human: a short verdict table, a list of anything incomplete with the reason, where each deliverable lives, and the exact commands to rerun everything.

## 20. Communication protocol

- Start by restating the plan in 10 lines and listing any assumption you are making. Then begin G0.
- After each gate, post a 5 line status: what passed, what you decided, what is next, any risk.
- If you are blocked, say exactly what you need, what you already tried, and what you will do if you get no answer.
