# Four-Way Sequence Model Study on Inter-Patient ECG Classification

## Working title

**A Reproducible Benchmark of Sequence Modeling Architectures for Inter-Patient ECG Beat Classification**

**Course:** Deep Learning Principles and Practice  
**School:** School of Software, Yunnan University  
**Student, teacher, group, and submission date:** [Complete using the course cover sheet]

> **Research status:** This is a methods-first report draft. No full MIT-BIH or PTB-XL training experiment has been run in the repository environment. Numerical results, confidence intervals, scaling slopes, and hypothesis verdicts are intentionally not supplied. Replace the marked sections only from the committed result ledgers after the runs complete.

## Abstract

This benchmark compares four sequence modeling approaches for inter-patient ECG beat classification: a bidirectional long short-term memory network (BiLSTM), a Transformer encoder, a selective state-space model (Mamba), and one gated hybrid configuration that combines a bidirectional Mamba branch with local and global-summary attention. The primary task uses AAMI beat classes from the MIT-BIH Arrhythmia Database and evaluates context windows of 0.8, 3, 6, and 12 seconds. The experimental design shares the patch embedding, classification head, training procedure, patient-level data partitioning, and evaluation rules across model families. A secondary PTB-XL task examines five diagnostic superclasses at two released sampling resolutions. A separate synthetic exact-recall probe tests whether sequence models retain a labeled beat when a query marker is separated from it by an increasing number of normal beats. The study also measures inference latency and peak memory across increasing sequence lengths. The report will state results only when the corresponding run, prediction, configuration, and checkpoint have been recorded. The intended contribution is a reproducible open-source benchmark protocol, with patient-aware splits, shared preprocessing and training controls, exact prediction alignment, transparent uncertainty analysis, and a documented compute profile. The hybrid is one evaluated candidate, not a newly claimed architecture. The benchmark's value depends on completing its baseline, ablation, and external validation requirements.

**Keywords:** electrocardiogram, arrhythmia classification, inter-patient evaluation, Transformer, Mamba, state-space model, long-range context

## 1. Research background and significance

Electrocardiograms are routinely used to inspect cardiac electrical activity. Automated beat classification can support large-scale signal analysis, but a high score on a random beat split does not necessarily mean that a model will generalize to a new person. Beats from the same recording share patient-specific morphology, acquisition conditions, and noise. For that reason, this study separates development and test recordings at the patient level wherever the database allows it and reports the conventional record split separately when strict separation is not possible.

The MIT-BIH Arrhythmia Database contains 48 half-hour recordings from 47 subjects. Two recordings, 201 and 202, belong to the same subject. The commonly used De Chazal DS1/DS2 partition places these recordings on opposite sides of the split. It is record-disjoint, but it is not fully subject-disjoint. This project therefore uses a stricter primary split that places both records in the development pool and removes record 202 from the primary test pool. The conventional split remains available as a separately labelled sensitivity benchmark. This correction makes the patient-generalization claim more defensible, at the cost of one fewer test recording.

The benchmark evaluates four model families that represent distinct ways to process context. LSTM uses gated recurrent state updates. The Transformer uses content-dependent pairwise attention. Mamba uses input-dependent state-space parameters and a selective recurrence. One hybrid configuration runs a state-space branch and two attention branches in parallel, then uses a per-token gate to mix their outputs. This combination is treated as an engineering design under evaluation, not as a novel architecture claim. The central question is not whether one model family is universally better. It is whether the different ways of carrying context produce measurable differences in ECG classification, memory use, latency, and an intentionally separate exact-recall task.

## 2. Research questions and registered hypotheses

The hybrid hypotheses use separate endpoints and decision rules. H5(a) compares full Hybrid with full Transformer on synthetic probe accuracy at every registered distance. Its absolute non-inferiority margin is 0.05, reusing the five percentage point tolerance already registered for the same probe accuracy endpoint in H4. Confirmation requires every lower 95 percent confidence bound for Hybrid minus Transformer to exceed negative 0.05. The intervals cross patient nodes and matched training seeds. This is a benchmark tolerance, not a clinical threshold, and the extension of H4's near distance tolerance to every distance is recorded as a dated protocol amendment. H5(c) is a separate 12 second strict subject MIT BIH macro F1 comparison of full Hybrid against Mamba, with its original 0.01 analytical margin and the same crossed patient and seed inference. Neither margin establishes clinical equivalence.

The project follows the hypotheses in docs/hypotheses.md. They were committed before model training and must not be rewritten after results are seen.

- **RQ1, context:** How does macro F1 over N, S, V, and F change as the ECG window grows?
- **RQ2, scaling:** How do inference latency and peak memory change as token length grows?
- **RQ3, exact recall:** How does classification accuracy change when a query is increasingly far from its key beat?
- **RQ4, hybrid:** Does the gated combination retain useful state-space behavior while recovering attention-like access to distant tokens?

The registered hypotheses H1 to H5 include context gains, scaling slopes, recall differences, and hybrid comparisons. A rejected hypothesis is a valid outcome. The analysis will not modify thresholds or remove runs to make a hypothesis pass.

## 3. Data and task definition

### 3.1 MIT-BIH Arrhythmia Database

The source index preserves annotations from all five AAMI superclasses. The primary classification task is four-class N/S/V/F. Q annotations are retained for provenance and support accounting, but excluded from primary model training, validation selection, and primary test evaluation because only four, four, and seven Q beats were present in the reviewed train, validation, and test cohorts. The model therefore produces four logits. This study is not a five-class AAMI classifier. The annotation groups are:

| Class | Annotation symbols |
|---|---|
| N | N, L, R, e, j |
| S | A, a, J, S |
| V | V, E |
| F | F |
| Q | /, f, Q |

Symbols not listed in these groups are not used as beat targets. The MLII signal is selected using its lead name, rather than assuming the same signal column in every record. The four paced records 102, 104, 107, and 217 are excluded according to the registered protocol.

The conventional DS1 and DS2 recording lists are specified in configs/base.yaml. For the primary strict-subject condition, record 202 is assigned to the development side with record 201. The fixed validation records are 114, 115, 119, 124, and 203. The complete assignment is produced by the split utility and stored in the preprocessing manifest. The preprocessing gate must stop if the validation records do not contain the pre-specified abnormal classes.

### 3.2 PTB-XL

PTB-XL is a secondary multi-label diagnostic task with five superclasses: NORM, MI, STTC, CD, and HYP. The official stratified-fold convention uses folds 1 to 8 for training, fold 9 for validation, and fold 10 for testing. The 100 Hz and 500 Hz records are both 10 seconds long. Comparing them is a sampling-resolution stress test, not a comparison of context duration.

### 3.3 Synthetic exact-recall probe

The probe presents a key beat, a sequence of N-class filler beats, and a fixed query marker. The label indicates whether the key beat belongs to N or V. Probe results are diagnostic only. They do not show clinical benefit and must never be combined with MIT-BIH or PTB-XL performance.

## 4. Preprocessing

MIT-BIH records are filtered as continuous signals with a fourth-order, zero-phase Butterworth bandpass from 0.5 to 40 Hz. Per-record z-score normalization is applied. Each target beat is indexed by its annotated sample and AAMI class. Windows are sliced lazily around the annotated R peak at lengths 0.8, 3, 6, and 12 seconds. At a 360 Hz sample rate, their lengths are 288, 1080, 2160, and 4320 samples. Edge values pad windows that cross recording boundaries.

Per-record normalization uses statistics from the complete recording, including a test recording at inference time. It is not a strict streaming normalization strategy and is recorded as a limitation. Raw data, caches, predictions, and checkpoints are not committed to Git.

## 5. Model architectures

All MIT-BIH models use the same one-dimensional patch stem with kernel and stride 8, output width 128, and LayerNorm. The readout averages the three tokens around the annotated center and concatenates this vector with the global token mean. This preserves local information about the target beat while giving the model access to surrounding context. The head uses LayerNorm, dropout, and a linear classifier.

### 5.1 BiLSTM

The recurrent baseline uses a two-layer bidirectional LSTM. Its hidden width is selected to keep its trainable parameter count close to the other models. A manually written LSTM cell is tested against PyTorch's implementation before the optimized module is used for experiments.

### 5.2 Transformer

The Transformer uses four pre-normalized encoder layers, four attention heads, a feed-forward width four times the embedding dimension, and sinusoidal positional encodings. The fused scaled-dot-product attention backend is used for accuracy experiments. A naive reference backend is retained for implementation checks and the efficiency comparison. Fused attention is not described as having the same memory behavior as naive attention.

### 5.3 Mamba

Mamba uses a selective state-space operation. In simplified notation, a continuous state-space system has a state update and output relation:

\[
h'(t)=Ah(t)+Bx(t), \qquad y(t)=Ch(t).
\]

Mamba makes important parameters input-dependent. The discretization step and the input and output projections vary with the sequence content. The implementation in this repository contains a transparent pure-PyTorch selective scan and an adapter for the official CUDA package. The implementation used by each run is recorded. Fallback timings are never presented as kernel timings.

The main ECG setting uses separate forward and reverse sequence branches and combines their outputs. The causal reference is tested independently so the effect of future information can be checked.

### 5.4 Proposed gated Mamba-attention hybrid

The hybrid runs three branches in parallel after LayerNorm: bidirectional Mamba, exact-radius local attention, and attention over a fixed number of pooled global summary tokens. The two attention outputs are concatenated and projected to the model width:

\[
A_t = W_o[A^{\mathrm{local}}_t;A^{\mathrm{summary}}_t].
\]

The per-channel gate and mixed representation are:

\[
g_t=\sigma(W_g[M_t;A_t]+b_g),\qquad
z_t=g_t\odot M_t+(1-g_t)\odot A_t.
\]

The block returns a residual update followed by final normalization. Local attention uses a sliding neighborhood and never creates a full token-by-token attention matrix. With fixed local radius and a fixed number of global summary tokens, its attention work is linear in sequence length. Existing state-space and attention hybrids such as Jamba are acknowledged in the literature review. The experiment evaluates this particular gated local-plus-summary design for ECG; it does not claim the general hybrid concept is new.

### 5.5 Supplemental CNN and timing controls

These controls are separate from the registered four family comparison and do not enter H1, H2, H5(a), or H5(c).

The multi scale CNN uses three parallel one dimensional convolution branches with kernel widths 7, 15, and 31 samples and stride 8. Each branch emits 32 channels. Their outputs are concatenated, projected to width 128, and passed through two residual convolution blocks with kernel width 5 and dilation rates 1 and 2. The same center plus global readout is then used for four class classification.

The waveform plus RR condition uses the same waveform encoder and readout. A separate RR branch maps nine timing values through a 32 unit layer and a 64 unit representation, then fuses that vector with the waveform representation before the four class head. The RR only control uses a 9 value input branch and receives no waveform samples.

The nine RR inputs contain six timing values and three validity masks. The timing values are the preceding RR interval, following RR interval, median of the previous five RR intervals, preceding interval divided by that median, following interval divided by that median, and preceding interval divided by following interval. The masks indicate whether a preceding interval, following interval, and full historical window are available. These values are derived from beat sample positions only. Annotation symbols and target labels do not enter the feature values. Q annotations are retained as timing landmarks.

Continuous RR values are standardized using medians and interquartile ranges fitted on training records only. Validity masks remain binary and are not scaled. The following RR interval uses a future reference annotation, so every RR based condition is an offline, annotation assisted oracle control. It is not a deployable causal model.

The RR only model is context independent because it receives no waveform. It is fitted once per seed, with the 3 second loader setting recorded only for interface compatibility, and its same predictions are reused in comparisons at every waveform context. It is not counted as four separate context runs. The complete supplemental design therefore has 40 waveform model runs plus 5 RR only runs, for 45 fitted runs.

## 6. Training protocol

The planned optimizer is AdamW with weight decay 0.01, linear warmup over 5 percent of the training steps, cosine decay, and gradient clipping at 1.0. The effective batch size is 128, using micro-batches and gradient accumulation as required. Early stopping monitors validation macro F1 with patience 10, up to 60 epochs. The learning-rate candidates are 0.001, 0.0005, and 0.0002. One rate is selected for each model using seed 0 and the 3 second validation condition only; the selected value is frozen for other MIT-BIH window lengths. Final seeds are fixed as 0 through 4 unless the measured compute budget justifies a documented reduced tier.

For the supplemental CNN and RR controls, each model selects its own learning rate from the same three candidate values using validation data only at the 3 second reference setting and seed 0. The selected rate is then frozen. The supplemental track has separate capacity, single batch overfit, measured compute, compute approval, learning rate, training, and profiling artifacts. Its final matrix contains 40 waveform runs and 5 context independent RR only runs. It is not combined with the primary four family result ledger.

Training uses inverse-frequency class weights for N, S, V and F only, normalized to mean one and clipped at 20. Q annotations are not presented to the model. Each epoch includes all abnormal primary-class training beats and a fresh random subset of up to 20,000 N beats. Validation and test evaluation use every eligible beat. No threshold, checkpoint, or model choice is selected using test data.

## 7. Evaluation and statistical analysis

The primary MIT-BIH metric is four-class macro F1 over N, S, V and F. Per-class precision, sensitivity, F1, support, and confusion matrices are reported. Q is excluded from model targets, validation selection and primary testing. Q support is reported separately from the immutable five-group annotation index. The four-class result must not be described as a five-class AAMI result.

Model results are summarized across the registered training seeds. H1 and H2 use patient-cluster intervals for seed-averaged predictions and therefore condition on the fixed seed set. For paired synthetic probe comparisons, including H4 and H5(a), uncertainty uses a crossed dyadic-patient and training-seed bootstrap. Unique physical patients are resampled once, and each sequence receives the product of the sampled multiplicities of its KEY patient and filler donor. The same patient multiplicity is applied when a person appears in either role, preserving dependence across roles. The same sampled seed IDs are applied to both models in every replicate. H5(c) uses a crossed patient and seed bootstrap for the MIT-BIH macro-F1 comparison. Beats and sequences are not treated as independent patients. The probe and MIT-BIH intervals are reported separately. Five seeds provide limited information about training randomness, and the broader family of pairwise comparisons still requires a multiplicity plan. Supplemental baseline comparisons use paired crossed patient and training seed intervals on exact matching test beat identities. They are descriptive only, have no multiplicity adjustment, and do not alter the original hypotheses. RR only predictions are reused at each waveform context because that model is context independent; the repeated pairwise contrasts are therefore dependent and must not be treated as separate replications.

PTB-XL uses binary cross-entropy with logits. Macro AUROC is the primary metric; class-specific F1 thresholds are selected on validation only. Test labels are not used for threshold selection.

## 8. Efficiency measurements

For real windows, latency is measured at batch sizes 1 and 32 after 20 warmup runs, with 100 timed runs and explicit CUDA synchronization. Median and interquartile range are reported. Peak allocated inference memory is recorded. The synthetic sweep uses the registered sample lengths, with model token count, attention backend, device, and Mamba implementation recorded. Out-of-memory points are retained as rows. Log-log slopes are fitted over the largest three successful lengths, and the fit interval is reported. Supplemental inference profiling reports measured latency and peak memory at batch sizes 1 and 32. Its MAC counter includes Conv1d and Linear operations only. Normalization, activation, pooling, residual addition, data movement, and unsupported operators are excluded, so these values are not presented as complete floating point operation counts.

## 9. Results

**Not run.** No model performance numbers are available in this draft. The following sections will be completed from the result ledgers only:

- MIT-BIH context comparison and class-wise analysis: results/runs.csv.
- Patient-clustered bootstrap: generated from stored test predictions under results/preds/.
- Synthetic scaling and latency: results/efficiency.csv.
- Exact-recall results: results/probe.csv.
- Figures: results/figures/, exported as PDF and 300 dpi PNG.
- Tables: results/tables/.

A blank CSV, a demo run, an unverified local test, or a randomly generated waveform is not a benchmark result.

## 10. Limitations

The study uses a limited set of ECG datasets. The synthetic exact-recall task is not clinical evidence. The pure-PyTorch Mamba fallback is substantially slower than the official CUDA kernel and must be identified in every result. The full seed count and experiment tier depend on measured compute resources. The learning rate is selected at one MIT-BIH context length and then reused. Per-record normalization uses full-record statistics. The PTB-XL sampling-rate comparison changes resolution rather than duration. Attention and gate visualizations are exploratory and are not causal explanations. The conventional MIT-BIH DS1/DS2 benchmark has the known record 201/202 subject crossing and is reported separately from the strict-subject primary protocol. The RR timing controls depend on reference annotations and future RR information, so they do not establish real time deployability. Their comparisons are supplemental and exploratory. RR only is trained once per seed and reused across waveform contexts, which makes the repeated comparisons dependent.

## 11. References

Only verified citations should appear in the final submitted bibliography. The current source list and verification status are in docs/literature_notes.md and docs/references.bib. The exact PTB-XL benchmarking aggregation reference is still marked for bibliographic verification and should not be copied into the final bibliography until confirmed.

## 12. Reproducibility appendix

Record the exact Python, PyTorch, CUDA, GPU, driver, Git commit, configuration hash, seed, Mamba implementation, attention backend, and checkpoint for every run. Use the commands in the README and notebook to reproduce preprocessing, training, evaluation, profiling, and figures. Complete the course-specific author, teacher, group, and contribution fields manually.
