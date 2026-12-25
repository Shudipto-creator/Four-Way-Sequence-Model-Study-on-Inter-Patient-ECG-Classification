# Research landscape and design audit

**Audit date:** 25 December 2026  
**Repository:** Four-Way Sequence Model Study on Inter-Patient ECG Classification  
**Status:** prospective review. No final training results are assumed.

## Executive assessment

The strongest defensible paper is not a claim that Mamba is new for ECG or that longer windows improve arrhythmia classification. Those broad ideas already exist. The project can instead become a carefully controlled study of how sequence-model family and waveform context interact in annotation-centred, single-lead beat classification under strict patient separation, including the stability of minority-class performance and transfer to an independent database.

The research question should be stated as:

> Under a fixed annotation-centred single-lead ECG beat-classification protocol with no patient overlap, how do recurrent, self-attention, selective state-space and hybrid sequence encoders differ as waveform context increases, when parameter count, training budget, optimization search, preprocessing and evaluation are controlled, and do those differences persist under independent database shift?

This is a question, not a novelty claim. The data and experiments must determine the answer.

## Literature search scope

The audit searched publisher and bibliographic records for inter-patient MIT-BIH beat classification, temporal context, CNN and recurrent baselines, Mamba/state-space ECG models, corrected subject splits, external validation, and clinical AI reporting guidance. Sources were prioritized as primary journal or publisher records, PubMed and PhysioNet documentation. A subset of articles was inspected in full; several paywalled or abstract-only records were screened at abstract level. This is a focused literature audit, not a claim to have read every journal article in the field.

The expanded bibliography and critical notes are in `docs/literature_notes.md`. Key direct comparisons include Xia et al. (2023), Zhou et al. (2024), Scarpiniti (2024), Qin et al. (2026), Park et al. (2026), Sanil Kumar et al. (2026), and Heo et al. (2026).

## What the literature rules out

1. **Temporal context plus Transformer is not novel by itself.** Xia et al. use sequences of consecutive beats, local CNN or denoising encoders and Transformer attention over neighboring beats.
2. **CNN plus rhythm features is established.** Zhou et al. integrate multiscale convolution and RR interval features. A simple CNN baseline and a timing or RR control are not optional.
3. **CNN plus BiLSTM is established.** Qin et al. (2026) report patient-wise internal and INCART external evaluation. The current comparison cannot claim the first recurrent or hybrid temporal ECG classifier.
4. **Mamba ECG classification is no longer unexplored.** Heo et al. (2026) combine Mamba with self-supervised patient conditioning and rhythm features. The present study must be explicit that it tests a non-personalized encoder comparison, not patient adaptation.
5. **Correcting the 201/202 patient crossing is now in recent literature.** Park et al. (2026) directly study the effect of this subject overlap, external INCART shift and five-seed evaluation. This work must be a central comparator.
6. **Rare-class and cross-dataset failure are central, not secondary.** The 2026 patient-grouped Frontiers study reports weak S and F precision and low external INCART macro F1. Report class precision, recall, calibration and patient support, not only overall accuracy.
7. **Beat-wise and patient-wise results cannot be mixed.** The HAT-ECG report explicitly distinguishes these settings. Never put beat-wise performance next to patient-wise performance as if they were comparable.

## Benchmark positioning

Position this work as an open-source evaluation benchmark, not as a novel Mamba-attention architecture. LSTM, Transformer, selective state-space encoders, local attention, pooled global attention, and gated fusion are established model components. The defensible value is the reproducible comparison protocol and the quality of the controls: strict patient separation, exact beat alignment, shared data and training rules, context-length experiments, compute measurements, and explicit uncertainty reporting.

The hybrid remains an experimental candidate. Any claim that its combination is better, more efficient, or more suitable for ECG requires completed comparisons against strong convolutional and rhythm controls, component ablations with honest parameter accounting, and external validation. The current study does not establish such a claim.

## Current repository strengths

- A strict subject split explicitly moves record 202 into development with record 201.
- Train, validation and test are disjoint at subject-group level.
- Raw source files are hashed and processed records have a manifest.
- The same waveform patch stem and readout are shared across sequence architectures.
- Five seeds are registered.
- The project has unit tests, gates, result ledgers, saved predictions and checkpoint re-evaluation support.
- The synthetic probe separates KEY and filler donors and has a dyadic patient bootstrap.
- The report already avoids claiming that zero-phase preprocessing and bidirectional models are real-time.

## Critical threats to validity still requiring resolution

### 1. Missing conventional morphology baseline

The main comparison omits a strong 1D CNN or dilated ResNet baseline even though CNN methods are prominent in the literature and a recent 2026 study uses a dilated multiscale ResNet plus BiLSTM. The current four-model parameter-match check must be extended to include a matched CNN family. Include parameter count, multiply-accumulate operations or FLOPs, latency, memory and tuning budget. Parameter count alone does not equalize compute.

### 2. No explicit rhythm-only control

Longer waveform windows expose morphology, baseline, neighboring QRS complexes and rhythm. The current duration experiment cannot attribute a gain specifically to temporal sequence modeling. Add an RR-only baseline using documented beat timing features, plus a morphology-only or centre-region control. Any RR control derived from reference annotations must be labelled annotation-assisted and non-deployable; a deployable version must use a fixed, independently evaluated QRS detector.

### 3. Q-class policy

The previous implementation trained a five-logit head with only four Q training examples, while the primary metric averaged N, S, V and F. Q test beats could still count as false positives against those four classes. This was inconsistent with a four-class task. A dated protocol amendment now defines N/S/V/F as the primary task and excludes Q from all model fitting, validation selection and primary test scoring. Q remains in the source index and support report. This implementation change is prospective and invalidates the old G2/G3/G4 approvals, learning-rate files and checkpoints. The four-class analysis must never be described as five-class performance.

### 4. Hyperparameter selection and early stopping share validation data

The current learning-rate selection chooses among three values using the fixed validation cohort, then each final run uses that same cohort for early stopping and checkpoint selection. The test set remains untouched, but model selection is repeatedly exposed to the same small validation set. Prefer development-only grouped inner cross-validation for hyperparameter selection, followed by one locked validation cohort for checkpoint selection, or reduce tuning and explicitly disclose this limitation. All model families must receive equivalent search budgets.

### 5. Patient and seed uncertainty

The seed-averaged patient-cluster bootstrap used for H1 and H2 averages fixed seeds and therefore conditions on the registered seed set. H5(c) uses crossed patient and training-seed inference for the 12 second MIT-BIH macro-F1 comparison. H5(a) uses crossed dyadic-patient and training-seed resampling for the synthetic probe comparisons, sharing patient multiplicities across KEY and filler roles. Report individual seed results, patient support by class, and bootstrap replicates in which a class is absent. Five seeds remain a small sample of training randomness.

### 6. Multiplicity and decision rules

Do not interpret an interval containing zero as proof of equivalence. H5(a) is now a non-inferiority comparison of full Hybrid against full Transformer at every registered probe distance. Its 0.05 absolute accuracy margin reuses the five percentage point tolerance already registered in H4 for the same synthetic probe accuracy endpoint. This extends H4's near distance tolerance to every distance and is a dated protocol amendment, not part of the original H4 distance scope. H5(a) uses crossed dyadic patient and training seed intervals, requires all six configured distances and the full registered seed set, and is confirmed only when every lower 95 percent confidence bound exceeds negative 0.05. H5(c) remains a separate strict subject MIT BIH macro F1 comparison with its 0.01 margin and crossed patient and seed interval. Reduced seed tiers are inconclusive for either non-inferiority claim. The broader family of pairwise model comparisons and context contrasts still needs an explicit multiplicity plan before final results are inspected. Report exploratory contrasts as exploratory.

### 7. Independent validation

INCART is a useful external ECG beat dataset, but lead selection, sample rate, annotation mapping, filtering and label support differ. A valid external protocol needs a mapping table, no target-dataset model tuning, patient-level support, and no fitting thresholds on the external test set. Do not use PTB-XL diagnostic labels as a substitute for beat annotations. Where the class mapping is not defensible, report the mismatch rather than forcing a five-class mapping.

### 8. Inference target and clinical scope

The current model receives windows centred on reference beat annotations. It classifies an already-localized beat; it does not detect QRS events or operate on a continuous stream. Whole-record zero-phase filtering, per-record normalization and bidirectional models also make the experiment offline. Claims must remain limited to offline annotation-assisted beat classification unless the full causal signal-to-decision pipeline is evaluated.

### 9. Efficiency claims

Three-point log-log slopes over finite synthetic lengths are descriptive empirical fits, not proof of asymptotic complexity. Report measured hardware, implementation, precision, batch size, warmup, latency distribution, memory, failures and actual sequence lengths. Keep reference Mamba scan timings separate from official fused-kernel timings.

## Required order of work before final training

1. The four-class N/S/V/F policy is implemented in the source and must be tested end to end. Reprocess and reapprove G1, then rerun G2, G3 and G4 on this exact revision.
2. Add a parameter and compute matched 1D CNN baseline. Add a carefully labelled rhythm-only control.
3. Audit all window comparisons for identical target beat IDs and quantify edge padding and context availability.
4. Replace or supplement the single validation-set learning-rate search with development-only grouped selection.
5. Finalize the multiplicity plan before looking at test metrics. Apply the H5(a) 0.05 absolute probe accuracy margin at every configured distance with crossed patient and seed inference. Treat H5(c) as a separate, pre registered 0.01 macro F1 non inferiority comparison.
6. Implement and test independent INCART evaluation with a frozen mapping and no external-set tuning.
7. Add patient-class support, calibration and failure analysis.
8. Regenerate the Colab notebook from the exact locked source revision and verify its full test suite and run manifest.
9. Re-run all engineering gates on the final revision. Only then approve expensive training.

## Acceptance rule

This repository is not called publication-ready because it has many models, tests or commits. It becomes ready for final training only when the above design decisions are explicit, implementations are covered by tests, the complete CI workflow passes, the notebook and source hashes match, and the test cohort remains untouched by all selection decisions. Publication acceptance cannot be guaranteed by engineering work alone.


## Two additional direct 2026 journal comparators

### Multi-beat SE-attention model

Diao et al. (2026), *Biomedical Signal Processing and Control* 123, 110581, DOI 10.1016/j.bspc.2026.110581, is a direct multi-beat context competitor. It combines multi-scale convolution, squeeze-and-excitation attention and focal loss with label smoothing. The abstract reports 99.64% MIT-BIH accuracy, 95.6% S-class F1, and external INCART results on a three-superclass task. Its conclusion identifies N, S and V as the target classes. These results are not directly comparable to our four-class N/S/V/F protocol, and its T-to-T segmentation differs from our annotation-centred fixed windows. Its existence rules out any claim that our study is the first multi-beat sequence ECG approach. It also raises the bar for our CNN control: use a multi-scale convolutional baseline rather than an intentionally weak plain CNN. Publisher abstract: https://doi.org/10.1016/j.bspc.2026.110581.

### HAT-ECG and the 201/202 split discrepancy

Movassaghpour et al. (2026), *Physiological Reports* 14(12), e70990, DOI 10.14814/phy2.70990, reports a separate MIT-BIH patient-wise experiment with 90.81% accuracy and 92.61% F1, alongside beat-wise MIT-BIH, INCART and PTB experiments. However, Table 12 lists record 201 in the training group and record 202 in the test group. PhysioNet explicitly identifies those records as coming from the same subject. Unless the authors used a different verified patient mapping, the listed partition does not satisfy subject independence. This is a concrete reason that record IDs alone are insufficient evidence of a patient-disjoint split. Discuss the reported result with this qualification rather than treating it as a clean strict-subject benchmark. PubMed record: https://pubmed.ncbi.nlm.nih.gov/42338216/. PhysioNet database page: https://physionet.org/content/mitdb/1.0.0/.

## Revised novelty boundary

Do not claim novelty for Mamba on ECG, multi-beat context, CNN plus recurrent context, attention over ECG beats, hybrid SSM and attention, or multi-scale convolution. Those families and ideas are already represented in the literature. A defensible contribution, if supported by results, is the controlled comparison of recurrent, attention, selective state-space and gated hybrid sequence encoders under one fixed, annotation-centred, four-class task with a strictly subject-disjoint split, explicit context controls, seed and patient uncertainty, and a separately validated external transfer experiment. Even that is a methodological contribution, not a new clinical model, unless a distinct architectural mechanism is formulated and experimentally isolated.


### New 2026 evidence, waveform and timing controls

Two additional 2026 sources strengthen the baseline requirement. Alforja and Aban's medRxiv preprint compares logistic regression, random forest, XGBoost and a 1D CNN across waveform-only, waveform plus six RR features, added rhythm and waveform context, and waveform summary stages. It reports an aggregate macro-F1 gain after adding six RR features, but uses the conventional 22-record evaluation set, five grouped development folds followed by one final training seed per model-stage condition, uneven hyperparameter search budgets, and future annotation-derived RR information. Its record bootstrap does not quantify final-model seed variability. Treat it as a useful design reference, not as a peer-reviewed or strict-subject multi-seed result. Its CNN is a three-block 32/64/128 channel model with 7/5/3 kernels. DOI: 10.64898/2026.10.04.26364683.

Sanil Kumar et al. (2026) report patient-grouped five-fold evaluation of a 1D CNN, CNN-LSTM-attention and Conv-Transformer, plus no-retraining external INCART evaluation. The available publisher abstract reports five-class macro F1 0.483 for the selected CNN-LSTM model, 0.432 for its CNN, and 0.456 for its Conv-Transformer. Paired intervals do not establish model superiority. S and F precision for the selected model are only 5.6% and 2.3%, and external four-class macro F1 is 0.293 versus 0.483 on the internal patient-grouped evaluation. This is a marked descriptive decline, not a claim of statistically significant cross-dataset degradation. The publisher page records acceptance on 26 November 2026 but says the final formatted version will follow. The study uses different preprocessing and five-class targets, so do not compare its headline values directly with this project. DOI: 10.3389/fmedt.2026.1870743.

**Baseline decision.** Before final training, add a multi-scale 1D CNN using the same strict-subject records, N/S/V/F targets, windows, five seeds, training budget and test beat identities as the primary models. Include a waveform plus RR feature version and an RR-only timing control. Reference annotation-derived RR is an oracle, offline and annotation-assisted control: use all AAMI beat timestamps, including Q timestamps, but never use their symbols or labels as input. Include the following RR interval only with an explicit non-causal warning. A deployable timing model would require a separately frozen QRS detector, not reference annotation timestamps. Fit any feature scaling and imputation on development data only. Report parameter count, MACs or FLOPs, memory, latency, per-class precision and recall, and all five seed results. Keep these supplemental baseline comparisons separate from the original four-family confirmatory hypotheses unless a further dated amendment explicitly changes those hypotheses. RR only is context independent and is fitted once per seed, using the 3 second value only as a data loader reference. Its predictions are reused for each waveform context comparison. The two waveform controls use all four windows. This yields 45 fitted runs over five seeds, not 60. These repeated RR only contrasts are dependent and exploratory.


## Software integrity update, 25 December 2026

Before supplemental comparisons, the Tier A preflight now verifies the complete set of 80 primary runs, exact held out beat identities, source and configuration provenance, checkpoint, history and prediction hashes, test example counts, full model identity, and parameter stability across contexts. Relative parameter spread is checked at each window against the registered 20 percent hard limit, with the 10 percent soft target reported separately.

The validated source revision `1ca8a1850a4a1d8621a60f6f164c9b427f35ca702392fa248b1e6ebd3e44b6c4` passed 310 software tests. This validates the implementation and synthetic smoke path only. No empirical MIT-BIH training or external evaluation has been performed.
