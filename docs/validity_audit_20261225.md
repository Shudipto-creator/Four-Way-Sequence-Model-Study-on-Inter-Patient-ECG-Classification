# Validity audit and next study phase

Date: 2026-12-25. This is a prospective amendment, not a result. Preserve the original hypotheses and existing run ledgers. No full training is authorized by this document.

## What is already in place

The primary split moves record 202 into development with record 201, and uses the remaining 21 conventional test records. The validation records are fixed. The existing study compares four model families, four windows and five seeds. The probe is synthetic and is not evidence of clinical detection.

## Literature and scope

De Chazal et al. (2004), DOI 10.1109/TBME.2004.827359, is the conventional split reference. The PhysioNet MIT BIH documentation identifies 201 and 202 as one subject. The strict split is not identical to the conventional split. Report both separately if the conventional sensitivity analysis is run.

Xia et al. (2023), DOI 10.1016/j.bspc.2023.105271, already study adjacent beats with a Transformer and local encoders. Guo et al. (2018), arXiv:1810.04121, compare convolutional and recurrent models on inter patient ECG. A 2026 preprint by Alforja and Aban, DOI 10.64898/2026.10.04.26364683, examines timing and context features and patient bootstrap intervals, but uses one training seed. These are not evidence that our proposed model wins. Do not claim novelty for using attention, recurrence, context or patient splits alone.

## Immediate validity improvement

Paired comparisons must match record and sample IDs in addition to labels and patient groups. Two different beats can have identical labels and patient groups. The statistical analysis script now checks the beat IDs and array shapes before paired inference. Existing archives without these fields must be regenerated from the original checkpoints or excluded with an explicit explanation.

## Remaining work before publication grade training

1. Add a matched convolutional baseline and a timing only baseline. Specify equal tuning budgets and select all hyperparameters on development data. Do not compare against published numbers as if protocols were identical.
2. Audit context comparisons for identical target beats, padding and lead availability. Add a controlled context ablation that separates extra waveform information from rhythm timing and boundary artifacts.
3. Add independent external validation with compatible beat annotations, a documented label mapping and lead selection. Do not treat PTB XL record level diagnoses as MIT BIH beat labels. Lock external test data before tuning.
4. Distinguish the inferential targets. H1 and H2 use patient-cluster intervals for seed-averaged model predictions and therefore condition on the fixed registered seeds. H5(a) and H5(c) use crossed patient and training-seed intervals. H5(a) additionally shares dyadic patient multiplicities across KEY and filler roles. Report individual seed values, patient support for S and F, and absent-class bootstrap replicates. Five seeds still provide limited information about training randomness.
5. Specify primary contrasts, multiplicity control and practical effect margins before viewing test results. A confidence interval containing zero does not establish equivalence or noninferiority.
6. Audit class Q handling and missing class bootstrap replicates. Report class support by independent subject, and report how often a bootstrap draw lacks a class. Do not silently drop failed or incomplete runs.
7. Check runtime and memory comparisons under identical hardware, precision, batch size and backend. Three point slopes are empirical finite range fits, not proof of asymptotic complexity.
8. Add a causal preprocessing and context experiment only if making real time claims. The current zero phase filtering, full record normalization, bidirectional models and reference beat locations define an offline annotation assisted task.
9. Freeze the revised protocol, test code and dataset provenance before final training. Report negative results and all deviations.

## Limits

This audit is targeted, not a systematic review of every journal. No new training or external validation has been performed. The added alignment check does not implement the remaining experiments. Existing hypotheses are unchanged; any new analyses require a dated amendment.


## Follow up corrections from the 2026-12-25 peer feedback

### H5(a) interpretation

Amendments A9 and A14 correct H5(a). Its 0.05 absolute accuracy non inferiority margin reuses the five percentage point tolerance already registered in H4 for the same synthetic probe accuracy endpoint. H5(a) compares full Hybrid against full Transformer across all configured distances. It now uses crossed dyadic patient and training seed intervals, requires every configured distance and the full registered seed set, and confirms only when every lower confidence bound exceeds negative 0.05. This extends H4's near distance tolerance to every probe distance, and that extension is explicitly recorded as a dated protocol amendment. H5(c) remains a separate strict subject MIT BIH macro F1 comparison with its 0.01 margin. Amendment A11 requires its interval to use the crossed patient and seed bootstrap, strict subject protocol, and complete registered seed set.

### Hybrid ablation parameter accounting

Amendment A10 removes inactive Mamba, local attention, summary attention, projection, and gate modules from variants that do not compute with them. The local only and summary only projections are sized to their one active input. The tests require every remaining trainable parameter to receive a gradient in a forward and backward pass. The ablation report records full and ablation trainable parameter counts and the fraction removed.

Because removing a component also changes model capacity, these ablations are component removal experiments, not parameter matched causal estimates. A capacity matched control would be a separate preregistered experiment. No training results were changed or created by this code amendment.


### CI demo contract

7. The CI synthetic demonstration previously exercised five labels while the MIT BIH research protocol had been amended to four classes. The demo now uses exactly N, S, V, F, builds four output logits, and tests the four by four confusion matrix. This remains a synthetic software smoke test, not evidence of predictive performance.


### Updated baseline design after the 2026 literature check

The baseline requirement is now specific:

- A multi-scale 1D CNN must use the same strict-subject split, four-class N/S/V/F targets, context lengths, five seeds, optimizer family, epoch and early-stopping limits, and validation-only selection as the four primary models. A multi-scale morphology design is needed; a deliberately weak one-layer CNN is not an adequate comparator.
- Add a waveform plus RR feature control and an RR-only diagnostic control. Derive the RR sequence from sample positions of all AAMI beat annotations, including Q beats, without reading annotation symbols or target labels into the feature values. The current task already uses reference beat locations, but the next RR interval is future information. Label this control oracle, offline and annotation assisted. It is not a deployable detector.
- A deployable timing comparison requires a separate, frozen QRS detector and causal feature availability. It must not use reference test annotations to calculate timing.
- Apply identical feature scaling, missingness masks, class weighting and training-only balancing. Fit all imputation and scaling parameters on development records only. Report per-class metrics and subject support.
- Match parameter and compute budgets transparently. Report trainable parameters, MACs or FLOPs, peak memory, latency and training time. A similar parameter count alone does not make the optimization budgets equivalent.
- Keep these baseline results as a supplemental comparison. Do not silently add them to the registered four family H1 and H2 tests or reinterpret the existing H5 hypotheses.
- RR only is context independent. Train one model per seed with the 3 second loader reference, then reuse its exact prediction archive for each waveform context. Do not report four RR only runs or treat the repeated contrasts as independent.
- The unique supplemental matrix is 9 fitted model context conditions per seed and 45 fitted runs over five seeds. The two waveform models use all four windows. RR only uses one context independent condition.
- The nine RR inputs contain six interval and ratio values plus three validity masks. The next RR interval is future information, so RR results are offline and annotation assisted, not causal or deployable.
- CI validates the software path only. Before any supplemental training, regenerate the data approval and RR feature artifacts for the frozen source revision, pass G2 and G3, measure G4, review and approve the separate compute budget, and select learning rates on validation only.

The 2026 medRxiv study by Alforja and Aban is a relevant waveform, RR and context design reference. It uses five record-grouped development folds for selection but only one final seed per model-stage condition, with a conventional 22-record evaluation split. The patient-grouped 2026 Frontiers article includes a CNN baseline and external INCART testing but uses a different five-class protocol; its external decline is descriptive rather than a tested claim of statistical significance. Neither source supplies a directly comparable result for this four-class strict-subject experiment.


## Latest software integrity checks, 25 December 2026

The primary run metadata records SHA256 hashes for each checkpoint, training history, and prediction archive. Resume validation checks all three. Primary statistical loading checks source revision, configuration hash, protocol, prediction hash, expected test count, array dimensions and types, and the four class label range. The supplemental Tier A preflight checks the configured checkpoint and history paths and all three artifact hashes before accepting a primary run.

The Tier A preflight validates all 80 registered primary runs, confirms exact beat identity alignment, checks the saved model family and full variant, requires parameter count stability across waveform contexts, and enforces the registered 20 percent hard parameter spread limit. The 10 percent parameter target is reported separately.

Source revision `1ca8a1850a4a1d8621a60f6f164c9b427f35ca702392fa248b1e6ebd3e44b6c4` passed GitHub Actions with 310 tests in 60.36 seconds. The four family parameter spread was 7.119 percent. Compilation, shell checks, parameter checks, the synthetic four class demo, and report generation smoke tests passed. The smoke report had no real MIT-BIH data or empirical checkpoints, so every empirical hypothesis was correctly marked not evaluated. This is software validation, not evidence of model performance.
