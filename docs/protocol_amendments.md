# Protocol amendments and audit trail

This file records changes required to make the supplied study design methodologically explicit. The registered hypotheses in `docs/hypotheses.md` are not rewritten. No model training has started as of 2026-12-15.

## Amendment A1, 2026-12-15: strict subject separation for MIT-BIH

**Issue.** The conventional De Chazal record split assigns record 201 to DS1 and record 202 to DS2. The MIT-BIH database description identifies these recordings as coming from the same subject. Consequently, the conventional split has no common record IDs, but it does have one subject crossing the train/test boundary.

**Primary protocol.** Keep record 202 on the development side together with record 201, and remove 202 from the test pool. The primary test pool therefore has 21 records. The fixed validation list remains `114, 115, 119, 124, 203`; none of these are part of the known shared-subject pair.

**Sensitivity protocol.** Preserve the conventional 22-record DS1 and 22-record DS2 split unchanged. Mark it `canonical_record` in every result row and describe it as record-disjoint, with the known 201/202 subject crossing.

**Reporting.** Never merge the two protocol results. Bootstrap over independent patient groups, not records when a group spans multiple recordings. The strict protocol is the basis for subject-generalization claims. Report the exact patient-group count and per-class support for each protocol.

**Evidence.** PhysioNet MIT-BIH database documentation: https://physionet.org/content/mitdb/1.0.0/ (48 records, 47 subjects; records 201 and 202 are from one subject). De Chazal et al. (2004) is the source of the widely used 22/22 record partition: https://doi.org/10.1109/TBME.2004.827359. A 2026 systematic review also calls out this special case: https://link.springer.com/article/10.1007/s42600-026-00485-z.

**Status.** Implemented in the split configuration and split utility. Recheck class support after PhysioNet data are downloaded. If a class support or record metadata check fails, stop before training and document the correction.

## Amendment A2, 2026-12-15: data provenance and filtering order

Filter the complete continuous ECG recording before extracting windows. Filtering isolated short windows can introduce edge transients that affect the very morphology being classified. Use a zero-phase fourth-order Butterworth bandpass from 0.5 to 40 Hz, then per-record standardization. This is not a causal/streaming preprocessing pipeline; state the use of whole-record statistics as a limitation.

## Amendment A3, 2026-12-15: results status

No performance value, confidence interval, fitted slope, or figure derived from model predictions may be filled in until its underlying run exists in the result ledger. Empty CSVs are headers only and are not evidence of results.


## Amendment A4, 2026-12-16: independent recall probe source patients

- **Problem:** the first probe builder drew N-class filler beats from the same split-wide pool as the KEY. A KEY patient could therefore also contribute filler beats. The independent-sequence bootstrap also treated the KEY patient as the only cluster, although the filler waveform came from additional patients.
- **Decision:** every synthetic probe sequence now uses a KEY beat from one patient and N-only filler beats from a different patient. Each sequence uses distinct filler annotations, but filler beats may be reused across sequences. Shared donor patient IDs are retained for two-way clustered inference. The fixed QUERY marker remains unchanged. The KEY to QUERY distance remains the registered number of intervening 288-sample beats, represented by 36 tokens per beat at patch size 8.
- **Inference:** confidence intervals use a two-way pigeonhole bootstrap over KEY patient and filler donor patient. Paired model comparisons use the same KEY and filler patient weights for both models and average over matched training seeds.
- **Effect:** the probe remains synthetic and non-clinical. It now has explicit patient source separation and a bootstrap that accounts for both patient sources. A distance run must stop with a clear error if it cannot allocate enough unique filler annotations.
- **Evidence:** tests verify distinct KEY and filler patients, no repeated filler annotations, and two-way bootstrap behavior.


## Amendment A5, 2026-12-25: inference over both patients and training seeds

**Issue.** The existing seed-averaged patient bootstrap conditions on the finite set of trained seeds. It describes patient-sampling uncertainty for the average of those seeds, but it does not include observed training-seed variability in the interval.

**Decision.** Retain the existing patient-only intervals as conditional estimates, and add a paired crossed bootstrap that resamples patient groups and matched training seeds. The same patient resample and the same resampled seed IDs are used for both models. Report both interval types. Report the number of independent patient groups supporting each class and the fraction of crossed bootstrap replicates in which a class is absent. With five seeds, the crossed interval is a sensitivity analysis, not a replacement for additional independent training runs.

**Effect.** No training result is changed. This analysis is computed only after matched test predictions exist. Test predictions must align by exact record and sample IDs.

## Amendment A6, 2026-12-25: correct interpretation of the hybrid probe comparison

**Issue.** The original H5(a) decision rule treated confidence intervals that include zero as evidence that the hybrid is not worse than the Transformer. A non-significant difference does not establish equivalence or non-inferiority.

**Decision.** Before any final training or test analysis, define the H5(a) non-inferiority margin as 0.05 absolute probe accuracy. The hybrid passes only when the lower bound of the paired confidence interval for hybrid minus Transformer is greater than -0.05 at every registered probe distance. An interval entirely below -0.05 indicates inferiority beyond the margin. All other cases are inconclusive. This margin is a methodological choice for the synthetic probe only and is not a clinical threshold.

**Effect.** The hypothesis evaluation script now uses the margin rule. The original hypothesis file is retained unchanged; this amendment is part of the audit trail.


## Amendment A7, 2026-12-25: define the primary MIT-BIH endpoint as four class

**Issue.** The previous implementation constructed five output logits and trained on N, S, V, F and Q, while the primary score averaged only N, S, V and F. In the reviewed strict-subject index, Q had only four training annotations, four validation annotations and seven test annotations. These four Q training observations received a clipped inverse-frequency class weight and could affect optimization despite Q being outside the primary metric. Q test annotations could also be predicted as one of the four primary classes and count as false positives. The old endpoint therefore did not consistently implement either a four-class or a five-class task.

**Decision.** The primary MIT-BIH task is explicitly N/S/V/F. Q annotations remain in the source index and preprocessing support tables for provenance, but Q is excluded from model training, validation-based model selection, primary test scoring, and primary inference. The MIT-BIH model head has four output logits. The source index still records all five AAMI annotation groups. This is a four-class task, not a five-class AAMI result.

**Rationale.** The available Q support after paced-record exclusions is too small to estimate a reliable five-class classifier or class-specific performance. Four-class scores must not be presented as five-class performance.

**Implementation.** The config declares primary_classes as N, S, V, F and Q as excluded from the primary task. The MIT-BIH dataset loader filters to the configured primary classes and reports excluded-class support. The model factory uses the configured four logits for MIT-BIH. Learning-rate selection, parameter matching, G3, G4, inference profiling, checkpoint reproduction and interpretability loading use the same class policy. PTB-XL and synthetic demo tasks retain their independently specified output dimensions.

**Effect on previous artifacts.** Previous five-logit MIT-BIH checkpoints, parameter counts, G2/G3/G4 approvals, learning-rate files, run manifests and result ledgers do not apply to this revised protocol. Do not resume or combine them with the four-class run. Reprocess and review G1, then regenerate all later gates and tuning artifacts on the new source and configuration revision.


## Amendment A8, 2026-12-25: include 2026 multi-beat and patient-wise split comparators

**Issue.** The literature audit identified Diao et al. (2026), a multi-beat multi-scale SE-attention model with reported MIT-BIH and INCART results, and Movassaghpour et al. (2026), HAT-ECG, which reports a separate patient-wise MIT-BIH evaluation. These works predate final training of this project and materially narrow the novelty claim.

**Decision.** These studies are added to the related-work bibliography and research landscape. Diao et al. is treated as a direct multi-beat comparator, but its three-class N/S/V task and T-to-T sequence segmentation are not numerically comparable to this project's four-class N/S/V/F R-peak-centred windows. HAT-ECG's Table 12 is flagged because it places record 201 in training and record 202 in testing; PhysioNet identifies these two recordings as the same subject. The table therefore appears inconsistent with strict subject independence unless an alternative patient mapping is documented.

**Effect.** No result from either article is treated as a directly comparable baseline. The CNN baseline in this project must use multi-scale morphology features, not an intentionally weak plain convolution stack. The related-work section must distinguish claimed patient-wise protocols from verified record-to-subject mappings.


## Amendment A9, 2026-12-25: retire the ungrounded H5(a) margin and correct H5(b) inference

**Issue.** Amendment A6 introduced a 0.05 absolute accuracy non-inferiority margin for H5(a), but no scientific or task-specific basis was provided for that margin. The probe is a synthetic diagnostic experiment, not a clinical endpoint. Choosing a margin after the original hypothesis registration would create an unjustified decision threshold.

**Decision.** A6 is retired. H5(a) is now descriptive only. The paired hybrid-versus-Transformer differences and confidence intervals are reported at each registered distance, but no equivalence or non-inferiority verdict is claimed. A confidence interval that includes zero is inconclusive, not evidence of parity.

**Additional correction.** H5(b) previously marked the local-only hybrid as confirmed not to beat Mamba whenever no confidence interval showed a positive difference. That is invalid: failure to demonstrate superiority is not evidence of no superiority. H5(b) is confirmed only when every registered long-distance interval is entirely below zero, rejected if any interval is entirely above zero, and otherwise inconclusive.

**H5(c).** The original 0.01 macro-F1 tolerance is retained as a pre-registered analytical margin. It is not a clinical threshold. The implementation now requires all hybrid-minus-Mamba lower confidence bounds to be strictly greater than -0.01 to support non-inferiority; any interval entirely below -0.01 rejects it; all other outcomes are inconclusive.

**Effect.** These rules affect interpretation only. They do not alter model training, data, checkpoints, predictions, or registered model comparisons. The original docs/hypotheses.md file is preserved unchanged.


## Amendment A10, 2026-12-25: remove inactive modules from hybrid ablations

**Issue.** The original variant constructor instantiated Mamba, local attention, summary attention, the attention projection, and the gate projection for every ablation. Several variants bypassed one or more of those modules in the forward pass. Their dormant trainable parameters were included by the model parameter counter despite not affecting predictions or receiving gradients. Single-branch ablations also retained input columns in the combined attention projection that were multiplied by zero.

**Decision.** Construct only the modules used by each variant. The local-only and summary-only variants use a projection sized for their single active attention branch. The no-gate variant has no gate projection. The Mamba-only variant has no attention modules or attention projection. The attention-only variant has no Mamba module or gate projection. Parameter counts in the run ledger now represent the trainable parameters actually registered in the selected model.

**Reporting.** Ablation analysis reports the full hybrid parameter count, the ablation parameter count, the ratio, and the fraction removed. Because component removal also changes model capacity, these contrasts estimate the combined effect of the component removal and the capacity reduction. They are not parameter-matched causal estimates of an individual component's effect. Do not describe them as parameter matched. Any capacity-matched control must be registered as a separate experiment with a documented width or allocation rule.

**Initialization control.** The local-only and summary-only projections are narrower because inactive input columns are removed. Their initialization range is set to the same bound as one active half of the original combined projection. Without this, the reduced fan-in would change the initial active-path scale in addition to removing the other attention branch.

**Effect.** This changes the instantiated parameter counts for the ablations and removes an accidental Mamba kernel dependency from the attention-only model. It does not change the four primary model families. Existing artifacts produced by the old ablation implementation must not be combined with the revised ablation results. The code revision changes, so source-revision-bound approvals and tuning evidence must be regenerated before training. No training is launched by this amendment.


## Amendment A11, 2026-12-25: crossed seed and patient inference for H5(c), primary protocol isolation

**Issue.** The H5(c) evaluator used a patient-cluster bootstrap that averaged over the fixed matched seeds. That interval conditions on the observed training seeds and does not express variability across the registered seed set. In addition, primary hypothesis summaries must not pool the strict-subject and conventional record protocols.

**Decision.** H5(c) now uses the paired crossed patient and training-seed bootstrap output. The contrast is oriented as hybrid minus Mamba, at 12 seconds, on the strict-subject protocol only. A confirmatory non-inferiority verdict requires the complete pre-registered seed set from the active configuration. Reduced seed tiers are reported as inconclusive for H5(c), even when a partial-seed interval clears the margin. The 0.01 absolute macro-F1 margin remains the original registered analytical margin, not a clinical threshold. The H1 and H2 primary hypothesis summaries also select strict-subject rows only. Conventional record protocol results remain available for separately labelled sensitivity reporting and are never pooled into primary subject-generalization claims.

**Decision rule.** H5(c) is confirmed only when the lower bound of every selected crossed patient and seed interval at the registered 95 percent confidence level, with at least 2,000 resamples, is strictly greater than negative 0.01. The evaluator verifies the confidence level and resample count against the active configuration. It is rejected if any selected interval has its upper bound strictly below negative 0.01. All other cases, including incomplete seed coverage, are inconclusive or not evaluated. A confidence interval containing zero is not treated as equivalence or non-inferiority.

**Effect.** This changes the statistical decision procedure, not model training or test predictions. Previously generated H5(c) verdict files must be regenerated from the crossed bootstrap artifact. It does not make the project publication ready or authorize final training.


## Amendment A12, 2026-12-25: make selected ablation capacity explicit in run metadata

**Issue.** The experiment metadata stored the four-family parameter matching report, which is a reference comparison. For an ablation run, that report is not the parameter count of the selected ablation architecture. Although the run ledger already records the instantiated model parameter count, the metadata could be misread as describing the ablation itself.

**Decision.** Every run now stores a separate selected model capacity record with the exact model name, architectural variant, experiment tag, trainable parameter count, registered parameter count, trainable and registered parameter tensor counts, and active hybrid component inventory. The run ledger parameter field is populated from the same selected capacity record. The four-family parameter matching report remains a separate reference comparison and is not presented as the ablation capacity. Architectural variant and experiment tag are stored separately so a full model sensitivity run such as a changed local radius is not mislabeled as a different architectural ablation.

**Effect.** This adds explicit provenance and reporting fields. It does not change model architecture, initialization, training, or predictions. Existing run metadata created before this amendment must not be described as having the new selected model capacity inventory.


## Amendment A13, 2026-12-25: validate actual ablation capacity provenance before reporting

**Issue.** The ablation analysis read parameter totals from the run ledger, but did not cross-check those values against the selected-model capacity record in each run's metadata. A malformed or stale metadata record could therefore remain unnoticed in a comparison table.

**Decision.** Before calculating each full versus component ablation contrast, the analysis now requires selected-model capacity metadata and verifies the model name, architectural variant, absence of a sensitivity tag, trainable parameter count, registered parameter count, and exact active hybrid component inventory. The ledger parameter count must equal the selected model's recorded trainable count. Sensitivity sweeps such as local radius and summary token count remain separate from the registered component ablations.

**Effect.** This is a reporting and provenance guard. It does not change model training or predictions. Earlier run metadata without the selected-model capacity record cannot be used in the revised ablation analysis.


## Amendment A14, 2026-12-25: define H5(a) non-inferiority using the pre-registered H4 probe tolerance

**Issue.** H5(a)'s original rule treated a confidence interval containing zero as evidence that full Hybrid was not worse than full Transformer. That rule cannot establish equivalence or non-inferiority. Amendment A9 correctly retired the unsupported decision rule and returned the comparison to descriptive reporting. However, the registered H4 hypothesis already defines a five percentage point tolerance on the same synthetic probe accuracy endpoint for the short distance Transformer versus Mamba comparison.

**Decision.** H5(a) is now a one-sided non-inferiority comparison of full Hybrid minus full Transformer at every registered probe distance. It reuses the 0.05 absolute accuracy tolerance already registered in H4 for the same probe accuracy endpoint. Applying that tolerance to every distance is a dated extension beyond H4's original near-distance scope. It is a benchmark tolerance for the synthetic probe, not a clinical threshold and not evidence of equivalence.

**Decision rule.** The analysis uses the paired crossed dyadic-patient and training-seed percentile bootstrap. It must include every configured distance (2, 8, 32, 128, 512, and 1024 beats in the complete tier), all five registered training seeds exactly once, a 95 percent confidence level, and at least 2,000 resamples. The primary result uses strict_subject only and compares full Hybrid with full Transformer. H5(a) is confirmed only when every lower confidence bound is strictly greater than negative 0.05. It is rejected if any upper confidence bound is strictly below negative 0.05. All other cases are inconclusive. An interval containing zero may support non-inferiority only if its lower bound also clears the negative margin. The all-distances requirement is an intersection-union decision: every registered distance must pass, so no favorable distance can compensate for a failure at another distance. This controls the type I error for this single composite H5(a) claim at the component test level, but it does not replace the separate multiplicity plan for the study's other endpoints and comparisons. Reduced seed or distance tiers cannot confirm H5(a).

**Rationale and interpretation.** H4 already specified a five percentage point practical tolerance for the same synthetic accuracy measure. Reusing it avoids inventing a new numerical threshold after seeing results. The scope extension to all distances is explicitly dated before any final probe training. The claim is limited to this synthetic benchmark endpoint and must not be described as clinical equivalence or clinical non-inferiority.

**Effect.** The H5(a) evaluator now uses crossed dyadic-patient and training-seed intervals and validates exact distance and seed coverage. Previously generated H5(a) verdicts must be regenerated from the crossed bootstrap table. No training or result generation is performed by this amendment.


## Amendment A15, 2026-12-25: require morphology and annotation-assisted RR baseline controls

**Evidence.** The literature audit identified Alforja and Aban (2026), a medRxiv preprint that compares waveform-only models with stages adding six RR features and later context features. The authors report that the first RR feature stage improves aggregate macro F1. They use five record-grouped development folds for model selection, but one final training seed per model-stage condition; their DS2 record bootstrap does not quantify final-model seed variability. Search budgets differ, and the conventional 22-record evaluation is not the strict-subject protocol used here. The audit also identified Sanil Kumar et al. (2026), a patient-grouped CNN and CNN-LSTM/Conv-Transformer study with external INCART testing. Its available abstract reports weak S and F precision and a marked reduction in external macro F1, but does not establish that this cross-dataset drop is statistically significant. Neither paper's headline results are numerically comparable to the present protocol, but both establish that morphology and timing controls are necessary.

**Decision.** Before final training, add a multi-scale 1D CNN waveform baseline, a waveform plus RR feature condition, and an RR-only diagnostic control. All supplemental conditions use the strict-subject record assignments, four primary classes N/S/V/F, the same target beat identities, context lengths, five registered seeds, development-only tuning, and documented compute budgets. These are supplemental comparisons and do not retroactively change the original four-family hypotheses H1, H2 or H5.

**RR feature provenance.** The annotation-assisted control may derive intervals from the sample positions of all AAMI beat annotations, including Q beats, but it must not use their symbols or class labels as input features. The feature set must include preceding RR, following RR, historical RR median and normalized interval ratios, with explicit masks for missing boundaries or insufficient history. The following RR uses a future beat and must be labelled non-causal, offline and annotation assisted. This is a diagnostic upper-bound control for the existing annotation-centred task, not a deployable model. A deployable comparison would require an independently frozen QRS detector and causal feature availability, with no reference annotation positions used to generate test features.

**Fairness and reporting.** Use identical patient splits, class weighting policy, training-only sampling, validation selection budget and five-seed reporting. Fit feature scaling and imputation on development data only. Report per-class precision, recall and F1, patient support, seed variability, parameter count, MACs or FLOPs, memory, latency and training time. Parameter count alone is not sufficient to claim equal compute or equal optimization budget. Do not tune thresholds, missing-value handling or QRS detection on test subjects.

**Effect.** This amendment adds supplemental baselines and clarifies their inference target. It does not change the original four primary architectures or their registered confirmatory hypotheses. No training, test evaluation, or empirical result is created by this amendment.


## Amendment A16, 2026-12-25: treat RR-only as context independent

**Issue.** The RR-only control receives annotation-derived timing features and no waveform samples. Its inputs therefore do not depend on the 0.8, 3, 6, or 12 second waveform window. Training four nominal window variants would repeat the same feature data and architecture, create redundant runs, and risk implying that the RR-only model was independently evaluated at four waveform contexts.

**Decision.** Train the RR-only model once per registered seed using the 3 second reference setting for data-loader compatibility. Label the run as `context_independent`, record the 3 second value only as its loader reference, and reuse that seed's exact predictions in paired descriptive comparisons against the waveform models at each of the four waveform contexts. Do not count the reused prediction archive as four separate RR-only runs. The multi-scale CNN and waveform plus RR models continue to train at all four registered waveform contexts.

**Compute and reporting.** G4 timing, final run counts, checkpoint counts, inference profiling, and summary tables must contain one RR-only context independent condition per seed. Comparisons at each waveform context must disclose that the same RR-only seed predictions are reused. These repeated pairwise contrasts are dependent and remain exploratory. They do not create four independent estimates of an RR-only context effect.

**Effect.** The supplemental run matrix contains 2 x 4 x 5 waveform model runs plus 1 x 5 RR-only runs, for 45 fitted runs rather than 60. The original four primary model matrix, H1, H2, H5(a), and H5(c) are unchanged. All supplemental G2, G3, G4, learning rate, run, profile, and analysis artifacts must be regenerated on the amended source revision. No training is launched by this amendment.


## Amendment A17, 2026-12-25: independent supplemental gate sequence and provenance

**Issue.** The new CNN, waveform plus RR, and RR only controls are additional diagnostic experiments. They must not enter the primary four model parameter match or be launched without their own capacity, overfit, runtime, and learning rate checks.

**Decision.** The supplemental matrix uses a separate configuration and gate sequence. G2 inventories the actual capacity and input mode of each model. G3 checks a deterministic class balanced single batch for memorization. G4 measures a training and validation epoch for each unique fitted model and context and requires a separate human budget approval that references the exact G4 measurement file. G5 selects one learning rate per supplemental model using the fixed validation set only. Final runs require the exact current G1, G2, G3, G4 approval, and G5 file hashes.

**Effect.** The final training runner uses a separate supplemental ledger and results directory. A stale source revision, data split, RR artifact, timing report, or learning rate selection invalidates the associated approval and run. No supplemental training is launched by this amendment.


## Amendment A18, 2026-12-25: freeze the context independent RR only run matrix

**Issue.** The RR only classifier does not receive waveform samples. Treating it as a separate fitted model at every waveform context would duplicate identical inputs, overstate the number of independent fitted conditions, and create artificial context results.

**Decision.** RR only is trained once per seed using the registered three second reference loader. Its five seed specific test prediction archives are reused for paired descriptive comparisons at each waveform context. The two waveform models remain fitted at all four contexts and five seeds. The complete supplemental matrix therefore contains nine unique model and context conditions, 45 final runs, and no additional RR only context fits.

**Interpretation.** RR only is an annotation assisted oracle control that includes future RR information. It is offline and non causal, and must not be represented as a deployable real time classifier. All supplemental pairwise comparisons are exploratory and report the parameter count of both models.

**Effect.** The run identifiers, ledger, checkpoint paths, profiling table, and analysis script use the context independent label for RR only. No empirical training is launched by this amendment.


## Amendment A19, 2026-12-25: require complete Tier A primary evidence before supplemental cross model analysis

**Issue.** The supplemental analysis compares the three supplemental controls against each of the four primary sequence models across four waveform contexts and five training seeds. Reduced Tier B and Tier C primary runs contain only three seeds and fewer waveform contexts. An unconditional supplemental matrix call could start the 45 supplemental fits and fail only later when the analysis discovers that primary prediction archives are missing.

**Decision.** Before any supplemental fit, the matrix runner validates the complete primary Tier A evidence set: four primary model families, all four registered waveform contexts, all five registered training seeds, exactly 80 run records, current source and configuration provenance, complete prediction counts, and identical held out beat labels and record, sample and subject identities across all primary prediction archives. The validation is read only and exits before supplemental training. The top level orchestration invokes the combined supplemental matrix only for Tier A. Tier B and Tier C explicitly skip this combined supplemental comparison analysis.

**Effect.** This prevents reduced primary tiers from generating a partially supported supplemental comparison table or wasting compute on 45 supplemental fits that cannot be compared with the full primary matrix. Supplemental comparisons remain exploratory and separate from the primary confirmatory hypotheses. No empirical training or test evaluation is performed by this amendment.


## Amendment A20, 2026-12-25: hash and validate primary run artifacts before reuse

**Issue.** A saved prediction archive can be structurally valid yet incomplete, altered, associated with a different configuration, or detached from the checkpoint and training history that produced it. File presence alone is insufficient provenance for a paired comparison or resumed run.

**Decision.** Every completed primary run records SHA256 hashes for its checkpoint, training history, and prediction archive. The resume validator checks all three hashes before accepting a run as complete. Statistical analysis checks run ID, source revision, configuration hash, and protocol against the ledger, verifies the prediction archive hash, checks the expected test example count, requires aligned one dimensional arrays, enforces integer beat labels and beat identities, requires string patient identities, and rejects class IDs outside N, S, V, F. The supplemental primary preflight also verifies the configured checkpoint and history paths and all three artifact hashes before reading a primary prediction archive.

**Effect.** Existing run artifacts that lack these hashes cannot be accepted as complete and must be regenerated or explicitly excluded. This amendment adds provenance and integrity checks only. It does not create training results or authorize training.


## Amendment A21, 2026-12-25: validate primary model identity and parameter stability before supplemental comparison

**Issue.** The Tier A primary preflight verifies the 80 registered run IDs and exact held out beat identities. It must also ensure that each record belongs to the intended full model family and that model capacity does not change with waveform context.

**Decision.** For every primary run, the preflight checks that the saved model identity matches the requested BiLSTM, Transformer, Mamba, or full Hybrid family, that the architectural variant is full, and that no sensitivity experiment tag is present. For each family, trainable parameter count must remain constant across the four waveform windows. At every window, the preflight calculates relative spread using the same maximum minus minimum divided by mean formula as the model factory. It rejects spread above the registered 20 percent hard limit and reports the 10 percent soft target separately.

**Effect.** Supplemental comparisons cannot start from a primary matrix with mislabeled models, altered architecture variants, context dependent parameter counts, or model size spread above the hard limit. The preflight is read only. It does not inspect raw test signals, fit a model, or change the primary hypotheses.
