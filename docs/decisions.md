# Decision log

Newest entries are appended. Decisions that change the registered protocol are also recorded in `protocol_amendments.md`.

## 2026-12-15, repository audit
- Decision: treat the existing master prompt as the governing research specification and implement the missing codebase without weakening its four-model comparison.
- Options considered: replace the project with a small baseline; implement only documentation; build the full reproducible pipeline.
- Reason: the repository had no executable source code, so a coherent pipeline is required before any result can be trusted.
- Effect on results or claims: no model results are claimed until they are generated from logged runs.
- Who decided: agent, acting on the user's instruction.

## 2026-12-15, MIT-BIH subject-disjoint protocol
- Decision: use `strict_subject` as the primary protocol, with both records 201 and 202 assigned to the development side and 202 removed from the test pool. Keep the conventional 22/22 record partition as a separately labelled sensitivity benchmark.
- Options considered: use the conventional record split unchanged; remove both recordings; move 202 to DS1; report both protocols.
- Reason: PhysioNet states that records 201 and 202 originate from the same subject. The conventional split places those records in DS1 and DS2 respectively, so it is not strictly subject-disjoint.
- Effect on results or claims: the primary test set contains 21 records. Do not describe the conventional 22-record test split as strictly subject-independent. Report class support and per-record uncertainty.
- Who decided: agent, with the correction made explicit for human review.

## 2026-12-15, validation records
- Decision: use records 114, 115, 119, 124, and 203 as the initial fixed validation set; verify every class support during preprocessing and fail loudly if an abnormal class is absent.
- Options considered: random beat split; deterministic record split; fixed record list from the documented DS1 development folds.
- Reason: patient-level separation must be enforced before sampling beats. These records form a deterministic development-only fold.
- Effect on results or claims: the selected validation list is committed and must not be changed after training starts. If its support check fails, amend the protocol before any training, never silently redraw it.
- Who decided: agent.

## 2026-12-15, execution boundary
- Decision: do not claim dataset training, CUDA profiling, checkpoint creation, or result generation until those operations have actually run on an available environment.
- Reason: this session has GitHub repository access but no access to the user's local GPU or PhysioNet credentials/session.
- Effect on results or claims: scripts and tests can be prepared here; full empirical completion remains pending execution on a suitable machine.
- Who decided: agent.

## 2026-12-15, matched parameter configuration
- Decision: use BiLSTM hidden size 144 per direction, four Transformer encoder layers, four Mamba blocks with expansion 1.75, and three hybrid blocks with Mamba expansion 1.5 and attention width 64.
- Options considered: use default sizes without counting; reduce depth of the course specified Transformer; adjust recurrent hidden size and state-space expansion/depth while keeping the shared 128 dimensional token space.
- Reason: analytical parameter estimates put all four full models near 0.8 to 0.86 million trainable parameters, meeting the intended 10 percent spread while preserving four Transformer layers and the full hybrid branches.
- Effect on results or claims: exact counts must be computed by count_parameters and checked by the parameter-match test on the installed PyTorch version before training. If the test fails, do not train.
- Who decided: agent; the configuration remains subject to automated test confirmation.


## 2026-12-16, recall probe source separation
- Decision: every probe sequence uses a KEY beat from one subject and N-only filler beats from a different subject. Filler annotations are unique within each sequence and may be reused across sequences. Donor patient IDs are retained for clustered inference.
- Reason: the earlier split-wide N filler pool could draw from the KEY subject, and bootstrapping only the KEY patient did not account for repeated donor patients.
- Statistical effect: probe intervals use a two-way pigeonhole bootstrap over KEY and filler donor subject groups. Paired comparisons reuse the same two-way weights for both models.
- Limitation: a probe run stops when the split lacks enough unique filler annotations. The probe remains a synthetic diagnostic and is not clinical evidence.
- Status: implemented and covered by unit tests; full distance runs remain unexecuted.


## 2026-12-16, recall filler allocation feasibility
- Decision: sample distinct N annotations within each individual filler sequence, but allow the same annotation to be reused across different sequences from the same donor subject.
- Reason: preventing reuse across all examples can exhaust the fixed test pool for long distances, even when each individual sequence is valid. Reuse across sequences does not create independent patients and is handled by the two-way subject bootstrap.
- Effect: the requested 512 and 1024 beat distances remain feasible when at least one non-KEY donor has enough N beats for an individual sequence. If no eligible donor exists, the probe stops with an explicit error.


## 2026-12-16, dyadic probe bootstrap unit
- Decision: resample unique physical patients once and apply the same patient multiplicity to both KEY and filler appearances. Each sequence receives the product of its two patient multiplicities.
- Reason: the same person can appear in different roles across sequences. Independent role resampling would break the dependence induced by that shared physical patient.
- Effect: paired and seed averaged probe intervals use shared node weights. The bootstrap is symmetric to swapping KEY and filler roles.


## 2026-12-25, supplemental model controls and independent approval
- Decision: add a multi scale waveform CNN, a waveform plus annotation assisted RR model, and an RR only diagnostic control as a separate experiment track.
- Decision: keep the supplemental models outside the four primary family parameter match and primary hypothesis registry.
- Decision: use a separate G2 capacity inventory, G3 balanced single batch overfit check, G4 measured GPU runtime and memory report with explicit human approval, and G5 validation only learning rate selection.
- Decision: require every final run to record hashes for G1, G2, G3, G4 approval, G5 learning rate selection, base and supplemental configs, RR feature metadata, source revision, checkpoint, history, and prediction artifacts.
- Decision: train RR only once per seed using the three second loader reference and reuse the same prediction archive at every waveform context. The unique fitted condition count is nine and the final run count is 45.
- Interpretation: RR features include future annotation timing and are offline, annotation assisted, non causal oracle controls. Supplemental paired comparisons are exploratory and report parameter counts.
- Status: implementation and tests are in progress. No supplemental training has been launched.
- Who decided: agent, as a dated amendment before the final supplemental training runs.
