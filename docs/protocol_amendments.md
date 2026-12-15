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
