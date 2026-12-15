# Report outline (follows the course template order)

Word budgets are guides. Total about 20 to 30 pages with figures. Write every interpretation in your own words.

## Front matter (course template)
- Cover page: school, semester, course, teacher, title, name and ID, phone, email, date
- Individual grade form (leave blank for the teacher)
- Requirements page (as in the template)
- Title, authors, abstract (150 to 250 words, real numbers only), keywords (5 to 7)
- Table of contents

## 1. Research background and significance (500 to 700 words)
- Why arrhythmia detection matters, why inter-patient evaluation is the honest setting
- Why long sequences are hard (Lecture 8 vanishing gradient derivation) and why attention cost grows (Lecture 9)
- Why Mamba is the next step after LSTM and attention, and what is still unknown
- Statement of the four research questions

## 2. Literature review (800 to 1200 words)
- ECG classification with deep learning, AAMI standard, inter-patient split (De Chazal)
- LSTM, attention, Transformer
- State space models: S4, Mamba, Mamba-2
- Hybrids of SSM and attention (for example Jamba), efficient attention (local, summary)
- What is missing: controlled four-way comparison with matched parameters, patient-clustered statistics, recall probe

## 3. Task analysis (600 to 900 words)
- MIT-BIH and PTB-XL: sizes, labels, splits, class imbalance (T1, F2)
- Windows, readout, metrics, why macro F1 over N, S, V, F
- Threats to validity: leakage, imbalance, normalization, single-institution data

## 4. Methods (1200 to 1800 words)
- Shared stem and readout (F1, F4)
- LSTM, Transformer, Mamba with equations (selective SSM: h' = A h + B x, y = C h, with input-dependent B, C, delta)
- Hybrid design with equations, local plus summary attention, gate (F4, F12)
- Training protocol (T2), parameter matching (T3)
- Evaluation: macro F1, clustered bootstrap, efficiency protocol, scaling sweep, recall probe
- Hypotheses H1 to H5 as pre-registered

## 5. Results analysis (1500 to 2500 words)
- 5.1 Context gain (F6, F7, T4, T5, T6) and H1, H2
- 5.2 Efficiency and scaling (F9, F10, T7) and H3
- 5.3 Recall probe (F11, T9) and H4
- 5.4 Hybrid evaluation and ablations (F16, T10) and H5
- 5.5 PTB-XL generalization (F17, T8)
- 5.6 Interpretability and errors (F12 to F15), marked exploratory
- 5.7 Hypothesis verdict table (T11)

## 6. Summary (400 to 600 words)
- Main findings, each tied to a verdict
- Limitations (two datasets, synthetic probe not clinical, Mamba kernel needs CUDA, seeds, LR chosen at one length, per-record normalization, resolution vs duration in PTB-XL, exploratory interpretability)
- Future work

## 7. References (verified only)

## 8. Appendix
- A: full hyperparameters, B: parameter counts, C: hardware and software (T12), D: extra figures, E: per-run table, F: unit test list, G: contribution statement and AI-use note (if required)

## Final checks
- Every number traces to a CSV row
- Every figure readable in grayscale at print size
- No placeholder text left
