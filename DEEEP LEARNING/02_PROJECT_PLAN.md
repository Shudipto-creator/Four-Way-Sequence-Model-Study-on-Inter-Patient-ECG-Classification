# PROJECT PLAN: ECG Sequence Model Study

This plan turns the master prompt into dates, owners, and checks. I don't know your deadline, so there are two schedules: a 14-day compressed plan and a 6-week standard plan. Pick one on day 1, write the date in `docs/decisions.md`, and stick to the gates.

---

## 1. What you do and what the agent does

The agent writes and runs code. You are the researcher. The grade depends on you understanding the work, so these jobs stay with you:

| Your job | Why it can't be handed off |
|---|---|
| Set up the GPU (Kaggle, Colab, or a lab machine) and keep sessions alive | Only you have the accounts and access |
| Read every gate report (G2, G4, G6, G10) and approve or reject | The agent stops and waits for you at these gates |
| Check class counts and the split against the literature yourself | This is where silent mistakes hide |
| Write the interpretation paragraphs of the report in your own words | You will be asked about them |
| Fill in the course cover page, team table, contribution percentages | Real personal information, never invented |
| Rehearse the defense (section 7) | The teacher grades your understanding |
| Follow your course's rules on AI tool use and disclose as required | Academic honesty |

If the group has more than one person, split as in section 6. The class list you showed lists your group with one name. The course template has a teamwork score, so ask the teacher how it is graded for a solo project.

---

## 2. Compute plan

You need one CUDA GPU. Options, in order of preference:

1. **Kaggle notebooks.** Free GPU time per week (check the current quota on the site). Persistent datasets and output files, which helps long jobs.
2. **Google Colab.** Free tier GPUs disconnect. Save checkpoints and the CSV logs to Google Drive after every run.
3. **A university lab machine.** Best if you can get it.
4. **Your own laptop.** Fine for the demo mode and for writing code. Not enough for the full sweep.

Notes that cause real trouble:

- T4-class GPUs do not support bf16 well. The master prompt tells the agent to use fp16 with GradScaler in that case.
- `mamba-ssm` compiles CUDA code and can take a long time to install. Try the prebuilt wheels that match your torch and CUDA versions first. If it fails, the pure PyTorch fallback works but is slower and must be labeled.
- Sessions end. Make `run_all.sh` skip any run already present in `results/runs.csv`, so you can restart without losing work.

**Measure before you commit.** At gate G4 the agent times one epoch per model per length. Rough budget formula:

`hours = number_of_runs x average_epochs x seconds_per_epoch / 3600`

Example of the arithmetic (numbers here are only to show the formula, measure your own): 80 runs x 25 epochs x 40 s = about 22 hours. If your measured total is too high, move to Tier B or Tier C (defined in the master prompt, section 12).

---

## 3. 14-day compressed schedule

Use this if the deadline is close. It assumes Tier B or C. Each day lists the gate it should reach.

| Day | Work | Gate or output |
|---|---|---|
| 1 | Read the master prompt. Set up GPU, repo, accounts. Write hypotheses in your own words, then commit them. Start the agent. | G0 |
| 2 | Data download, labels, split, windows, tests. Check class counts yourself. | G1 |
| 3 | Build LSTM, Transformer, Mamba, hybrid. Run equivalence and causality tests. | G2 (you review) |
| 4 | Overfit-one-batch test. Start one-seed baselines on 0.8 s and 3 s. | G3 |
| 5 | Review baselines for plausibility and leakage. Time epochs. Pick tier. Learning rate search. | G4 (you review), G5 |
| 6 to 8 | Main sweep on MIT-BIH, seeds in parallel if the GPU allows. Meanwhile write report sections 1 to 4 (background, literature, task analysis). | G6 (you review) |
| 9 | PTB-XL runs. Recall probe. | G7, G8 part |
| 10 | Efficiency sweep. Hybrid ablations (core only). | G8, G9 |
| 11 | Statistics, figures, tables, interpretability plots. | G10 (you review) |
| 12 | Write methods and results. Make demo mode and checkpoint evaluation work. | G11 part |
| 13 | Finish report, summary, references check, appendix. Move into the course Word template. Print check. | Report draft |
| 14 | Defense rehearsal. Final run of `pytest`, demo mode, `evaluate_checkpoint.py`. Package the submission. | Submission |

Buffer: days 6 to 10 are where schedules slip. If you are behind on day 8, cut P2 and P4 first.

---

## 4. 6-week standard schedule

| Week | Work | Gates |
|---|---|---|
| 1 | Reading (Mamba paper, one ECG inter-patient paper, one hybrid paper). Setup. Hypotheses committed. Data pipeline and tests. | G0, G1 |
| 2 | Four models, all tests, overfit check. One-seed baselines. Epoch timing, tier choice. | G2, G3, G4 |
| 3 | LR selection. Full MIT-BIH sweep with 5 seeds. Draft report sections 1 to 4. | G5, G6 |
| 4 | PTB-XL runs. Recall probe. Efficiency and scaling sweep. | G7, G8 |
| 5 | Ablations P1 to P4. Statistics, figures, tables, interpretability. Draft methods and results. | G9, G10 |
| 6 | Finish report. Demo mode, notebook, checkpoint script. Template formatting, print check. Defense rehearsal. | G11 |

---

## 5. Milestone check-ins with the teacher (recommended)

Show the teacher short evidence at three points. This protects you against another "too basic" verdict late in the process.

1. **After G1:** one page with the topic, the four research questions, the dataset split, and the hypotheses. Ask: "Is this beyond the course level you want?"
2. **After G6:** the main results table and the macro F1 vs window length figure.
3. **After G10:** the scaling figure, the recall probe figure, and the hybrid ablations.

---

## 6. If you work in a group (up to 3 people)

The course template asks for individual contribution percentages that add to 100 percent, so split by deliverable and keep a record.

| Person | Own | Also review |
|---|---|---|
| A (lead) | Data pipeline, MIT-BIH sweep, statistics, report methods and results | Hybrid code |
| B | Models (LSTM, Transformer, Mamba), PTB-XL runs, efficiency profiling | Data tests |
| C | Hybrid block and ablations, recall probe, interpretability, figures | Report literature review |

Keep one shared repo and one `docs/decisions.md`. Every member must be able to explain every figure.

---

## 7. Defense preparation

Prepare short answers (30 to 60 seconds) for these. Write them in your own words.

1. Why inter-patient and not a random split? (Same patient in train and test inflates scores.)
2. Why macro F1 and not accuracy? (Class imbalance, N is the large majority.)
3. Why bootstrap over records and not beats? (Beats within a patient are correlated.)
4. What problem of RNNs does Lecture 8 derive, and how does LSTM address it?
5. What is the cost of self-attention in sequence length, and why?
6. What does "selective" mean in Mamba? What does step size delta do?
7. Why is a fixed-size state a limit for exact recall?
8. Why can a local attention window not fix long-range recall? Why add summary tokens?
9. What is the gate in the hybrid and what do the gate plots show?
10. Why did you match parameter counts?
11. Why does fused attention not use quadratic memory, and why did you still report the naive version?
12. What does the synthetic probe prove, and what does it not prove?
13. Which hypotheses were rejected, and what do you learn from that?
14. What are the limits of your study? (Two datasets, seeds, probe not clinical, per-record normalization.)
15. What would you do next with more time or data?
16. How is your work different from existing SSM and attention hybrids such as Jamba?

Also be ready to run the demo mode live and to open any row of `results/runs.csv` and show where a table number came from.

---

## 8. Risk register

| Risk | Likelihood | Effect | Mitigation |
|---|---|---|---|
| Mamba kernel will not install | Medium | Slower runs, efficiency caveats | Try prebuilt wheels on Kaggle or Colab first; fallback with clear labels |
| Not enough GPU hours | High on free tiers | Fewer seeds or lengths | Measure at G4, move to Tier B or C early |
| Data leakage or wrong split | Low if tests pass | Invalid results | `test_split.py`, check counts against the literature at G1 |
| Baseline numbers look wrong | Medium | Wasted sweep | Gates G3 and G4 before any sweep |
| Hybrid does not beat Mamba | Medium | Weaker innovation story | Pre-registered H5; ablations and gate plots explain why; a clean negative result still counts |
| Crossover not visible on real windows | High | H2 rejected | Expected; the scaling sweep and the probe carry the efficiency and recall findings |
| Session crash loses work | High on Colab | Lost time | Skip-completed logic, save to Drive or Kaggle output |
| Report not ready | Medium | Quality score drops | Draft sections 1 to 4 while the sweep runs |
| Grader cannot run the code | Medium | Lower score on "runs correctly" | Demo mode, Colab notebook, checkpoint script, pinned versions |
| Unverified citations | Medium | Credibility | Verify every reference before the final report |

---

## 9. Rubric mapping (course template)

The template scores: technical route, clarity and correct running, workload, application of theory, reaching goals, teamwork, and report quality. Bonus: comparison, rich experiments, analysis, visualization, recent algorithms, improvement with validation.

| Rubric item | Where the project shows it |
|---|---|
| Technical route | Section 8 of the master prompt, hypotheses file, decisions log |
| Runs correctly | Demo mode, tests, notebook, pinned versions, checkpoint script |
| Workload | 4 models, 2 datasets, probe, scaling sweep, ablations, statistics |
| Theory application | LSTM gates and gradient flow (Lecture 8), attention cost (Lecture 9), normalization and convolution stem (Lecture 5), regularization and optimization (Lectures 3 and 4) |
| Goals reached | Hypothesis verdict table (T11) |
| Algorithm comparison | Four models, same protocol |
| Rich experiments | P0 to P4 |
| Analysis | Per-class results, CIs, error cases, gate plots |
| Visualization | Figures F1 to F17 |
| Recent algorithms | Mamba, Mamba-2 background |
| Improvement and validation | Hybrid with ablations and probe |
| Report quality | Template order, grayscale-safe figures, verified references |

---

## 10. Weekly habit that prevents disasters

- Every day: commit code, push to a remote, copy `results/*.csv` to a second place.
- Every gate: save `docs/status/G<n>.md`.
- Every figure: record which CSV rows and which script produced it.
- Every claim in the report: point to a table or figure.
