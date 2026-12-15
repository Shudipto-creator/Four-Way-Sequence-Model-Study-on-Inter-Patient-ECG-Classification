# START HERE

Topic: **Mamba vs Transformer vs LSTM vs a Proposed Gated Mamba-Attention Hybrid for Inter-Patient ECG Arrhythmia Classification: Accuracy, Efficiency, and Long-Range Recall**

## What is in this kit

| File | What it is | Who uses it |
|---|---|---|
| `01_MASTER_PROMPT.md` | The full instruction set for the coding agent | The agent (paste it, or save as `CLAUDE.md`) |
| `02_PROJECT_PLAN.md` | Schedules (14 days or 6 weeks), compute plan, roles, risks, defense questions, rubric mapping | You |
| `03_FILES_REQUIRED.md` | What you must provide, every repo file, every figure and table, submission checklist | You and the agent |
| `templates/hypotheses.md` | Pre-registration template for H1 to H5 | Commit before training |
| `templates/decisions.md` | Decision log template | The agent and you |
| `templates/requirements.txt` | Minimum package versions | Agent, then lock |
| `templates/configs_base.yaml` | Default config (copy to `configs/base.yaml`) | The agent |
| `templates/report_outline.md` | Report outline in the course template order | You |

## Order of use

1. Read `02_PROJECT_PLAN.md` sections 1 to 4. Pick the 14-day or the 6-week schedule.
2. Create an empty repo. Copy the kit files into `docs/`, the templates into place, and `01_MASTER_PROMPT.md` to `CLAUDE.md` in the repo root.
3. Write your own version of the hypotheses in `docs/hypotheses.md` and commit it.
4. Start the agent with the master prompt. It will restate the plan, then work gate by gate.
5. Review at G2, G4, G6 and G10. The agent stops and waits for you at those points.
6. Write the interpretation parts of the report yourself, using `templates/report_outline.md`.

## What changed compared with the earlier chat answers and the online doc

This kit replaces Sections 15 to 18 of the online doc and the earlier prompt. I fixed four real problems:

1. **The hybrid could not have fixed long-range recall.** A local attention window cannot see farther than its radius. The hybrid now also has a small set of global summary tokens, and the local-only version is an ablation with a prediction that it will not help at long distances (H5b).
2. **Mean pooling over the whole window would have hurt long windows.** The label belongs to the center beat. The readout now takes the center tokens plus a global mean, for all models.
3. **Fused attention does not use quadratic memory.** The efficiency study now reports a naive attention Transformer (the Lecture 9 formula) and a fused one as separate rows, and the memory claim applies to the naive one only.
4. **PhysioNet credentials are not needed.** MIT-BIH and PTB-XL are open access.

Smaller changes: the PTB-XL length axis changes resolution, not duration, so it is called a stress test. The statistics use a bootstrap over test records, because beats from one patient are correlated. The learning rate is chosen once per model on validation. Compute tiers (A, B, C) are defined, and you pick one after timing epochs.

## Honest limits you should know before you start

- I could not run any of this code here. The spec is carefully checked, but the agent will hit installation and shape bugs. The gates exist for that reason.
- Expected results are not promised. H2 will probably be rejected on the real windows, since 12 s is only 540 tokens. The scaling sweep and the probe carry the efficiency and recall findings.
- Hybrids of state space models and attention already exist (for example Jamba). Your claim is this specific gated design with local plus summary attention, tested on ECG against matched baselines. Do not claim that hybrids are new.
- Check that PTB-XL and MIT-BIH versions and file sizes match what the download script reports.
- Follow your course rule on AI tool use.
