# Reproducibility checklist

Before a run:
- Confirm a clean Git working tree and record the commit SHA.
- Confirm the configuration and fixed validation records.
- Record Python, PyTorch, CUDA, driver, GPU, dependencies, precision mode, and Mamba implementation.
- Confirm that the split uses the intended protocol.
- Ensure no training or validation subject appears in test.
- Check that the run ID does not already exist in the result ledger.

During a run:
- Set all random seeds.
- Keep validation data for checkpoint, early stop, and learning rate choices only.
- Use identical preprocessing, stem, readout, and effective batch for model comparisons.
- Save the best validation checkpoint atomically.
- Record elapsed time, epoch times, parameter count, selected precision, and device.
- Preserve failed and out of memory conditions with an explicit reason.

After a run:
- Evaluate the test set once using the selected checkpoint.
- Save per example predictions with record and subject group identifiers.
- Append exactly one row to results/runs.csv.
- Verify that the run commit and configuration can be recovered.
- Rebuild tables and figures only from recorded result files.
- Never hand edit result metrics or report numbers.

For the final report:
- State the exact split protocol and number of patient groups.
- Include per class support and the Q class handling rule.
- Report mean and standard deviation across seeds.
- Use patient clustered bootstrap for paired comparisons.
- Label synthetic probe outcomes as non clinical.
- Identify Mamba kernel or fallback and attention backend in speed comparisons.
- State incomplete conditions and limitations.
