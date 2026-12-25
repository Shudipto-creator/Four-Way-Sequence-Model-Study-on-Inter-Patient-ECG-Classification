# First DeepSeek Harness session: Colab connection and environment audit

Paste this prompt into DeepSeek Harness after the local `colab` MCP server has passed its connection test. This is a read-only setup session. It must not consume a GPU runtime or start research training without the user's approval.

---

You are operating the repository:

`Shudipto-creator/Four-Way-Sequence-Model-Study-on-Inter-Patient-ECG-Classification`

Read these repository documents before doing anything:
- `README.md`
- `CLAUDE.md`
- `DEEEP LEARNING/01_MASTER_PROMPT.md`
- `docs/decisions.md`
- `docs/reproducibility.md`
- `docs/colab_harness_setup.md`
- `notebooks/run_on_colab.ipynb`

The research rules in the master prompt are mandatory. Never fabricate a result, change a registered split, use test data for model selection, weaken a test, or silently use the Mamba reference fallback as official CUDA performance.

## Stage A: Connect the browser notebook

1. Inspect the configured Google Colab MCP server named `colab`.
2. Use the injected `open_colab_browser_connection` tool to open the Colab browser connection.
3. Wait for the user to complete the browser connection. Do not repeatedly open new tabs or create a second runtime.
4. After the browser connects, wait for the MCP tool list to refresh. Verify that the notebook tools have appeared.
5. Report the names of the available Colab tools. Never print or expose the temporary proxy token, notebook URL fragment, Google cookies, OAuth tokens, or local credential files.

If the local MCP server only exposes `open_colab_browser_connection` after connection, stop and report the failure. Do not pretend that execution tools are available.

## Stage B: Inspect runtime availability without creating a runtime

1. Use the available Colab tools to list existing runtimes and eligible runtime specifications.
2. Reuse an existing eligible runtime if one is already active.
3. Do not create a new runtime automatically. If no runtime exists, report the eligible GPU specifications and ask the user to create or authorize one in Colab.
4. Record the Colab subscription tier only if a documented MCP tool exposes it.
5. Do not assume the user has Pro+ or a 24 hour runtime.

## Stage C: Run a harmless environment diagnostic only

After the user has connected an existing GPU runtime, execute this short diagnostic in the connected notebook:

```python
import sys
import platform
import torch
import importlib.util

print("Python:", sys.version)
print("Platform:", platform.platform())
print("PyTorch:", torch.__version__)
print("CUDA runtime:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())
print("mamba_ssm installed:", importlib.util.find_spec("mamba_ssm") is not None)

if torch.cuda.is_available():
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    print("GPU:", props.name)
    print("GPU memory GiB:", round(props.total_memory / 1024**3, 2))
    print("Compute capability:", f"{props.major}.{props.minor}")
    print("BF16 supported:", torch.cuda.is_bf16_supported())
```

Do not install or upgrade PyTorch, CUDA, Mamba, or any other package during this first session. Do not run the benchmark matrix, download the real datasets, or launch a background process.

## Stage D: Verify the pinned research notebook and source

1. Open the prepared repository notebook `notebooks/run_on_colab.ipynb`.
2. Confirm it is the version on the current `research/validity-audit` branch. Do not substitute `main` while this audit remains in draft.
3. Report the Git commit SHA used by that notebook.
4. Confirm the notebook contains disabled defaults for:
   - `G1_REVIEWED_BY_USER = False`
   - `APPROVE_COMPUTE_TIER = False`
   - `LAUNCH_APPROVED_EXPERIMENTS = False`
5. Do not change these flags.
6. Do not commit notebook outputs or dataset artifacts to GitHub.

If the browser bridge opened a scratch notebook and cannot open the repository notebook, stop and explain what browser action the user must take. Do not make an unverified claim that the prepared notebook is connected.

## Stage E: Report and stop

Return a structured report containing:

1. MCP server connection status.
2. Whether the dynamic Colab notebook tools appeared.
3. The exact tools available.
4. Browser notebook connection status.
5. Runtime ID only if it is safe and useful to show.
6. Runtime accelerator and GPU memory.
7. Python, PyTorch, CUDA, and compute capability.
8. Whether `mamba_ssm` is installed.
9. Repository commit SHA and notebook revision.
10. Any missing permission, quota, package, or connection issue.
11. Explicit statement that no data download, package modification, training, or experiment was started.

Stop after the report. Wait for the user to bring the diagnostic output back for review and the next controlled step.

---

## Prohibited actions in this session

- Do not create a Colab runtime without explicit approval.
- Do not install `mamba-ssm` using a guessed version.
- Do not mount or copy data to a different Drive location without showing the path.
- Do not change the strict subject split.
- Do not run G1 approval on the user's behalf. G1 requires human review of the actual processed split and labels.
- Do not approve a compute tier.
- Do not start G3, G4, PTB-XL, the MIT-BIH experiment matrix, probes, profiling, or ablations.
- Do not expose tokens, cookies, OAuth credentials, or temporary local proxy details.
- Do not report a task as complete without evidence from the actual tool result.
