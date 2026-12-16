# DeepSeek Harness and Google Colab setup

This runbook uses the **local Google Colab MCP bridge**. It is the lowest-cost arrangement for this project because the MCP bridge runs on the research laptop and talks to a Colab notebook already open in the browser.

It does not require a Compute Engine VM, a public server, a Google Cloud OAuth client, or Google Cloud billing for the remote Colab MCP endpoint.

## Architecture

- DeepSeek Harness runs on the Windows research laptop.
- The DeepSeek model is served by DeepSeek's model service or the provider configured in Harness.
- The official Google Colab MCP bridge runs locally as a child process of Harness.
- The user connects the Colab browser notebook to that bridge.
- Notebook execution happens in the selected Google Colab runtime.
- GitHub remains the source of truth for code.
- Google Drive holds raw and processed data, checkpoints, logs, predictions, and analysis artifacts.

The laptop and Harness must be on while the local agent is issuing MCP commands. A submitted Colab computation may continue on Google's runtime after a local disconnect, but Colab can stop a runtime and the local agent cannot monitor or restart work while it is disconnected. Do not treat this as an always-on server.

## 1. Update the local prerequisites

The currently reported user environment was:

- Windows 11
- Node.js 24.21.0
- DeepSeek Harness CLI 0.2.2-rc.5
- uv and uvx 0.13.7

The published DeepSeek Harness v0.3.0-rc.2 package declares Node.js `^24.22.3 || >=26.13.1`. Update Node.js to 24.22.3 or newer within Node 24 before installing that Harness release. Use the official Windows installer from https://nodejs.org/en/download.

After updating Node, open a new PowerShell window and verify:

```powershell
node --version
npm --version
dsh --version
uv --version
uvx --version
```

Install the latest compatible DeepSeek Harness release offered by its official updater. The repository's published v0.3.0-rc.2 release is a pre-release. Do not install an unofficial binary.

## 2. Enable the Connectors tab in DeepSeek Harness

The official Harness documentation says custom MCP server management is provided by the experimental **Connectors** bundle and is disabled in shipped profiles by default.

1. Open DeepSeek Harness.
2. Open **Plugins**.
3. Find **Experimental plugins**.
4. Enable **Connectors**.
5. Open the new **Connectors** tab.
6. Scroll to **Custom MCP servers**.
7. Choose **Add MCP server**.

If the Connectors tab or custom server section is absent, stop. Confirm the Harness version and that the Web or Desktop profile includes the MCP manager and configuration editor. Do not manually edit internal profile files as the first workaround.

## 3. Add Google's official local Colab MCP bridge

Use these values:

| Field | Value |
|---|---|
| Name / server name | `colab` |
| Connection type | Local command / STDIO |
| Command | Full path to `uvx.exe` |
| Argument 1 | `git+https://github.com/googlecolab/colab-mcp` |
| Working directory | Leave empty |
| Environment variables | Leave empty |
| Authentication | None |
| Extra headers | None |

To obtain the full path to uvx in PowerShell:

```powershell
(Get-Command uvx).Source
```

Copy the resulting executable path into the **Command** field. This avoids PATH differences between PowerShell and the desktop application.

The official Google configuration uses `uvx` with the Git repository URL as its single argument and a 30 second startup timeout. The package currently requires Python 3.13 or newer; uvx resolves the required Python environment.

When Harness asks permission to launch the local command, review it and allow this specific Google repository command. A local STDIO MCP process runs with the user's local permissions, so do not approve unrelated or unknown commands.

Save the server and select **Test connection**. The expected initial state may show only the injected tool `open_colab_browser_connection` until the browser notebook is connected. That is normal for this bridge.

## 4. Verify the MCP protocol behavior

Google's Colab MCP README states that the client must support the MCP notification `notifications/tools/list_changed` and must run locally. It lists Gemini CLI, Claude Code, and Windsurf as popular examples, not an exhaustive compatibility certification.

DeepSeek Harness's MCP client documentation states that tool-list notifications refresh the registered tool set. This gives the two implementations the required protocol behavior, but the combination is not listed by Google as a named supported client. Treat it as unverified until the connection test succeeds and the notebook tools appear after browser connection.

## 5. Connect the browser notebook

1. Keep DeepSeek Harness open.
2. Open Google Colab in Chrome and sign into the Google account that owns the Colab compute units.
3. In Harness, start a task that calls `open_colab_browser_connection`.
4. The MCP bridge opens a Colab scratch notebook URL containing a temporary local proxy token and port in the URL fragment.
5. Keep that browser tab open and complete the notebook connection.
6. Wait for Harness to report the new Colab notebook tools.
7. Ask Harness to list the available tools and describe their input requirements. Do not start training yet.

The temporary proxy token is a credential. Do not copy it into chat, GitHub, logs, screenshots, or a notebook cell. Do not share the notebook URL while it contains the token.

## 6. First safe Colab test

After the browser has connected and the additional notebook tools are visible, ask Harness to run only:

```python
import sys
import platform
import torch

print("Python:", sys.version)
print("Platform:", platform.platform())
print("PyTorch:", torch.__version__)
print("CUDA runtime:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    print("GPU:", props.name)
    print("GPU memory GiB:", round(props.total_memory / 1024**3, 2))
    print("Compute capability:", f"{props.major}.{props.minor}")
    print("BF16 supported:", torch.cuda.is_bf16_supported())
```

Also ask it to inspect the Colab subscription tier and list eligible runtime accelerator specifications if the connected MCP tools expose those operations. Do not create a second runtime if an eligible one is already active.

Do not install Mamba or other CUDA packages until the exact Colab Python, PyTorch, CUDA runtime, GPU model, and compute capability are recorded. The official Mamba selective-scan kernel must be validated on the actual runtime. A reference fallback is not acceptable for official Mamba performance results.

## 7. Run the prepared research notebook

Use the repository notebook:

`notebooks/run_on_colab.ipynb`

Open it through Colab's GitHub notebook picker or the repository's Colab notebook link. The notebook has been prepared to:

- Mount Google Drive for persistent artifacts.
- Pin the exact main-branch source commit.
- Install the repository's development dependencies.
- Run tests, source compilation, and parameter checks.
- Run the clearly labelled synthetic smoke test.
- Download and preprocess MIT-BIH with the strict subject-independent protocol.
- Display the split, class support, exclusions, and manifest for human review.
- Require explicit human approval for G1.
- Run G3 and measured G4 only after G1 and G2 pass.
- Require a measured, explicit compute-tier approval.
- Keep training disabled by default.
- Place each experiment's checkpoints and results in a Drive directory derived from code, configuration, and processed-data fingerprints.
- Launch the approved experiment runner with a Drive-backed log and exit-status file, then allow the user to monitor it.

The notebook deliberately does not install a guessed `mamba-ssm` build. The project declares Mamba as an optional extra because its compiled CUDA extension must match the Colab PyTorch, CUDA, compiler, and GPU environment.

## 8. Research safeguards and execution behavior

- Do not enable `APPROVE_G1`, `APPROVE_COMPUTE_TIER`, or `LAUNCH_APPROVED_EXPERIMENTS` just to make the notebook progress. Review the evidence first.
- Do not launch the full Tier A matrix until G1, G2, G3, and G4 pass for the same code revision and config.
- The current MIT-BIH experiment runner skips runs based on run IDs. The prepared notebook avoids cross-revision and cross-dataset reuse by assigning a separate results directory to every source/config/data fingerprint. Do not move old result files into the new experiment directory.
- The model trainer saves the best validation checkpoint while training, but it does not save optimizer and scheduler state for epoch-level continuation. If Colab stops during one model run, that individual run restarts from the beginning; completed runs in the same fingerprinted result folder can be skipped.
- The background launcher in the prepared notebook is disabled by default. Once explicitly approved and launched, the long experiment runner writes its stdout, stderr, and exit status to Google Drive. A Colab MCP tool call should not be held open for the complete multi-hour matrix.
- Colab runtimes are temporary and may disconnect. Drive is the persistent copy. Verify that checkpoints, result ledgers, metadata, and logs are present in Drive before ending a session.
- The Colab MCP browser bridge is local to the laptop. Do not expect to issue new MCP commands from a phone or with the laptop off. Colab code already submitted to the cloud may continue while its runtime remains active, but the user and Harness cannot monitor or restart it during a local disconnect.

## 9. Do not use the remote Google Cloud MCP route for this low-cost setup

Google also offers the remote endpoint `https://colaboratory.googleapis.com/mcp`. That is a different integration. Google's remote MCP setup requires product enablement, authentication, a billing-enabled Cloud project, and a compatible OAuth flow. The local bridge documented above does not require that remote endpoint or its OAuth client.

For this project and budget, prefer the local bridge. Leave the existing Google Cloud project and any OAuth client untouched. Do not enable Cloud billing just for the local Colab MCP connection, and do not create a Compute Engine VM.

## Official references

- Google Colab MCP source and setup: https://github.com/googlecolab/colab-mcp
- DeepSeek Harness releases: https://github.com/DeepSeek-ai/DeepSeek-Harness/releases
- DeepSeek Harness experimental Connectors bundle: https://github.com/DeepSeek-ai/DeepSeek-Harness/tree/dsh-v0.3.0-rc.2/packages/experimental/client-ui-connectors
- DeepSeek Harness MCP client reference: https://github.com/DeepSeek-ai/DeepSeek-Harness/tree/dsh-v0.3.0-rc.2/packages/mcp/mcp-client
- DeepSeek Harness configuration catalog: https://deepseek-harness.github.io/deepseek-harness/en/reference/config-catalog
