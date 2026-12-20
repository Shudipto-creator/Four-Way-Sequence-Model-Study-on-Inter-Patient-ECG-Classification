"""Static safety checks for the researcher-facing Colab notebook."""
from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest


NOTEBOOK_PATH = Path(__file__).resolve().parents[1] / "notebooks" / "run_on_colab.ipynb"


def load_notebook() -> dict:
    notebook = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    assert notebook["nbformat"] == 4
    assert isinstance(notebook.get("cells"), list)
    return notebook


def code_cells(notebook: dict) -> list[str]:
    return [
        "".join(cell.get("source", []))
        for cell in notebook["cells"]
        if cell.get("cell_type") == "code"
    ]


def python_only(source: str) -> str:
    """Remove IPython shell and magic lines, keeping Python for AST validation."""
    return "\n".join(
        line for line in source.splitlines()
        if not line.lstrip().startswith(("!", "%"))
    )


def test_colab_notebook_code_cells_are_valid_python_after_ipython_lines_removed():
    notebook = load_notebook()
    cells = code_cells(notebook)
    assert cells, "The Colab notebook must contain executable code cells."
    for index, source in enumerate(cells):
        try:
            ast.parse(python_only(source))
        except SyntaxError as error:
            pytest.fail(f"Colab code cell {index} contains invalid Python: {error}")


def test_colab_notebook_mounts_drive_and_fingerprints_experiment_artifacts():
    notebook_text = "\n".join(code_cells(load_notebook()))
    assert 'drive.mount("/content/drive")' in notebook_text
    assert "preprocessing_fingerprint" in notebook_text
    assert "dataset_fingerprint" in notebook_text
    assert "research_config_fingerprint" in notebook_text
    assert "SOURCE_COMMIT[:12]" in notebook_text
    assert "ECGSTUDY_GIT_COMMIT" in notebook_text


def test_colab_notebook_never_approves_data_compute_or_training_by_default():
    notebook_text = "\n".join(code_cells(load_notebook()))
    assert "APPROVE_G1 = False" in notebook_text
    assert "APPROVE_COMPUTE_TIER = False" in notebook_text
    assert "LAUNCH_APPROVED_EXPERIMENTS = False" in notebook_text
    assert "approve_compute_tier.py --tier C" not in notebook_text


def test_colab_full_matrix_launch_is_guarded_and_has_a_persistent_log():
    notebook_text = "\n".join(code_cells(load_notebook()))
    tree = ast.parse(python_only(notebook_text))
    guarded_launch = False
    for node in ast.walk(tree):
        if not isinstance(node, ast.If):
            continue
        test = node.test
        if not (
            isinstance(test, ast.UnaryOp)
            and isinstance(test.op, ast.Not)
            and isinstance(test.operand, ast.Name)
            and test.operand.id == "LAUNCH_APPROVED_EXPERIMENTS"
        ):
            continue
        else_source = ast.get_source_segment(python_only(notebook_text), node) or ""
        if (
            "subprocess.Popen" in else_source
            and "scripts/run_all.sh" in else_source
            and "status_path" in else_source
            and "log_path" in else_source
        ):
            guarded_launch = True
            break
    assert guarded_launch, "Full experiment launch must remain behind the disabled approval flag."



def test_colab_never_uninstalls_or_replaces_managed_pytorch():
    import re

    notebook_text = "\\n".join(code_cells(load_notebook()))
    assert not re.search(r"^\\s*!\\s*pip\\s+uninstall\\b", notebook_text, flags=re.MULTILINE)
    assert not re.search(
        r"pip\\s+install[^\\n]*\\btorch(?:==|>=|<=|~=|\\s)",
        notebook_text,
        flags=re.IGNORECASE,
    )
    assert "TORCH_DISTRIBUTION_BEFORE" in notebook_text
    assert "TORCH_DISTRIBUTION_AFTER" in notebook_text
    assert "The project setup changed the Colab PyTorch environment" in notebook_text


def test_colab_uses_pinned_official_mamba_cuda_extensions():
    notebook_text = "\\n".join(code_cells(load_notebook()))
    assert 'CAUSAL_CONV1D_VERSION = "1.7.0"' in notebook_text
    assert 'MAMBA_SSM_VERSION = "2.3.2.post1"' in notebook_text
    assert 'build_env["CAUSAL_CONV1D_FORCE_BUILD"] = "TRUE"' in notebook_text
    assert 'build_env["MAMBA_FORCE_BUILD"] = "TRUE"' in notebook_text
    assert "--no-build-isolation" in notebook_text
    assert "--no-deps" in notebook_text
    assert "selective_scan_cuda" in notebook_text
    assert "causal_conv1d_forward_backward" in notebook_text


def test_colab_pins_precision_for_turing_and_binds_g4_to_runtime():
    notebook_text = "\\n".join(code_cells(load_notebook()))
    assert "GPU_CAPABILITY[0] >= 8" in notebook_text
    assert 'else "fp16"' in notebook_text
    assert 'runtime_config["training"]["mixed_precision"] = TRAINING_PRECISION' in notebook_text
    assert "colab_environment_fingerprint" in notebook_text
    assert 'approved_g4.get("colab_environment") != COLAB_ENVIRONMENT' in notebook_text
