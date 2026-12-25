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
    assert "G1_REVIEWED_BY_USER = False" in notebook_text
    assert 'G1_REVIEW_REASON = ""' in notebook_text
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




def test_colab_notebook_pins_audited_four_class_source_revision():
    notebook = load_notebook()
    notebook_text = "\n".join(
        "".join(cell.get("source", [])) for cell in notebook["cells"]
    )
    code_text = "\n".join(code_cells(notebook))
    expected_commit = "3e6d61513ad4d7d12328cc97fc9f0491f64d408d823db187865ae95b302fdff5"

    assert f"`{expected_commit}`" in notebook_text
    assert f'SOURCE_REF = "{expected_commit}"' in code_text
    assert "if tuple(logits.shape) != (2, 4):" in code_text
    assert "if tuple(logits.shape) != (2, 5):" not in code_text


def test_colab_mamba_preflight_resolves_pinned_src_package_before_import():
    notebook = load_notebook()
    code = code_cells(notebook)
    flattened = "\\n".join(code)
    assert 'PROJECT_SRC = (SOURCE_DIR / "src").resolve()' in flattened
    assert 'PROJECT_PACKAGE_INIT = PROJECT_SRC / "ecgstudy" / "__init__.py"' in flattened
    assert "sys.path.insert(0, project_src_string)" in flattened
    assert 'os.environ["PYTHONPATH"] = os.pathsep.join(' in flattened
    assert "resolved_package_init = Path(ecgstudy.__file__).resolve()" in flattened
    assert "from ecgstudy.models.factory import build_model" in flattened


def test_colab_editable_install_checks_the_expected_ecgstudy_origin():
    notebook = load_notebook()
    code = code_cells(notebook)
    flattened = "\\n".join(code)
    assert 'project_spec = importlib.util.find_spec("ecgstudy")' in flattened
    assert "actual_package_init = Path(project_spec.origin).resolve()" in flattened
    assert "actual_package_init != expected_package_init" in flattened
