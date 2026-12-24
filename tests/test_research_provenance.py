import pandas as pd
import pytest

from ecgstudy.utils import validate_artifact_revision


def test_artifact_revision_accepts_exact_current_commit_and_config():
    frame = pd.DataFrame({
        "git_commit": ["abc", "abc"],
        "config_sha256": ["cfg", "cfg"],
    })
    result = validate_artifact_revision(
        frame, "test artifact", expected_commit="abc",
        expected_config_sha256="cfg",
    )
    assert result is frame


def test_artifact_revision_rejects_mixed_commits():
    frame = pd.DataFrame({"git_commit": ["abc", "old"]})
    with pytest.raises(RuntimeError, match="mixes or uses a stale source revision"):
        validate_artifact_revision(frame, "test artifact", expected_commit="abc")


def test_artifact_revision_rejects_missing_provenance():
    frame = pd.DataFrame({"value": [1]})
    with pytest.raises(RuntimeError, match="lacks git_commit"):
        validate_artifact_revision(frame, "test artifact", expected_commit="abc")


def test_artifact_revision_rejects_mixed_configurations():
    frame = pd.DataFrame({
        "git_commit": ["abc", "abc"],
        "config_sha256": ["cfg-a", "cfg-b"],
    })
    with pytest.raises(RuntimeError, match="unexpected configuration hash"):
        validate_artifact_revision(
            frame, "test artifact", expected_commit="abc",
            expected_config_sha256="cfg-a",
        )
