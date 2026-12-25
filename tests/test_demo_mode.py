from ecgstudy.data.labels import AAMI_MACRO_CLASSES
from ecgstudy.experiment import run_demo


def test_synthetic_demo_executes_all_four_models_with_primary_four_class_head(tmp_path):
    result = run_demo(results_dir=tmp_path, seed=31)

    assert set(result) == {"bilstm", "transformer", "mamba", "hybrid"}
    assert (tmp_path / "demo_summary.json").is_file()
    for model_result in result.values():
        assert model_result["parameters"] > 0
        assert model_result["num_classes"] == 4
        assert model_result["class_names"] == list(AAMI_MACRO_CLASSES)
        assert set(model_result["metrics"]["support"]) == set(AAMI_MACRO_CLASSES)
        assert "Q" not in model_result["metrics"]["support"]
        assert model_result["metrics"]["confusion_matrix"].shape == (4, 4)
        assert model_result["metrics"]["n_samples"] == 50
