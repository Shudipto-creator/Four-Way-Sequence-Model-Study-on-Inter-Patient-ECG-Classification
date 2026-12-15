from ecgstudy.experiment import run_demo

def test_synthetic_demo_executes_all_four_models(tmp_path):
    result = run_demo(results_dir=tmp_path, seed=31)
    assert set(result) == {"bilstm", "transformer", "mamba", "hybrid"}
    assert (tmp_path / "demo_summary.json").is_file()
    assert all(value["parameters"] > 0 for value in result.values())
